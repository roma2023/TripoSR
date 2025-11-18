"""
TripoSR FastAPI Service
Production-ready 3D model generation API for VibePrint
Designed for AWS EC2 deployment with g5.xlarge instance
"""

import logging
import os
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import boto3
import torch
from fastapi import FastAPI, HTTPException, File, UploadFile, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
from PIL import Image
import numpy as np
import rembg
import requests
from io import BytesIO

from tsr.system import TSR
from tsr.utils import remove_background, resize_foreground
import trimesh

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global variables for model and services
model = None
rembg_session = None
s3_client = None
device = None

# Configuration from environment variables
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET = os.getenv("S3_BUCKET_NAME", "vibeprint-models")
S3_PREFIX_MODELS = os.getenv("S3_PREFIX_MODELS", "models/")
S3_PREFIX_THUMBNAILS = os.getenv("S3_PREFIX_THUMBNAILS", "thumbnails/")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
API_KEY = os.getenv("AI_WORKER_API_KEY", "your-secure-api-key")
MODEL_NAME = os.getenv("TRIPOSR_MODEL", "stabilityai/TripoSR")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "8192"))
MC_RESOLUTION = int(os.getenv("MC_RESOLUTION", "256"))
FOREGROUND_RATIO = float(os.getenv("FOREGROUND_RATIO", "0.85"))

# Pydantic models for API
class GenerateFromImageRequest(BaseModel):
    image_url: str = Field(..., description="URL of the input image")
    steps: Optional[int] = Field(50, description="Number of processing steps", ge=1, le=100)
    seed: Optional[int] = Field(None, description="Random seed for reproducibility")
    foreground_ratio: Optional[float] = Field(0.85, description="Foreground ratio", ge=0.5, le=0.95)
    mc_resolution: Optional[int] = Field(256, description="Marching cubes resolution", ge=128, le=512)
    remove_background: Optional[bool] = Field(True, description="Auto-remove background")

class GenerateFromTextRequest(BaseModel):
    prompt: str = Field(..., description="Text description for 3D model generation")
    steps: Optional[int] = Field(50, description="Number of processing steps", ge=1, le=100)
    seed: Optional[int] = Field(None, description="Random seed for reproducibility")
    mc_resolution: Optional[int] = Field(256, description="Marching cubes resolution", ge=128, le=512)

class GenerateResponse(BaseModel):
    model_url: str = Field(..., description="S3 URL of the generated GLB model")
    thumbnail_url: str = Field(..., description="S3 URL of the thumbnail image")
    processing_time: float = Field(..., description="Processing time in seconds")
    format: str = Field("glb", description="Output format")
    vertices: int = Field(..., description="Number of vertices in mesh")
    faces: int = Field(..., description="Number of faces in mesh")

class HealthResponse(BaseModel):
    status: str
    device: str
    model_loaded: bool
    s3_connected: bool
    gpu_available: bool
    gpu_name: Optional[str] = None
    vram_allocated_gb: Optional[float] = None
    vram_reserved_gb: Optional[float] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    # Startup
    logger.info("🚀 Starting TripoSR FastAPI Service...")
    await initialize_services()
    logger.info("✅ All services initialized successfully")
    yield
    # Shutdown
    logger.info("🛑 Shutting down services...")
    await cleanup_services()

app = FastAPI(
    title="TripoSR 3D Generation API",
    description="High-performance 3D model generation from images using TripoSR",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

async def initialize_services():
    """Initialize all required services"""
    global model, rembg_session, s3_client, device
    
    # 1. Setup device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"GPU: {gpu_name}")
        logger.info(f"CUDA Version: {torch.version.cuda}")
    
    # 2. Load TripoSR model
    logger.info(f"Loading TripoSR model from {MODEL_NAME}...")
    model = TSR.from_pretrained(
        MODEL_NAME,
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(CHUNK_SIZE)
    model.to(device)
    logger.info("✅ TripoSR model loaded successfully")
    
    # 3. Initialize background removal
    logger.info("Initializing background removal (rembg)...")
    rembg_session = rembg.new_session()
    logger.info("✅ Background removal initialized")
    
    # 4. Initialize S3 client
    logger.info("Connecting to AWS S3...")
    s3_client = boto3.client(
        's3',
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY
    )
    # Test S3 connection
    try:
        s3_client.head_bucket(Bucket=S3_BUCKET)
        logger.info(f"✅ Connected to S3 bucket: {S3_BUCKET}")
    except Exception as e:
        logger.error(f"❌ Failed to connect to S3: {e}")
        raise
    
    logger.info("🎉 All services initialized successfully!")

async def cleanup_services():
    """Cleanup on shutdown"""
    global model
    if model is not None:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    logger.info("✅ Cleanup completed")

def verify_api_key(api_key: str) -> bool:
    """Simple API key verification"""
    return api_key == API_KEY

def preprocess_image(image: Image.Image, remove_bg: bool = True, foreground_ratio: float = 0.85) -> Image.Image:
    """Preprocess input image"""
    def fill_background(img):
        img_array = np.array(img).astype(np.float32) / 255.0
        img_array = img_array[:, :, :3] * img_array[:, :, 3:4] + (1 - img_array[:, :, 3:4]) * 0.5
        return Image.fromarray((img_array * 255.0).astype(np.uint8))
    
    if remove_bg:
        image = image.convert("RGB")
        image = remove_background(image, rembg_session)
        image = resize_foreground(image, foreground_ratio)
        image = fill_background(image)
    else:
        if image.mode == "RGBA":
            image = fill_background(image)
    
    return image

def generate_3d_model(image: Image.Image, mc_resolution: int = 256) -> tuple:
    """Generate 3D model from preprocessed image"""
    start_time = time.time()
    
    # Generate scene codes
    with torch.no_grad():
        scene_codes = model([image], device=device)
    
    # Extract mesh
    meshes = model.extract_mesh(scene_codes, resolution=mc_resolution)
    mesh = meshes[0]
    
    processing_time = time.time() - start_time
    
    # Get mesh statistics
    vertices = len(mesh.vertices)
    faces = len(mesh.faces)
    
    return mesh, processing_time, vertices, faces

def upload_to_s3(file_path: str, s3_key: str, content_type: str = "application/octet-stream") -> str:
    """Upload file to S3 and return public URL"""
    try:
        s3_client.upload_file(
            file_path,
            S3_BUCKET,
            s3_key,
            ExtraArgs={
                'ContentType': content_type,
                'ACL': 'public-read'  # Or use signed URLs for security
            }
        )
        
        # Generate public URL
        url = f"https://{S3_BUCKET}.s3.{AWS_REGION}.amazonaws.com/{s3_key}"
        logger.info(f"✅ Uploaded to S3: {url}")
        return url
    except Exception as e:
        logger.error(f"❌ S3 upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"S3 upload failed: {str(e)}")

def create_thumbnail(mesh: trimesh.Trimesh, output_path: str, size: tuple = (512, 512)):
    """Create a thumbnail image of the 3D mesh"""
    try:
        # Render mesh to image
        scene = mesh.scene()
        png_data = scene.save_image(resolution=size)
        
        # Save thumbnail
        img = Image.open(BytesIO(png_data))
        img.save(output_path, format='PNG')
        logger.info(f"✅ Thumbnail created: {output_path}")
    except Exception as e:
        logger.warning(f"⚠️ Thumbnail creation failed: {e}")
        # Create a simple placeholder
        img = Image.new('RGB', size, color=(100, 100, 100))
        img.save(output_path, format='PNG')

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    gpu_available = torch.cuda.is_available()
    gpu_name = None
    vram_allocated = None
    vram_reserved = None
    
    if gpu_available:
        gpu_name = torch.cuda.get_device_name(0)
        vram_allocated = torch.cuda.memory_allocated(0) / 1024**3  # GB
        vram_reserved = torch.cuda.memory_reserved(0) / 1024**3  # GB
    
    s3_connected = False
    try:
        s3_client.head_bucket(Bucket=S3_BUCKET)
        s3_connected = True
    except:
        pass
    
    return HealthResponse(
        status="healthy",
        device=str(device),
        model_loaded=model is not None,
        s3_connected=s3_connected,
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        vram_allocated_gb=vram_allocated,
        vram_reserved_gb=vram_reserved
    )

@app.post("/generate/image", response_model=GenerateResponse)
async def generate_from_image(
    request: GenerateFromImageRequest,
    background_tasks: BackgroundTasks,
    api_key: str = None
):
    """Generate 3D model from image URL"""
    # Verify API key
    if not verify_api_key(api_key):
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    logger.info(f"📥 Received generation request from image: {request.image_url}")
    
    try:
        # Download image from URL
        response = requests.get(request.image_url, timeout=30)
        response.raise_for_status()
        input_image = Image.open(BytesIO(response.content))
        
        # Preprocess image
        processed_image = preprocess_image(
            input_image,
            remove_bg=request.remove_background,
            foreground_ratio=request.foreground_ratio
        )
        
        # Generate 3D model
        mesh, processing_time, vertices, faces = generate_3d_model(
            processed_image,
            mc_resolution=request.mc_resolution
        )
        
        # Save mesh temporarily
        job_id = str(uuid.uuid4())
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, f"{job_id}.glb")
            thumbnail_path = os.path.join(temp_dir, f"{job_id}_thumb.png")
            
            # Export mesh as GLB
            mesh.export(model_path, file_type='glb')
            logger.info(f"✅ Mesh exported: {model_path}")
            
            # Create thumbnail
            create_thumbnail(mesh, thumbnail_path)
            
            # Upload to S3
            model_s3_key = f"{S3_PREFIX_MODELS}{job_id}.glb"
            thumbnail_s3_key = f"{S3_PREFIX_THUMBNAILS}{job_id}_thumb.png"
            
            model_url = upload_to_s3(model_path, model_s3_key, "model/gltf-binary")
            thumbnail_url = upload_to_s3(thumbnail_path, thumbnail_s3_key, "image/png")
        
        logger.info(f"✅ Generation completed in {processing_time:.2f}s")
        
        return GenerateResponse(
            model_url=model_url,
            thumbnail_url=thumbnail_url,
            processing_time=processing_time,
            format="glb",
            vertices=vertices,
            faces=faces
        )
        
    except requests.RequestException as e:
        logger.error(f"❌ Failed to download image: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to download image: {str(e)}")
    except Exception as e:
        logger.error(f"❌ Generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

@app.post("/generate/text", response_model=GenerateResponse)
async def generate_from_text(
    request: GenerateFromTextRequest,
    background_tasks: BackgroundTasks,
    api_key: str = None
):
    """
    Generate 3D model from text prompt
    Note: TripoSR is image-to-3D only. This endpoint would require a text-to-image
    model (like Stable Diffusion) as a preprocessing step.
    """
    # Verify API key
    if not verify_api_key(api_key):
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    logger.warning("⚠️ Text-to-3D requires text-to-image preprocessing (not implemented)")
    raise HTTPException(
        status_code=501,
        detail="Text-to-3D requires integration with text-to-image model (e.g., Stable Diffusion). Please use /generate/image endpoint with a pre-generated image."
    )

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "TripoSR 3D Generation API",
        "version": "1.0.0",
        "status": "online",
        "endpoints": {
            "health": "/health",
            "generate_from_image": "/generate/image",
            "generate_from_text": "/generate/text (not implemented)"
        }
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1  # Single worker for GPU
    )