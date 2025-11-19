"""
TripoSR FastAPI Service - Colab/Standalone Version
Production-ready 3D model generation API for VibePrint
Works on Google Colab, AWS EC2, or any server
Returns files directly - no S3 dependency
"""

import logging
import os
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, File, UploadFile, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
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
device = None

# Configuration from environment variables
API_KEY = os.getenv("AI_WORKER_API_KEY", "vibeprint-secure-key-2024")
MODEL_NAME = os.getenv("TRIPOSR_MODEL", "stabilityai/TripoSR")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "8192"))
MC_RESOLUTION = int(os.getenv("MC_RESOLUTION", "256"))
FOREGROUND_RATIO = float(os.getenv("FOREGROUND_RATIO", "0.85"))

# Output directory for generated files
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/tmp/triposr_outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Pydantic models for API
class GenerateFromImageRequest(BaseModel):
    image_url: str = Field(..., description="URL of the input image")
    steps: Optional[int] = Field(50, description="Number of processing steps", ge=1, le=100)
    seed: Optional[int] = Field(None, description="Random seed for reproducibility")
    foreground_ratio: Optional[float] = Field(0.85, description="Foreground ratio", ge=0.5, le=0.95)
    mc_resolution: Optional[int] = Field(256, description="Marching cubes resolution", ge=128, le=512)
    remove_background: Optional[bool] = Field(True, description="Auto-remove background")
    vertex_colors: Optional[bool] = Field(False, description="Include vertex colors (increases file size ~40%, less flexible for customization)")  # ← NEW

class GenerateResponse(BaseModel):
    model_url: str = Field(..., description="Download URL of the generated GLB model")
    thumbnail_url: str = Field(..., description="Download URL of the thumbnail image")
    processing_time: float = Field(..., description="Processing time in seconds")
    format: str = Field("glb", description="Output format")
    vertices: int = Field(..., description="Number of vertices in mesh")
    faces: int = Field(..., description="Number of faces in mesh")
    request_id: str = Field(..., description="Unique request ID")

class HealthResponse(BaseModel):
    status: str
    device: str
    model_loaded: bool
    gpu_available: bool
    gpu_name: Optional[str] = None
    vram_allocated_gb: Optional[float] = None
    vram_reserved_gb: Optional[float] = None
    platform: str = "TripoSR API"

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events"""
    # Startup
    logger.info("Starting TripoSR FastAPI Service...")
    await initialize_services()
    logger.info(" All services initialized successfully!")
    yield
    # Shutdown
    logger.info(" Shutting down services...")
    await cleanup_services()

app = FastAPI(
    title="TripoSR 3D Generation API",
    description="High-performance 3D model generation from images using TripoSR",
    version="2.0.0",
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
    global model, rembg_session, device
    
    # 1. Setup device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"GPU: {gpu_name}")
        logger.info(f"CUDA Version: {torch.version.cuda}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # 2. Load TripoSR model
    logger.info(f"Loading TripoSR model from {MODEL_NAME}...")
    model = TSR.from_pretrained(
        MODEL_NAME,
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(CHUNK_SIZE)
    model.to(device)
    logger.info(" TripoSR model loaded successfully")
    
    # 3. Initialize background removal
    logger.info("Initializing background removal (rembg)...")
    rembg_session = rembg.new_session()
    logger.info(" Background removal initialized")
    
    logger.info(" All services ready!")

async def cleanup_services():
    """Cleanup on shutdown"""
    global model
    if model is not None:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    logger.info("Cleanup completed")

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

def generate_3d_model(image: Image.Image, mc_resolution: int = 256, has_vertex_color: bool = False) -> tuple:
    """Generate 3D model from preprocessed image"""
    start_time = time.time()
    
    # Generate scene codes
    with torch.no_grad():
        scene_codes = model([image], device=device)
    
    # Extract mesh with optional vertex colors
    meshes = model.extract_mesh(
        scene_codes, 
        resolution=mc_resolution,
        has_vertex_color=has_vertex_color  # ← Now configurable
    )
    mesh = meshes[0]
    
    processing_time = time.time() - start_time
    
    # Get mesh statistics
    vertices = len(mesh.vertices)
    faces = len(mesh.faces)
    
    return mesh, processing_time, vertices, faces

def create_thumbnail(mesh: trimesh.Trimesh, output_path: str, size: tuple = (512, 512)):
    """Create a thumbnail image of the 3D mesh"""
    try:
        # Render mesh to image
        scene = mesh.scene()
        png_data = scene.save_image(resolution=size)
        
        # Save thumbnail
        img = Image.open(BytesIO(png_data))
        img.save(output_path, format='PNG')
        logger.info(f" Thumbnail created: {output_path}")
    except Exception as e:
        logger.warning(f" Thumbnail creation failed: {e}")
        # Create a simple placeholder
        img = Image.new('RGB', size, color=(100, 100, 100))
        img.save(output_path, format='PNG')

@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "service": "TripoSR 3D Generation API",
        "version": "2.0.0",
        "status": "online",
        "platform": "Standalone (No S3)",
        "endpoints": {
            "health": "/health",
            "generate_from_image": "/generate/image",
            "generate_from_upload": "/generate/upload",
            "download_file": "/download/{filename}"
        }
    }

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
    
    return HealthResponse(
        status="healthy",
        device=str(device),
        model_loaded=model is not None,
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        vram_allocated_gb=vram_allocated,
        vram_reserved_gb=vram_reserved,
        platform="TripoSR API v2.0"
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
    
    logger.info(f"Received generation request from image: {request.image_url}")
    logger.info(f"   Vertex colors: {request.vertex_colors}")  # ← Log the choice
    
    try:
        # Download image from URL
        response = requests.get(request.image_url, timeout=30)
        response.raise_for_status()
        input_image = Image.open(BytesIO(response.content))
        
        # Preprocess image
        logger.info("Preprocessing image...")
        processed_image = preprocess_image(
            input_image,
            remove_bg=request.remove_background,
            foreground_ratio=request.foreground_ratio
        )
        
        # Generate 3D model
        logger.info("Generating 3D model...")
        mesh, processing_time, vertices, faces = generate_3d_model(
            processed_image,
            mc_resolution=request.mc_resolution,
            has_vertex_color=request.vertex_colors  # ← Pass user's choice
        )
        
        # Save mesh and thumbnail
        request_id = str(uuid.uuid4())
        model_path = OUTPUT_DIR / f"{request_id}.glb"
        thumbnail_path = OUTPUT_DIR / f"{request_id}_thumb.png"
        
        # Export mesh as GLB
        mesh.export(str(model_path), file_type='glb')
        logger.info(f"Mesh exported: {model_path}")
        
        # Create thumbnail
        create_thumbnail(mesh, str(thumbnail_path))
        
        logger.info(f"Generation completed in {processing_time:.2f}s")
        
        # Return download URLs (relative to this server)
        return GenerateResponse(
            model_url=f"/download/{request_id}.glb",
            thumbnail_url=f"/download/{request_id}_thumb.png",
            processing_time=processing_time,
            format="glb",
            vertices=vertices,
            faces=faces,
            request_id=request_id
        )
        
    except requests.RequestException as e:
        logger.error(f"Failed to download image: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to download image: {str(e)}")
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

@app.post("/generate/upload")
async def generate_from_upload(
    file: UploadFile = File(...),
    remove_bg: bool = True,
    foreground_ratio: float = 0.85,
    mc_resolution: int = 256,
    vertex_colors: bool = False,  # ← NEW parameter
    api_key: str = None
):
    """Generate 3D model from uploaded image file"""
    # Verify API key
    if not verify_api_key(api_key):
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    logger.info(f"Received file upload: {file.filename}")
    logger.info(f"   Vertex colors: {vertex_colors}")  # ← Log the choice
    
    try:
        # Read uploaded file
        contents = await file.read()
        input_image = Image.open(BytesIO(contents))
        
        # Preprocess image
        logger.info("Preprocessing image...")
        processed_image = preprocess_image(
            input_image,
            remove_bg=remove_bg,
            foreground_ratio=foreground_ratio
        )
        
        # Generate 3D model
        logger.info("Generating 3D model...")
        mesh, processing_time, vertices, faces = generate_3d_model(
            processed_image,
            mc_resolution=mc_resolution,
            has_vertex_color=vertex_colors  # ← Pass user's choice
        )
        
        # Save mesh and thumbnail
        request_id = str(uuid.uuid4())
        model_path = OUTPUT_DIR / f"{request_id}.glb"
        thumbnail_path = OUTPUT_DIR / f"{request_id}_thumb.png"
        
        # Export mesh as GLB
        mesh.export(str(model_path), file_type='glb')
        logger.info(f"Mesh exported: {model_path}")
        
        # Create thumbnail
        create_thumbnail(mesh, str(thumbnail_path))
        
        logger.info(f"Generation completed in {processing_time:.2f}s")
        
        return {
            "model_url": f"/download/{request_id}.glb",
            "thumbnail_url": f"/download/{request_id}_thumb.png",
            "processing_time": processing_time,
            "format": "glb",
            "vertices": vertices,
            "faces": faces,
            "request_id": request_id
        }
        
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

@app.get("/download/{filename}")
async def download_file(filename: str):
    """Download generated files"""
    file_path = OUTPUT_DIR / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    # Determine media type
    if filename.endswith(".glb"):
        media_type = "model/gltf-binary"
    elif filename.endswith(".png"):
        media_type = "image/png"
    else:
        media_type = "application/octet-stream"
    
    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=filename,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        }
    )

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1  # Single worker for GPU
    )