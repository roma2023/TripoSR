"""
Test TripoSR FastAPI Service
"""
import requests
import time
import json
from pathlib import Path

# Configuration
API_URL = "http://18.222.144.103:8000"
API_KEY = "vibeprint-secure-key-2024"
OUTPUT_DIR = Path("./test_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

def print_section(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)

def test_health():
    """Test health endpoint"""
    print_section(" Testing Health Endpoint")
    
    try:
        response = requests.get(f"{API_URL}/health", timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            print(" Health check successful!")
            print(f"   Status: {data['status']}")
            print(f"   Device: {data['device']}")
            print(f"   Model Loaded: {data['model_loaded']}")
            print(f"   GPU Available: {data['gpu_available']}")
            if data['gpu_available']:
                print(f"   GPU: {data['gpu_name']}")
                print(f"   VRAM Allocated: {data['vram_allocated_gb']:.2f} GB")
            return True
        else:
            print(f" Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f" Error: {e}")
        return False

def test_generate_from_url():
    """Test generation from image URL"""
    print_section(" Testing Generation from Image URL")
    
    test_image_url = "https://raw.githubusercontent.com/VAST-AI-Research/TripoSR/main/examples/chair.png"
    
    print(f" Using test image: {test_image_url}")
    
    payload = {
        "image_url": test_image_url,
        "remove_background": True,
        "foreground_ratio": 0.85,
        "mc_resolution": 256
    }
    
    try:
        print(" Sending generation request (this takes 30-60 seconds)...")
        start_time = time.time()
        
        response = requests.post(
            f"{API_URL}/generate/image",
            json=payload,
            params={"api_key": API_KEY},
            timeout=120
        )
        
        elapsed_time = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            print(f"Generation successful!")
            print(f"   Processing time: {data['processing_time']:.2f}s")
            print(f"   Total time: {elapsed_time:.2f}s")
            print(f"   Vertices: {data['vertices']:,}")
            print(f"   Faces: {data['faces']:,}")
            print(f"   Request ID: {data['request_id']}")
            
            # Download the GLB file
            model_url = f"{API_URL}{data['model_url']}"
            thumbnail_url = f"{API_URL}{data['thumbnail_url']}"
            
            print(f"\n Downloading generated model...")
            model_response = requests.get(model_url, timeout=30)
            
            if model_response.status_code == 200:
                output_file = OUTPUT_DIR / f"generated_{data['request_id']}.glb"
                with open(output_file, "wb") as f:
                    f.write(model_response.content)
                file_size = len(model_response.content) / 1024
                print(f"   Model saved: {output_file}")
                print(f"   File size: {file_size:.2f} KB")
            
            # Download thumbnail
            print(f"\n Downloading thumbnail...")
            thumb_response = requests.get(thumbnail_url, timeout=30)
            
            if thumb_response.status_code == 200:
                thumb_file = OUTPUT_DIR / f"thumbnail_{data['request_id']}.png"
                with open(thumb_file, "wb") as f:
                    f.write(thumb_response.content)
                print(f"    Thumbnail saved: {thumb_file}")
            
            return True
        else:
            print(f" Generation failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except Exception as e:
        print(f" Error: {e}")
        return False

def test_generate_from_file():
    """Test generation from file upload"""
    print_section("Testing Generation from File Upload")
    
    # Download test image if not exists
    test_image = Path("test_chair.png")
    if not test_image.exists():
        print(" Downloading test image...")
        img_url = "https://raw.githubusercontent.com/VAST-AI-Research/TripoSR/main/examples/chair.png"
        img_response = requests.get(img_url)
        with open(test_image, "wb") as f:
            f.write(img_response.content)
        print(f"   Downloaded: {test_image}")
    
    try:
        print(" Uploading and generating (this takes 30-60 seconds)...")
        start_time = time.time()
        
        with open(test_image, "rb") as f:
            files = {"file": f}
            params = {
                "api_key": API_KEY,
                "remove_bg": True,
                "foreground_ratio": 0.85,
                "mc_resolution": 256
            }
            
            response = requests.post(
                f"{API_URL}/generate/upload",
                files=files,
                params=params,
                timeout=120
            )
        
        elapsed_time = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            print(f" Generation successful!")
            print(f"   Processing time: {data['processing_time']:.2f}s")
            print(f"   Total time: {elapsed_time:.2f}s")
            print(f"   Vertices: {data['vertices']:,}")
            print(f"   Faces: {data['faces']:,}")
            
            # Download the model
            model_url = f"{API_URL}{data['model_url']}"
            model_response = requests.get(model_url, timeout=30)
            
            if model_response.status_code == 200:
                output_file = OUTPUT_DIR / f"uploaded_{data['request_id']}.glb"
                with open(output_file, "wb") as f:
                    f.write(model_response.content)
                file_size = len(model_response.content) / 1024
                print(f"    Model saved: {output_file}")
                print(f"    File size: {file_size:.2f} KB")
            
            return True
        else:
            print(f" Generation failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except Exception as e:
        print(f" Error: {e}")
        return False

def test_invalid_api_key():
    """Test API key validation"""
    print_section("  Testing API Key Validation")
    
    try:
        response = requests.post(
            f"{API_URL}/generate/image",
            json={"image_url": "https://example.com/test.jpg"},
            params={"api_key": "wrong-key"},
            timeout=10
        )
        
        if response.status_code == 401:
            print(" API key validation working correctly")
            print(f"   Got expected 401 Unauthorized")
            return True
        else:
            print(f"  Unexpected status: {response.status_code}")
            return False
    except Exception as e:
        print(f" Error: {e}")
        return False

def test_generate_with_colors():
    """Test generation WITH vertex colors"""
    print_section(" Testing Generation WITH Vertex Colors")
    
    payload = {
        "image_url": "https://raw.githubusercontent.com/VAST-AI-Research/TripoSR/main/examples/chair.png",
        "remove_background": True,
        "vertex_colors": True  # ← Enable colors
    }
    
    response = requests.post(
        f"{API_URL}/generate/image",
        json=payload,
        params={"api_key": API_KEY},
        timeout=120
    )
    
    if response.status_code == 200:
        data = response.json()
        # Download and compare file sizes
        model_url = f"{API_URL}{data['model_url']}"
        model_response = requests.get(model_url)
        
        output_file = OUTPUT_DIR / f"colored_{data['request_id']}.glb"
        with open(output_file, "wb") as f:
            f.write(model_response.content)
        
        file_size = len(model_response.content) / 1024
        print(f"    Colored model: {file_size:.2f} KB")
        return True
    return False

def test_generate_without_colors():
    """Test generation WITHOUT vertex colors"""
    print_section(" Testing Generation WITHOUT Vertex Colors")
    
    payload = {
        "image_url": "https://raw.githubusercontent.com/VAST-AI-Research/TripoSR/main/examples/chair.png",
        "remove_background": True,
        "vertex_colors": False  # ← Disable colors
    }
    
    response = requests.post(
        f"{API_URL}/generate/image",
        json=payload,
        params={"api_key": API_KEY},
        timeout=120
    )
    
    if response.status_code == 200:
        data = response.json()
        model_url = f"{API_URL}{data['model_url']}"
        model_response = requests.get(model_url)
        
        output_file = OUTPUT_DIR / f"plain_{data['request_id']}.glb"
        with open(output_file, "wb") as f:
            f.write(model_response.content)
        
        file_size = len(model_response.content) / 1024
        print(f"    Plain model: {file_size:.2f} KB")
        return True
    return False

def main():
    """Run all tests"""
    print("\n" + "*" * 30)
    print("  TripoSR FastAPI Service Test Suite")
    print("*" * 30)
    
    print(f"\n/ API URL: {API_URL}")
    print(f"/ API Key: {API_KEY}")
    print(f"/ Output Directory: {OUTPUT_DIR.absolute()}")
    
    results = {
        "Health Check": test_health(),
        "Generate from URL": False,
        "Generate from File": False,
        "API Key Validation": False
    }
    
    if results["Health Check"]:
        results["Generate from URL"] = test_generate_from_url()
        results["Generate from File"] = test_generate_from_file()
        results["API Key Validation"] = test_invalid_api_key()
    
    # Print summary
    print_section(" Test Results Summary")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, passed_test in results.items():
        status = " PASS" if passed_test else " FAIL"
        print(f"   {status} - {test_name}")
    
    print(f"\n Score: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n All tests passed! Your API is working perfectly!")
        print(f"\n Generated files are in: {OUTPUT_DIR.absolute()}")
    else:
        print("\n  Some tests failed. Check the output above.")

if __name__ == "__main__":
    main()