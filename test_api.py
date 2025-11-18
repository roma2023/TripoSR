"""Test script for TripoSR FastAPI service"""
import requests
import time

BASE_URL = "http://localhost:8000"
API_KEY = "your-secure-api-key-change-this"

def test_health():
    """Test health endpoint"""
    print("🏥 Testing health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_generate_from_image():
    """Test image-to-3D generation"""
    print("🖼️ Testing image-to-3D generation...")
    
    # Use a sample image URL
    image_url = "https://raw.githubusercontent.com/VAST-AI-Research/TripoSR/main/examples/chair.png"
    
    payload = {
        "image_url": image_url,
        "steps": 50,
        "mc_resolution": 256,
        "foreground_ratio": 0.85,
        "remove_background": True
    }
    
    start_time = time.time()
    response = requests.post(
        f"{BASE_URL}/generate/image",
        json=payload,
        params={"api_key": API_KEY},
        timeout=300
    )
    elapsed = time.time() - start_time
    
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print(f"✅ Success!")
        print(f"  Model URL: {data['model_url']}")
        print(f"  Thumbnail URL: {data['thumbnail_url']}")
        print(f"  Processing Time: {data['processing_time']:.2f}s")
        print(f"  Vertices: {data['vertices']}")
        print(f"  Faces: {data['faces']}")
        print(f"  Total Time (including network): {elapsed:.2f}s")
    else:
        print(f"❌ Failed: {response.text}")
    print()

if __name__ == "__main__":
    print("🧪 TripoSR API Test Suite\n")
    test_health()
    test_generate_from_image()
    print("✅ All tests completed!")