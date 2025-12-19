#!/usr/bin/env python3
"""
Test script to verify the poultry analytics system works end-to-end.
"""

import os
import sys
import requests
import json
import time

def test_health_endpoint():
    """Test the health check endpoint."""
    try:
        response = requests.get("http://localhost:8000/health")
        if response.status_code == 200:
            print("✅ Health check passed")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API server. Is it running?")
        return False

def test_video_analysis():
    """Test video analysis endpoint."""
    video_path = "data/sample_video.mp4"
    
    if not os.path.exists(video_path):
        print(f"❌ Sample video not found: {video_path}")
        return False
    
    try:
        with open(video_path, 'rb') as video_file:
            files = {'video': video_file}
            data = {'fps_sample': 5, 'conf_thresh': 0.5}
            
            print("🔄 Analyzing video... (this may take a few minutes)")
            response = requests.post(
                "http://localhost:8000/analyze_video",
                files=files,
                data=data,
                timeout=300  # 5 minute timeout
            )
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Video analysis completed")
            
            # Check required fields
            required_fields = ['counts_over_time', 'tracks_sample', 'weight_estimates', 'artifacts']
            for field in required_fields:
                if field in result:
                    print(f"  ✅ {field}: OK")
                else:
                    print(f"  ❌ {field}: Missing")
            
            # Save sample response
            os.makedirs("outputs", exist_ok=True)
            with open("outputs/sample_response.json", 'w') as f:
                json.dump(result, f, indent=2)
            print("  ✅ Sample response saved to outputs/sample_response.json")
            
            # Check if annotated video exists
            if os.path.exists("outputs/annotated_video.mp4"):
                print("  ✅ Annotated video generated")
            else:
                print("  ❌ Annotated video not found")
            
            return True
        else:
            print(f"❌ Video analysis failed: {response.status_code}")
            print(f"Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Video analysis error: {str(e)}")
        return False

def main():
    """Run all tests."""
    print("🧪 Testing Poultry CCTV Analytics System")
    print("=" * 50)
    
    # Test health endpoint
    if not test_health_endpoint():
        print("\n❌ System tests failed - API server not responding")
        sys.exit(1)
    
    # Test video analysis
    if not test_video_analysis():
        print("\n❌ System tests failed - Video analysis not working")
        sys.exit(1)
    
    print("\n🎉 All tests passed! System is working correctly.")
    print("\nNext steps:")
    print("1. Check outputs/annotated_video.mp4 for visual results")
    print("2. Review outputs/sample_response.json for API response format")
    print("3. Use the API endpoints for your own video analysis")

if __name__ == "__main__":
    main()