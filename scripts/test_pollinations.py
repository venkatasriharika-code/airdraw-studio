"""
test_pollinations.py
Simple test script to verify Pollinations.ai integration works.
"""
import cv2
import numpy as np
from airdraw.generation.pollinations_client import PollinationsClient

def test_image_generation():
    """Test basic image generation with a simple sketch."""
    print("Testing Pollinations.ai image generation...")
    
    # Create a simple test sketch (a basic circle)
    sketch = np.ones((512, 512, 3), dtype=np.uint8) * 255
    cv2.circle(sketch, (256, 256), 100, (0, 0, 0), 3)
    
    # Initialize client
    client = PollinationsClient(image_model="gptimage", video_model="seedance")
    
    # Test image generation
    print("Generating image from test sketch...")
    image, prompt = client.generate(sketch, prompt="a beautiful red circle, professional digital art")
    
    if image is not None:
        print(f"✓ Image generation successful! Shape: {image.shape}")
        print(f"  Prompt used: {prompt}")
        
        # Save the result
        cv2.imwrite("test_output.jpg", image)
        print("  Saved test output to test_output.jpg")
        return True
    else:
        print("✗ Image generation failed")
        return False

def test_video_generation():
    """Test video generation with a simple sketch."""
    print("\nTesting Pollinations.ai video generation...")

    sketch = np.ones((512, 512, 3), dtype=np.uint8) * 255
    cv2.rectangle(sketch, (156, 156), (356, 356), (0, 0, 0), 3)

    client = PollinationsClient(image_model="flux", video_model="seedance")

    print("Step 1: First generate a still image from the sketch (better video quality)...")
    still, prompt = client.generate(sketch, prompt="high-quality digital illustration of a simple square, clean edges, professional")
    if still is not None:
        print(f"  ✓ Still image generated: {still.shape}")
        cv2.imwrite("test_still_before_video.jpg", still)
        print("  Saved still to test_still_before_video.jpg")
    else:
        print("  Still generation failed (will try sketch directly for video)")

    print("Generating video from test sketch (using still if available)...")
    frames, prompt = client.generate_video(sketch, prompt="a simple square drawing, animated", still_bgr=still)

    if frames:
        print(f"✓ Video generation successful! Frames: {len(frames)}")
        print(f"  Prompt used: {prompt[:80]}...")

        if len(frames) > 0:
            cv2.imwrite("test_video_frame.jpg", frames[0])
            print("  Saved first frame to test_video_frame.jpg")
        return True
    else:
        print("✗ Video generation failed (may take longer or need different parameters)")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("Pollinations.ai Integration Test")
    print("=" * 50)
    
    # Test image generation
    image_success = test_image_generation()
    
    # Test video generation (optional, may take longer)
    video_success = test_video_generation()
    
    print("\n" + "=" * 50)
    print("Test Results:")
    print(f"  Image Generation: {'✓ PASS' if image_success else '✗ FAIL'}")
    print(f"  Video Generation: {'✓ PASS' if video_success else '✗ FAIL'}")
    print("=" * 50)
    
    if image_success:
        print("\n✓ Basic integration working! You can now run main.py")
    else:
        print("\n✗ Integration has issues. Check the error messages above.")