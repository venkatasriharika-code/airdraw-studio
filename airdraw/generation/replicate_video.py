"""
replicate_video.py
Free video generation using Replicate API.
Sign up at https://replicate.com to get your API key.
"""
import replicate
import base64
import io
from PIL import Image
import numpy as np

def generate_video_replicate(sketch_image, api_key, prompt=""):
    """
    Generate video from sketch using Replicate's Stable Video Diffusion.
    
    Args:
        sketch_image: PIL Image or numpy array of the sketch
        api_key: Your Replicate API key
        prompt: Optional text prompt
    
    Returns:
        List of PIL Image frames
    """
    # Set API key
    replicate.api_token = api_key
    
    # Convert sketch to bytes if needed
    if isinstance(sketch_image, np.ndarray):
        sketch_image = Image.fromarray(sketch_image)
    
    # Save sketch to bytes
    img_io = io.BytesIO()
    sketch_image.save(img_io, format='PNG')
    img_bytes = img_io.getvalue()
    
    # Use Replicate's Stable Video Diffusion
    try:
        # Run Stable Video Diffusion
        output = replicate.run(
            "stability-ai/stable-video-diffusion:3f0457e4619daac51203dedb472816fd4af51f3149fa7a9e0b5ffcf1b8172438f",
            input={
                "input_image": img_bytes,
                "num_frames": 8,
                "num_inference_steps": 25,
                "min_guidance_scale": 1.0,
                "max_guidance_scale": 3.0,
            }
        )
        
        # Replicate returns a video URL or list of frames
        # For SVD, it typically returns a video file
        return output
        
    except Exception as e:
        print(f"Error generating video with Replicate: {e}")
        return None

def generate_video_simple(sketch_image):
    """
    Simple local video generation (fallback).
    Creates animated frames by varying brightness.
    """
    from PIL import ImageEnhance
    
    if isinstance(sketch_image, np.ndarray):
        sketch_image = Image.fromarray(sketch_image)
    
    frames = []
    num_frames = 8
    
    for i in range(num_frames):
        frame = sketch_image.copy()
        
        # Vary brightness for animation effect
        enhancer = ImageEnhance.Brightness(frame)
        brightness = 0.8 + (i / num_frames) * 0.4
        frame = enhancer.enhance(brightness)
        
        frames.append(frame)
    
    return frames
