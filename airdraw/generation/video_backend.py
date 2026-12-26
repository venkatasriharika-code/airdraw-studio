"""
video_backend.py
Modal backend for video generation from sketches.
Deploy this to enable video generation in AirDraw.
"""
import modal
import base64
import io
from PIL import Image
import numpy as np

# Create Modal app
app = modal.App("airdraw-video-generation")

# Image for the container
image = modal.Image.debian_slim(python_version="3.10").pip_install(
    "torch",
    "torchvision",
    "pillow",
    "numpy",
    "diffusers",
    "transformers",
    "accelerate"
)

@app.function(
    image=image,
    gpu="A10G",  # Use GPU for faster generation
    timeout=300,
)
def generate_video(sketch_data: str, prompt: str = "") -> list:
    """
    Generate video from sketch image.
    
    Args:
        sketch_data: Base64 encoded sketch image
        prompt: Optional text prompt for generation
    
    Returns:
        List of base64 encoded video frames
    """
    import torch
    from diffusers import DiffusionPipeline
    from PIL import Image
    import base64
    import io
    
    # Decode sketch image
    image_data = base64.b64decode(sketch_data)
    sketch_image = Image.open(io.BytesIO(image_data)).convert("RGB")
    
    # Load video generation pipeline (using a simple approach)
    # For demo purposes, we'll use image-to-image with multiple steps
    # In production, you'd use a proper video generation model
    
    try:
        # Use Stable Diffusion for image generation (simplified video approach)
        pipe = DiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float16
        )
        pipe.to("cuda")
        
        # Generate multiple frames with slight variations
        frames = []
        num_frames = 8
        
        for i in range(num_frames):
            # Add slight variation to seed for each frame
            generator = torch.Generator("cuda").manual_seed(42 + i)
            
            # Generate image
            result = pipe(
                prompt=prompt or "a drawing",
                image=sketch_image,
                strength=0.7,
                guidance_scale=7.5,
                generator=generator,
                num_inference_steps=20
            )
            
            # Convert to base64
            img_io = io.BytesIO()
            result.images[0].save(img_io, format='PNG')
            img_base64 = base64.b64encode(img_io.getvalue()).decode()
            frames.append(img_base64)
        
        return frames
        
    except Exception as e:
        print(f"Error in video generation: {e}")
        # Return fallback frames (just the sketch repeated)
        frames = []
        for _ in range(8):
            img_io = io.BytesIO()
            sketch_image.save(img_io, format='PNG')
            img_base64 = base64.b64encode(img_io.getvalue()).decode()
            frames.append(img_base64)
        return frames

@app.function(
    image=image,
    gpu="A10G",
    timeout=300,
)
def generate_video_simple(sketch_data: str, prompt: str = "") -> list:
    """
    Simple video generation - creates animated frames from sketch.
    This is a fallback method that doesn't require heavy models.
    """
    from PIL import Image, ImageEnhance
    import base64
    import io
    
    # Decode sketch image
    image_data = base64.b64decode(sketch_data)
    sketch_image = Image.open(io.BytesIO(image_data)).convert("RGB")
    
    # Create simple animation frames
    frames = []
    num_frames = 8
    
    for i in range(num_frames):
        # Apply slight transformations for animation effect
        frame = sketch_image.copy()
        
        # Vary brightness slightly
        enhancer = ImageEnhance.Brightness(frame)
        brightness = 0.8 + (i / num_frames) * 0.4  # 0.8 to 1.2
        frame = enhancer.enhance(brightness)
        
        # Convert to base64
        img_io = io.BytesIO()
        frame.save(img_io, format='PNG')
        img_base64 = base64.b64encode(img_io.getvalue()).decode()
        frames.append(img_base64)
    
    return frames

# Web endpoint for external access
@app.function(image=image)
@modal.web_endpoint(method="POST")
def generate_video_web(request: dict) -> dict:
    """
    Web endpoint for video generation.
    Expects JSON with 'sketch' (base64) and optional 'prompt'
    """
    sketch_data = request.get("sketch", "")
    prompt = request.get("prompt", "")
    
    if not sketch_data:
        return {"error": "No sketch data provided"}
    
    try:
        frames = generate_video_simple.local(sketch_data, prompt)
        return {"frames": frames, "prompt": prompt}
    except Exception as e:
        return {"error": str(e)}
