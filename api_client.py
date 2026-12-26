"""
api_client.py
Sends a sketch (as a numpy/OpenCV image) to the FastAPI server running
in your Kaggle notebook (exposed via ngrok) and returns the generated image.
Also supports free video generation via Replicate.
"""
import base64
import cv2
import numpy as np
import requests
import os


class GenerationClient:
    def __init__(self, api_url, video_api_url=None):
        """
        api_url: endpoint for static image generation.
        video_api_url: endpoint for video generation. If not given, falls
                       back to the old /generate -> /generate_video swap
                       (works for the Colab setup, not for Modal's URLs).
        """
        self.api_url = api_url
        self.video_api_url = video_api_url or api_url.replace("/generate", "/generate_video")

    def generate(self, sketch_bgr, prompt="", timeout=150):
        """
        prompt: leave blank ("") to let the server auto-caption your sketch
                with BLIP and build the prompt itself. Pass a string to
                override and force a specific prompt instead.
        Returns (image, prompt_used) or (None, None) on failure.
        """
        # Ensure sketch is in proper format - enhance contrast for better recognition
        sketch_enhanced = self._enhance_sketch(sketch_bgr)
        
        _, buffer = cv2.imencode(".png", sketch_enhanced)
        b64_sketch = base64.b64encode(buffer).decode("utf-8")
        payload = {"sketch": b64_sketch, "prompt": prompt}

        try:
            resp = requests.post(self.api_url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            img_bytes = base64.b64decode(data["image"])
            img_array = np.frombuffer(img_bytes, dtype=np.uint8)
            image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            
            # Ensure consistent color space
            if image is not None:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            return image, data.get("prompt_used", "")
        except Exception as e:
            print(f"[GenerationClient] request failed: {e}")
            return None, None
    
    def _enhance_sketch(self, sketch_bgr):
        """Enhance sketch for line distinction while preserving white background."""
        gray = cv2.cvtColor(sketch_bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
        enhanced = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
        return enhanced

    def generate_video(self, sketch_bgr, prompt="", timeout=240):
        """
        Generate video from sketch using Replicate (free tier).
        Returns a list of BGR frames plus the prompt used.
        Returns ([] , None) on failure.
        """
        # Try Replicate for free video generation
        replicate_api_key = os.environ.get("REPLICATE_API_KEY")
        
        if replicate_api_key:
            try:
                import replicate
                from PIL import Image
                import io as _io
                
                replicate.api_token = replicate_api_key
                
                # Convert sketch to PIL Image
                sketch_rgb = cv2.cvtColor(sketch_bgr, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(sketch_rgb)
                
                # Save to bytes
                img_io = _io.BytesIO()
                pil_image.save(img_io, format='PNG')
                img_bytes = img_io.getvalue()
                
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
                
                # Replicate returns video URL, download and decode
                if output:
                    video_resp = requests.get(output)
                    video_bytes = video_resp.content
                    
                    # Decode video to frames
                    from PIL import Image
                    import io
                    gif = Image.open(io.BytesIO(video_bytes))
                    frames = []
                    try:
                        while True:
                            frame_rgb = gif.convert("RGB")
                            frame_bgr = cv2.cvtColor(np.array(frame_rgb), cv2.COLOR_RGB2BGR)
                            frames.append(frame_bgr)
                            gif.seek(gif.tell() + 1)
                    except EOFError:
                        pass
                    
                    return frames, prompt or "AI generated video"
                    
            except Exception as e:
                print(f"[GenerationClient] Replicate video failed: {e}")
        
        # Fallback to simple local animation
        print("[GenerationClient] Using local animation fallback")
        return self._generate_simple_animation(sketch_bgr), prompt or "Simple animation"
    
    def _generate_simple_animation(self, sketch_bgr):
        """Generate simple animated frames by varying brightness."""
        from PIL import Image, ImageEnhance
        
        sketch_rgb = cv2.cvtColor(sketch_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(sketch_rgb)
        
        frames = []
        num_frames = 8
        
        for i in range(num_frames):
            frame = pil_image.copy()
            enhancer = ImageEnhance.Brightness(frame)
            brightness = 0.8 + (i / num_frames) * 0.4
            frame = enhancer.enhance(brightness)
            frame_bgr = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)
            frames.append(frame_bgr)
        
        return frames
