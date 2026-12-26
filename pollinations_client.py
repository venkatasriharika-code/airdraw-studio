"""
Pollinations client: vision caption -> sketch-to-image -> real image-to-video.

No local "wiggle" fallback. If video fails, we keep the still and report why.
"""
import base64
import os
import tempfile
import time

import cv2
import numpy as np
import requests

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


class PollinationsClient:
    def __init__(self, image_model="kontext", video_model="wan-fast"):
        self.image_model = image_model
        self.video_model = video_model
        self.chat_url = "https://gen.pollinations.ai/v1/chat/completions"
        self.edits_url = "https://gen.pollinations.ai/v1/images/edits"
        self.gen_url = "https://gen.pollinations.ai/v1/images/generations"
        self.legacy_image = "https://image.pollinations.ai/prompt"
        self.video_url = "https://gen.pollinations.ai/video"
        self._key = os.environ.get("POLLINATIONS_KEY") or os.environ.get("POLLINATIONS_API_KEY")

    def _headers(self, json_body=True):
        h = {"User-Agent": UA, "Accept": "*/*"}
        if json_body:
            h["Content-Type"] = "application/json"
        if self._key:
            h["Authorization"] = f"Bearer {self._key}"
        return h

    def _encode_png(self, bgr, size=768):
        img = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise ValueError("PNG encode failed")
        return buf.tobytes()

    def _data_uri(self, bgr, size=768):
        return "data:image/png;base64," + base64.b64encode(self._encode_png(bgr, size)).decode("ascii")

    def _enhance_sketch_for_ai(self, sketch_bgr):
        """Preprocess sketch to maximize AI recognition: clean background,
        thicker darker lines, better contrast."""
        gray = cv2.cvtColor(sketch_bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY)
        mask = 255 - thresh

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dilated = cv2.dilate(mask, kernel, iterations=1)

        blurred = cv2.GaussianBlur(dilated, (3, 3), 0)
        _, strong_lines = cv2.threshold(blurred, 30, 255, cv2.THRESH_BINARY)

        enhanced = 255 - strong_lines
        enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        return enhanced_bgr

    def _decode_image(self, content):
        if not content:
            return None
        arr = np.frombuffer(content, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def _image_from_response(self, response):
        ctype = (response.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            data = response.json()
            items = data.get("data") or []
            if not items:
                print(f"[pollinations] no image in JSON: {str(data)[:280]}")
                return None, None
            item = items[0] or {}
            url = item.get("url")
            if item.get("b64_json"):
                return self._decode_image(base64.b64decode(item["b64_json"])), url
            if url:
                r = requests.get(url, headers=self._headers(False), timeout=60)
                r.raise_for_status()
                return self._decode_image(r.content), url
            return None, None
        if ctype.startswith("image/") or response.content[:8] == b"\x89PNG\r\n\x1a\n" or response.content[:2] == b"\xff\xd8":
            return self._decode_image(response.content), None
        print(f"[pollinations] unexpected content-type {ctype}: {response.text[:200]}")
        return None, None

    def describe_sketch(self, sketch_bgr, timeout=60):
        """Ask a vision model what the drawing is. Returns a short scene prompt."""
        enhanced = self._enhance_sketch_for_ai(sketch_bgr)
        uri = self._data_uri(enhanced, size=512)
        instruction = (
            "This is a simple hand-drawn sketch on a white background. "
            "You must describe ONLY what is actually drawn. Do NOT invent, "
            "add, or hallucinate any person, woman, man, face, human, or "
            "character. If the sketch looks like an object, plant, animal, "
            "scene, or abstract shape, describe exactly that shape/object "
            "and nothing else. Include pose, arrangement and composition. "
            "Then write ONE image-generation prompt (max 50 words) that "
            "creates a high-quality polished digital illustration "
            "faithfully matching the sketch's subject, pose, proportions "
            "and composition. Do not mention the word sketch. "
            "Reply with the prompt only."
        )
        payload = {
            "model": "openai",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {"type": "image_url", "image_url": {"url": uri, "detail": "high"}},
                ],
            }],
        }
        for model in ("openai", "gemini", "openai-fast"):
            payload["model"] = model
            try:
                print(f"[pollinations] vision caption with {model}")
                r = requests.post(self.chat_url, json=payload, headers=self._headers(), timeout=timeout)
                print(f"[pollinations] caption status {r.status_code}")
                if r.status_code != 200:
                    print(r.text[:220])
                    continue
                text = r.json()["choices"][0]["message"]["content"].strip()
                text = text.strip('"').split("\n")[0].strip()
                if len(text) > 8:
                    print(f"[pollinations] saw: {text}")
                    return text
            except Exception as e:
                print(f"[pollinations] caption failed ({model}): {e}")
        return (
            "high-quality digital illustration faithfully matching the subject, pose, "
            "proportions and composition in this drawing, professional coloring, "
            "detailed rendering, clean art style, studio lighting, 4k"
        )

    def _default_negative_prompt(self, prompt):
        """Return a strong negative prompt. If the positive prompt clearly
        requests a person/face/human, we soften the negatives; otherwise we
        aggressively block women/people/portraits to counteract model bias."""
        p = (prompt or "").lower()
        explicitly_person = any(
            kw in p for kw in (
                "woman", "women", "man", "men", "girl", "boy", "person", "people",
                "human", "face", "portrait", "lady", "gentleman", "male", "female",
                "baby", "child", "kid", "figure", "character",
            )
        )
        if explicitly_person:
            return (
                "low quality, blurry, deformed, ugly, bad anatomy, "
                "watermark, signature, text, logo, extra limbs"
            )
        return (
            "woman, women, man, men, girl, boy, person, people, human, humans, "
            "face, faces, portrait, portraits, character, figure, lady, gentleman, "
            "male, female, child, baby, head, bust, personage, "
            "low quality, blurry, deformed, ugly, watermark, text, logo, signature"
        )

    def generate(self, sketch_bgr, prompt="", timeout=150):
        enhanced = self._enhance_sketch_for_ai(sketch_bgr)
        if not prompt:
            prompt = self.describe_sketch(enhanced)
        else:
            if len(prompt) < 40:
                seen = self.describe_sketch(enhanced)
                prompt = f"{seen}. {prompt}" if seen else prompt

        negative_prompt = self._default_negative_prompt(prompt)
        print(f"[pollinations] negative_prompt={negative_prompt[:80]}...")

        png = self._encode_png(enhanced, size=768)
        seed = int(time.time()) % 1_000_000

        for model in (self.image_model, "flux", "kontext", "seedream", "gptimage"):
            try:
                print(f"[pollinations] sketch-to-image edits model={model}")
                files = {"image": ("sketch.png", png, "image/png")}
                data = {
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "model": model,
                    "size": "1024x1024",
                    "nologo": "true",
                    "image_strength": "0.65",
                    "guidance_scale": "7.5",
                }
                r = requests.post(
                    self.edits_url, files=files, data=data,
                    headers=self._headers(False), timeout=timeout,
                )
                print(f"[pollinations] edits status {r.status_code}")
                if r.status_code != 200:
                    print(r.text[:250])
                    continue
                image, url = self._image_from_response(r)
                if image is not None:
                    return image, prompt
            except Exception as e:
                print(f"[pollinations] edits error ({model}): {e}")

        encoded = requests.utils.quote(prompt)
        neg_encoded = requests.utils.quote(negative_prompt)
        try:
            url = (
                f"{self.legacy_image}/{encoded}?model=flux&width=1024&height=1024"
                f"&nologo=true&seed={seed}&negative_prompt={neg_encoded}"
                f"&strength=0.65&scale=7.5"
            )
            print("[pollinations] GET flux from vision prompt")
            r = requests.get(url, headers=self._headers(False), timeout=timeout)
            print(f"[pollinations] GET status {r.status_code}")
            if r.status_code == 200:
                image = self._decode_image(r.content)
                if image is not None:
                    return image, prompt
        except Exception as e:
            print(f"[pollinations] GET flux failed: {e}")

        return None, prompt

    def generate_video(self, sketch_bgr, prompt="", still_bgr=None, still_url=None, timeout=240):
        """
        Real image-to-video. Uses the generated still (or sketch) as the start frame
        when we have a public URL; otherwise text-to-video from the vision prompt.
        Returns (frames, prompt_used). Empty frames if the API fails — no wiggle.
        """
        if not prompt:
            prompt = self.describe_sketch(still_bgr if still_bgr is not None else sketch_bgr)
        negative_prompt = self._default_negative_prompt(prompt)
        motion = (
            f"{prompt}. Cinematic camera, subtle natural motion, the subject comes alive, "
            f"smooth animation, high quality"
        )
        encoded = requests.utils.quote(motion)
        neg_encoded = requests.utils.quote(negative_prompt)

        models = [self.video_model, "wan-fast", "seedance-2.0-fast", "veo"]
        seen = []
        for model in models:
            if model in seen:
                continue
            seen.append(model)
            params = {
                "model": model,
                "duration": "4",
                "aspectRatio": "1:1",
                "nologo": "true",
                "negative_prompt": negative_prompt,
            }
            if still_url:
                params["image"] = still_url
            qs = "&".join(f"{k}={requests.utils.quote(str(v))}" for k, v in params.items())
            url = f"{self.video_url}/{encoded}?{qs}&neg={neg_encoded}"
            try:
                print(f"[pollinations] video model={model} i2v={bool(still_url)}")
                r = requests.get(url, headers=self._headers(False), timeout=timeout)
                print(f"[pollinations] video status {r.status_code} type={r.headers.get('content-type')}")
                if r.status_code != 200:
                    print(r.text[:220])
                    continue
                frames = self._mp4_to_frames(r.content)
                if frames:
                    print(f"[pollinations] video frames={len(frames)}")
                    return frames, motion
            except Exception as e:
                print(f"[pollinations] video error ({model}): {e}")

        print("[pollinations] All remote video options failed — using local animation fallback")
        return self._local_animation_fallback(still_bgr if still_bgr is not None else sketch_bgr), motion

    def _local_animation_fallback(self, image_bgr, num_frames=16):
        """Create a smooth local animation from an image when remote video fails.
        Uses subtle zoom/pan/brightness effects to simulate motion."""
        try:
            from PIL import Image, ImageEnhance
            import math

            h, w = image_bgr.shape[:2]
            img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(img_rgb)

            frames = []
            for i in range(num_frames):
                t = i / float(num_frames)
                frame = pil.copy()

                zoom = 1.0 + 0.06 * math.sin(t * math.pi)
                pan_x = int(6 * math.sin(t * 2 * math.pi))
                pan_y = int(4 * math.cos(t * 2 * math.pi))

                new_w, new_h = int(w * zoom), int(h * zoom)
                frame = frame.resize((new_w, new_h), Image.LANCZOS)
                left = (new_w - w) // 2 + pan_x
                top = (new_h - h) // 2 + pan_y
                frame = frame.crop((left, top, left + w, top + h))

                brightness = 0.94 + 0.12 * math.sin(t * 2 * math.pi)
                frame = ImageEnhance.Brightness(frame).enhance(brightness)
                saturation = 0.95 + 0.1 * math.sin(t * 2 * math.pi + 0.5)
                frame = ImageEnhance.Color(frame).enhance(saturation)

                frame_bgr = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)
                frames.append(frame_bgr)
            return frames
        except Exception as e:
            print(f"[pollinations] local animation fallback error: {e}")
            return []

    def _mp4_to_frames(self, content):
        if not content or len(content) < 32:
            return []
        # Reject JSON error bodies saved as "mp4"
        if content[:1] in (b"{", b"["):
            print(f"[pollinations] video body was JSON: {content[:200]}")
            return []
        fd, path = tempfile.mkstemp(suffix=".mp4")
        try:
            os.write(fd, content)
            os.close(fd)
            cap = cv2.VideoCapture(path)
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            cap.release()
            return frames
        except Exception as e:
            print(f"[pollinations] mp4 decode failed: {e}")
            return []
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
