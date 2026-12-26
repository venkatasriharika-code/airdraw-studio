"""Hosted sketch-to-image and image-to-video services for AirDraw."""
import base64
import io
import math
import os
import time

import cv2
import numpy as np
import requests

HF_IMAGE_MODEL = "black-forest-labs/FLUX.2-dev"
AI_HORDE_URL = "https://aihorde.net/api/v2"
AI_HORDE_ANON_KEY = "0000000000"
AI_HORDE_AGENT = "AirDraw:1.0:local-client"
MAX_ATTEMPTS = 3

# Wan 2.2 image-to-video, fast/cheap variant on Replicate. A real hosted
# video diffusion model (Alibaba, Apache-2.0 weights), not an aggregator.
REPLICATE_VIDEO_MODEL = "wan-video/wan-2.2-i2v-fast"


def _strong_negatives(prompt):
    """Return negatives. If the prompt clearly asks for a person we only
    remove low-quality artefacts; otherwise we nuke anything human."""
    # Only inspect the subject clause. The rest of AirDraw's prompt can
    # contain negated terms such as "Do NOT generate people"; those must not
    # be mistaken for a request to generate a person.
    p = (prompt or "").split(".", 1)[0].lower()
    explicitly_person = any(
        kw in p
        for kw in (
            "woman", "women", "man", "men", "girl", "boy", "person", "people",
            "human", "face", "portrait", "lady", "gentleman", "male", "female",
            "baby", "child", "kid", "figure", "character", "bust", "head",
        )
    )
    if explicitly_person:
        return "low quality, blurry, deformed, ugly, bad anatomy, watermark, text, logo, signature"
    return (
        "woman, women, man, men, girl, boy, person, people, human, humans, "
        "face, faces, portrait, portraits, character, figure, lady, gentleman, "
        "male, female, child, baby, head, bust, personage, girl, lady, queen, "
        "princess, prince, boy, model, celebrity, actress, actor, "
        "low quality, blurry, deformed, ugly, watermark, text, logo, signature, "
        "extra limbs, bad anatomy, disfigured"
    )


class HumanDetector:
    """Lightweight OpenCV Haar cascade wrapper. Returns True when the
    generated image looks like it contains a human face / upper body.

    IMPORTANT: gracefully degrades to "always False" (no filter) when the
    local OpenCV install doesn't expose CascadeClassifier or is missing
    the XML data files. The rest of the pipeline still blocks people via
    negative prompts + subject lock + coloured-sketch fallback.
    """

    def __init__(self):
        self.enabled = False
        self._face = None
        self._profile = None
        self._upper = None
        self._face_ok = False
        self._profile_ok = False
        self._upper_ok = False

        try:
            CascadeClassifier = getattr(cv2, "CascadeClassifier", None) or getattr(
                cv2, "BaseCascadeClassifier", None
            )
            data_dir = getattr(cv2, "data", None)
            haarcascades = os.path.join(data_dir.haarcascades, "") if (
                data_dir and getattr(data_dir, "haarcascades", None)
            ) else ""
        except Exception as e:
            print(f"[HumanDetector] OpenCV cascade API unavailable: {e}")
            CascadeClassifier = None
            haarcascades = ""

        if not CascadeClassifier or not haarcascades:
            print("[HumanDetector] disabled (Haar cascades unavailable in this OpenCV build; using prompt-only blocking)")
            return

        try:
            self._face = CascadeClassifier()
            self._profile = CascadeClassifier()
            self._upper = CascadeClassifier()

            face_xml = os.path.join(haarcascades, "haarcascade_frontalface_default.xml")
            profile_xml = os.path.join(haarcascades, "haarcascade_profileface.xml")
            upper_xml = os.path.join(haarcascades, "haarcascade_upperbody.xml")

            self._face_ok = os.path.exists(face_xml) and self._face.load(face_xml)
            self._profile_ok = os.path.exists(profile_xml) and self._profile.load(profile_xml)
            self._upper_ok = os.path.exists(upper_xml) and self._upper.load(upper_xml)
            self.enabled = self._face_ok or self._profile_ok or self._upper_ok
        except Exception as e:
            print(f"[HumanDetector] cascade setup failed: {e}")
            self.enabled = False

        if not self.enabled:
            print("[HumanDetector] disabled (using prompt-only blocking for people)")
        else:
            sources = []
            if self._face_ok:
                sources.append("frontal-face")
            if self._profile_ok:
                sources.append("profile-face")
            if self._upper_ok:
                sources.append("upper-body")
            print(f"[HumanDetector] enabled via: {', '.join(sources)}")

    def contains_human(self, image_bgr, min_face_size=(70, 70)):
        if not self.enabled or image_bgr is None:
            return False
        try:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            if self._face_ok:
                faces = self._face.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=min_face_size)
                if len(faces) > 0:
                    print(f"[HumanDetector] rejected: {len(faces)} frontal face(s) detected")
                    return True
            if self._profile_ok:
                prof = self._profile.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=min_face_size)
                if len(prof) > 0:
                    print(f"[HumanDetector] rejected: {len(prof)} profile face(s) detected")
                    return True
            if self._upper_ok:
                upper = self._upper.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=3, minSize=(120, 120))
                if len(upper) > 0:
                    print(f"[HumanDetector] rejected: {len(upper)} upper-body(ies) detected")
                    return True
        except Exception as e:
            print(f"[HumanDetector] check failed: {e}")
        return False


class FreeAIClient:
    def __init__(self):
        self._hf_key = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HF_API_TOKEN")
            or os.environ.get("HUGGINGFACE_TOKEN")
        )
        self.detector = HumanDetector()

    # ---------- sketch preprocessing ----------

    def _enhance(self, sketch_bgr):
        gray = cv2.cvtColor(sketch_bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY)
        mask = 255 - thresh
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dilated = cv2.dilate(mask, kernel, iterations=1)
        blurred = cv2.GaussianBlur(dilated, (3, 3), 0)
        _, strong = cv2.threshold(blurred, 30, 255, cv2.THRESH_BINARY)
        return cv2.cvtColor(255 - strong, cv2.COLOR_GRAY2BGR)

    def _encode(self, bgr, size=768):
        img = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise ValueError("PNG encode failed")
        return buf.tobytes()

    def _palette_names(self, sketch_bgr, max_colors=3):
        """Extract dominant saturated color names from the user's sketch."""
        if sketch_bgr is None or sketch_bgr.size == 0:
            return []
        hsv = cv2.cvtColor(sketch_bgr, cv2.COLOR_BGR2HSV)
        mask = (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 60)
        if not np.any(mask):
            return []
        hue = hsv[:, :, 0][mask]
        names = np.select(
            [
                (hue < 8) | (hue >= 170),
                (hue >= 8) & (hue < 18),
                (hue >= 18) & (hue < 35),
                (hue >= 35) & (hue < 85),
                (hue >= 85) & (hue < 100),
                (hue >= 100) & (hue < 130),
                (hue >= 130) & (hue < 160),
            ],
            ["red", "orange", "yellow", "green", "cyan", "blue", "purple"],
            default="pink",
        )
        unique, counts = np.unique(names, return_counts=True)
        ranked = sorted(zip(unique.tolist(), counts.tolist()), key=lambda item: item[1], reverse=True)
        min_pixels = max(8, int(mask.sum() * 0.015))
        return [name for name, count in ranked if count >= min_pixels][:max_colors]

    def _decode(self, content):
        if not content:
            return None
        arr = np.frombuffer(content, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    # ---------- generation backends ----------

    def _hf_img2img(self, sketch_png, prompt, negative_prompt, guidance=8.0, timeout=180):
        if not self._hf_key:
            print("[HF] HF_TOKEN is not set; skipping hosted image-to-image")
            return None
        print(f"[HF] image-to-image model={HF_IMAGE_MODEL}")
        try:
            from huggingface_hub import InferenceClient

            client = InferenceClient(provider="fal-ai", api_key=self._hf_key, timeout=timeout)
            result = client.image_to_image(
                sketch_png,
                prompt=prompt,
                negative_prompt=negative_prompt,
                guidance_scale=guidance,
                num_inference_steps=30,
                model=HF_IMAGE_MODEL,
            )
            if result is None:
                return None
            return cv2.cvtColor(np.asarray(result.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception as e:
            print(f"[HF] img2img error: {e}")
            return None

    def _horde_img2img(self, sketch_png, prompt, negative_prompt, timeout=240, strength=.55):
        """Generate anonymously with AI Horde, optionally using a reference image."""
        headers = {
            "apikey": AI_HORDE_ANON_KEY,
            "Client-Agent": AI_HORDE_AGENT,
            "Content-Type": "application/json",
        }
        payload = {
            "prompt": f"{prompt}### {negative_prompt}",
            "params": {
                "width": 512,
                "height": 512,
                "steps": 25,
                "cfg_scale": 7.5,
                "denoising_strength": max(0.0, min(1.0, float(strength))),
                "n": 1,
            },
            "nsfw": False,
            "censor_nsfw": True,
        }
        if sketch_png is not None:
            payload["source_image"] = base64.b64encode(sketch_png).decode("ascii")
            payload["source_processing"] = "img2img"
        else:
            payload["params"].pop("denoising_strength", None)
        request_id = None
        completed = False
        deadline = time.monotonic() + timeout
        try:
            response = requests.post(
                f"{AI_HORDE_URL}/generate/async", headers=headers, json=payload, timeout=30
            )
            response.raise_for_status()
            request_id = response.json().get("id")
            if not request_id:
                raise ValueError("AI Horde returned no request ID")

            while time.monotonic() < deadline:
                check = requests.get(
                    f"{AI_HORDE_URL}/generate/check/{request_id}",
                    headers=headers,
                    timeout=20,
                )
                check.raise_for_status()
                state = check.json()
                if state.get("faulted"):
                    raise RuntimeError("AI Horde generation failed")
                if state.get("done"):
                    result = requests.get(
                        f"{AI_HORDE_URL}/generate/status/{request_id}",
                        headers=headers,
                        timeout=20,
                    )
                    result.raise_for_status()
                    generations = result.json().get("generations") or []
                    if not generations or not generations[0].get("img"):
                        raise ValueError("AI Horde completed without an image")
                    image_value = generations[0]["img"]
                    if image_value.startswith("data:"):
                        image_value = image_value.split(",", 1)[1]
                    if image_value.startswith("http://") or image_value.startswith("https://"):
                        image_response = requests.get(image_value, timeout=30)
                        image_response.raise_for_status()
                        image_bytes = image_response.content
                    else:
                        image_bytes = base64.b64decode(image_value)
                    image = self._decode(image_bytes)
                    completed = image is not None
                    return image
                time.sleep(4)
            raise TimeoutError("AI Horde queue timed out")
        except Exception as e:
            print(f"[AI Horde] img2img error: {e}")
            return None
        finally:
            if request_id and not completed:
                try:
                    requests.delete(
                        f"{AI_HORDE_URL}/generate/status/{request_id}",
                        headers=headers,
                        timeout=10,
                    )
                except Exception:
                    pass

    def _colored_sketch(self, sketch_bgr, prompt):
        """Absolute last-resort 'generation': gently tint the sketch with
        the average palette suggested by the prompt keyword. Never shows
        a human because it's literally just your sketch."""
        if sketch_bgr is None:
            return None
        h, w = sketch_bgr.shape[:2]
        gray = cv2.cvtColor(sketch_bgr, cv2.COLOR_BGR2GRAY)
        # foreground mask
        mask = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)[1].astype(np.float32) / 255.0
        # paper gradient tint
        tint = np.zeros((h, w, 3), dtype=np.float32)
        p = (prompt or "").lower()
        if "flower" in p:
            tint[:] = (230.0, 210.0, 255.0)  # BGR lavender/pink paper
        elif "tree" in p or "leaf" in p or "plant" in p or "garden" in p:
            tint[:] = (200.0, 245.0, 210.0)
        elif "sun" in p or "star" in p:
            tint[:] = (180.0, 230.0, 255.0)
        elif "water" in p or "ocean" in p or "sea" in p or "fish" in p:
            tint[:] = (245.0, 220.0, 170.0)
        elif "fire" in p or "candle" in p:
            tint[:] = (150.0, 180.0, 255.0)
        else:
            tint[:] = (245.0, 245.0, 245.0)
        paper = np.ones((h, w, 3), dtype=np.float32) * 255.0
        paper = paper * (1.0 - mask[:, :, None]) + tint * mask[:, :, None]
        # darken lines to near-black ink
        line_color = np.array([20, 20, 28], dtype=np.float32)
        out = paper.copy()
        out[mask > 0.1] = paper[mask > 0.1] * 0.55 + line_color * 0.45
        return np.clip(out, 0, 255).astype(np.uint8)

    # ---------- public API ----------

    def generate(self, sketch_bgr, prompt="", timeout=180):
        # The classic interface also uses the no-payment text-guided provider.
        from airdraw.generation.scene_service import create_text_scene
        try:
            image, provider = create_text_scene(sketch_bgr, prompt)
            return image, f'{prompt} ({provider})'
        except (ValueError, RuntimeError) as exc:
            return None, str(exc)

    def generate_video(self, sketch_bgr, prompt="", still_bgr=None, still_url=None, timeout=300, num_frames=16):
        return [], 'Paid video is disabled. Use Studio to find free real footage.'
