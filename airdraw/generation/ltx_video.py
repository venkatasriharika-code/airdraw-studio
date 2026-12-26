"""Generate real image-to-video motion on Lightricks' public free GPU Space.

Only the selected scene image and motion prompt are sent. No camera frames,
credentials or paid API keys are sent. The Space may impose free usage limits.
"""
import json
import os
import time
from pathlib import Path
from urllib.parse import quote, urlparse

import cv2
import requests

SPACE = 'https://lightricks-ltx-video-distilled.hf.space'
SPACE_23 = 'https://lightricks-ltx-2-3.hf.space'
MAX_VIDEO_BYTES = 64 * 1024 * 1024


class VideoGenerationError(RuntimeError):
    pass


def _local_hf_token():
    """Use the existing Hugging Face sign-in for its free ZeroGPU allowance."""
    token = os.environ.get('HF_TOKEN', '').strip()
    if token:
        return token
    path = Path(os.environ.get('HF_HOME', str(Path.home() / '.cache' / 'huggingface'))) / 'token'
    try:
        return path.read_text(encoding='utf-8').strip()
    except OSError:
        return ''


def _retry_transfer(operation, deadline):
    """Retry transient transfer failures without submitting a second GPU job."""
    for attempt in range(3):
        try:
            return operation()
        except requests.RequestException as exc:
            status = getattr(getattr(exc, 'response', None), 'status_code', None)
            transient = isinstance(exc, (requests.ConnectionError, requests.Timeout,
                                         requests.exceptions.ChunkedEncodingError)) or status in (
                429, 502, 503, 504)
            delay = 2 ** attempt
            if not transient or attempt == 2 or time.monotonic() + delay >= deadline:
                raise
            time.sleep(delay)


def _prepare_scene(image):
    if image is None or image.ndim != 3 or min(image.shape[:2]) < 16:
        raise ValueError('A valid scene image is required.')
    h, w = image.shape[:2]
    width, height = (704, 512) if w >= h else (512, 704)
    scale = min(width/w, height/h)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    # Fill the remaining edges with a blurred copy to preserve proportions.
    background = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    background = cv2.GaussianBlur(background, (51, 51), 15)
    x, y = (width-nw)//2, (height-nh)//2
    background[y:y+nh, x:x+nw] = resized
    ok, encoded = cv2.imencode('.png', background)
    if not ok:
        raise ValueError('Could not encode the scene.')
    return encoded.tobytes(), width, height


def _video_url(output, space=SPACE):
    if not isinstance(output, list) or not output or not isinstance(output[0], dict):
        raise VideoGenerationError('The video service returned an unexpected result.')
    video = output[0].get('video') or output[0]
    url = video.get('url', '') if isinstance(video, dict) else ''
    if not url and isinstance(video, dict) and video.get('path', '').startswith('/tmp/gradio/'):
        url = space + '/gradio_api/file=' + quote(video['path'], safe='/')
    parsed = urlparse(url)
    if parsed.scheme != 'https' or parsed.hostname != urlparse(space).hostname:
        raise VideoGenerationError('The video service returned an invalid file link.')
    return url


def generate_ai_video(image, subject, session=None, timeout=240, provider='distilled'):
    """Return MP4 bytes, preview frames and fps from the free LTX-Video Space."""
    from airdraw.generation.motion_guidance import suggest_motion
    from airdraw.generation.generated_video import decode_video
    if provider not in ('distilled', 'ltx23', 'sketch', 'sketch23'):
        raise ValueError('Unknown video provider.')
    space = SPACE_23 if provider in ('ltx23', 'sketch23') else SPACE
    endpoint = 'generate_video' if space == SPACE_23 else 'image_to_video'
    png, width, height = _prepare_scene(image)
    client = session or requests.Session()
    if session is None:
        token = _local_hf_token()
        if token:
            client.headers['Authorization'] = 'Bearer ' + token
    deadline = time.monotonic() + timeout
    try:
        def upload_scene():
            upload = client.post(space + '/gradio_api/upload',
                                 files=[('files', ('scene.png', png, 'image/png'))], timeout=40)
            upload.raise_for_status()
            return upload.json()
        prompt = suggest_motion(subject)
        negative = 'flicker, morphing, distorted anatomy, changing colors, camera zoom'
        if provider in ('sketch', 'sketch23'):
            prompt = ('Transform this drawing into a photorealistic scene with natural textures and lighting. '
                      'Preserve the object shape and colors. ' + prompt)
        paths = _retry_transfer(upload_scene, deadline)
        if not isinstance(paths, list) or not paths or not isinstance(paths[0], str):
            raise VideoGenerationError('The scene upload was rejected.')
        file = {'path': paths[0], 'meta': {'_type': 'gradio.FileData'}}
        data = [prompt, negative, file, None, height, width, 'image-to-video', 2, 9, 42, True, 1, True]
        if space == SPACE_23:
            data = [file, prompt, 3.0, False, 42, True, height, width]
        response = client.post(space + '/gradio_api/call/' + endpoint, json={'data': data}, timeout=40)
        response.raise_for_status()
        job = response.json()
        event_id = job.get('event_id', '') if isinstance(job, dict) else ''
        if not isinstance(event_id, str) or not event_id or not event_id.isalnum():
            raise VideoGenerationError('The video service did not accept the job.')
        def receive_result():
            with client.get(space + '/gradio_api/call/' + endpoint + '/' + event_id,
                            stream=True, timeout=(20, max(1, deadline-time.monotonic()))) as stream:
                stream.raise_for_status()
                event = ''
                for line in stream.iter_lines(chunk_size=1, decode_unicode=True):
                    if time.monotonic() > deadline:
                        raise VideoGenerationError('The free GPU queue timed out.')
                    if line.startswith('event:'):
                        event = line.partition(':')[2].strip()
                    elif line.startswith('data:') and event in ('complete', 'error'):
                        if event == 'error':
                            detail = line.partition(':')[2].strip()
                            raise VideoGenerationError('The free GPU service rejected this job: ' + detail[:180])
                        return json.loads(line.partition(':')[2].strip())
            raise VideoGenerationError('The video service ended without a result.')
        result = _retry_transfer(receive_result, deadline)
        url = _video_url(result, space)
        def download_video():
            with client.get(url, stream=True, timeout=(20, 60)) as response:
                response.raise_for_status()
                video = bytearray()
                for chunk in response.iter_content(65536):
                    video.extend(chunk)
                    if len(video) > MAX_VIDEO_BYTES:
                        raise VideoGenerationError('The generated video exceeds the preview limit.')
                return video
        video = _retry_transfer(download_video, deadline)
        frames, fps = decode_video(bytes(video))
        return bytes(video), frames, fps
    except (requests.RequestException, ValueError, KeyError, TypeError, RuntimeError) as exc:
        if isinstance(exc, VideoGenerationError):
            raise
        raise VideoGenerationError('The free Lightricks GPU service is unavailable or at its quota.') from exc
    finally:
        if session is None:
            client.close()
