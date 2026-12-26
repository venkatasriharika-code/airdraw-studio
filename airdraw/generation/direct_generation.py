"""Free image generation and local cinematic video rendering for Studio."""
from airdraw.paths import PROJECT_ROOT
from collections import OrderedDict
import hashlib
import html
from pathlib import Path
import re
import threading
import time
from urllib.parse import quote, unquote, urlparse

import cv2
import numpy as np
import requests

_cache = OrderedDict()
_lock = threading.Lock()
ROOT = PROJECT_ROOT


def image_subject(subject):
    """Disambiguate everyday objects in text-guided image prompts."""
    if subject.casefold().strip() in ('computer', 'pc', 'desktop', 'desktop computer'):
        return 'a modern desktop computer with a flat monitor, keyboard and mouse'
    if subject.casefold().strip() in ('house', 'home'):
        return 'a single detached house with a visible front door, windows, and entrance gate'
    if subject.casefold().strip() in ('sunflower', 'sunflowers'):
        return ('one single sunflower, entire bloom facing the camera, fully visible yellow petals '
                'and detailed brown seed head, natural green stem and leaves, soft blurred background')
    if subject.casefold().strip() == 'apple':
        return 'a single apple with a clearly visible green leaf attached to its stem'
    return subject


def _licensed_image(item, headers):
    try:
        meta = item.get('extmetadata', {})
        license_name = meta.get('LicenseShortName', {}).get('value', '')
        if (not any(term in license_name.lower() for term in ('cc by', 'cc0', 'public domain'))
                or any(term in license_name.lower() for term in ('-nc', '-nd'))):
            return None
        url = item.get('thumburl', '')
        if urlparse(url).hostname not in ('upload.wikimedia.org', 'thumb.wikimedia.org'):
            return None
        response = requests.get(url, headers=headers, timeout=20)
        response.raise_for_status()
        if len(response.content) > 12 * 1024 * 1024:
            return None
        image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None
        filename = unquote(urlparse(item.get('url', '')).path.rsplit('/', 1)[-1])
        author = html.unescape(re.sub(r'<[^>]+>', '', meta.get('Artist', {}).get('value', 'Unknown')))
        credit = (f'{filename}\n{author}\n{license_name}\n' + item.get('descriptionurl', '') +
                  '\n' + meta.get('LicenseUrl', {}).get('value', ''))
        return image, credit
    except (requests.RequestException, ValueError, KeyError, StopIteration, cv2.error):
        return None


def reference_image(subject):
    """Fetch a freely licensed Wikimedia reference and its attribution."""
    if subject.casefold().strip() in ('butterfly', 'butterflies'):
        folder = ROOT/'assets'/'references'
        image = cv2.imread(str(folder/'butterfly.jpg'))
        if image is not None:
            return image, (folder/'butterfly.credits.txt').read_text(encoding='utf-8')
    if subject.casefold().strip() in ('sunflower', 'sunflowers'):
        folder = ROOT/'assets'/'references'
        image = cv2.imread(str(folder/'sunflower_front.jpg'))
        if image is not None:
            return image, (folder/'sunflower_front.credits.txt').read_text(encoding='utf-8')
    if subject.casefold().strip() in ('computer', 'pc', 'desktop', 'desktop computer'):
        folder = ROOT/'assets'/'references'
        image = cv2.imread(str(folder/'desktop_computer.jpg'))
        if image is not None:
            return image, (folder/'desktop_computer.credits.txt').read_text(encoding='utf-8')
    headers = {'User-Agent': 'AirDrawStudio/1.0 (educational desktop application)'}
    try:
        def get_json(url, **params):
            response = requests.get(url, params=params, headers=headers, timeout=15)
            response.raise_for_status()
            return response.json()

        page = get_json('https://en.wikipedia.org/api/rest_v1/page/summary/' +
                        quote(subject.replace(' ', '_'), safe=''))
        if page.get('type') == 'disambiguation':
            return None
        source = urlparse(page.get('originalimage', {}).get('source', ''))
        commons = 'https://commons.wikimedia.org/w/api.php'
        if source.hostname == 'upload.wikimedia.org' and '/commons/' in source.path:
            name = 'File:' + unquote(source.path.rsplit('/', 1)[-1])
            pages = get_json(commons, action='query', titles=name, prop='imageinfo',
                             iiprop='url|extmetadata', iiurlwidth=768, format='json')['query']['pages']
            item = next(iter(pages.values())).get('imageinfo', [None])[0]
            result = _licensed_image(item, headers) if item else None
            if result:
                return result
        # The main page image may have a license unsuitable for reuse. Look for
        # a freely licensed photograph in its Commons category instead.
        qid = page.get('wikibase_item', '')
        if not re.fullmatch(r'Q\d+', qid):
            return None
        entities = get_json('https://www.wikidata.org/wiki/Special:EntityData/' + qid + '.json')['entities']
        claims = entities[qid]['claims'].get('P373', [])
        category = claims[0]['mainsnak']['datavalue']['value']
        members = get_json(commons, action='query', list='categorymembers', cmtitle='Category:' + category,
                           cmtype='file', cmlimit=40, format='json')['query']['categorymembers']
        titles = [m['title'] for m in members if m['title'].lower().endswith(('.jpg', '.jpeg'))]
        if not titles:
            return None
        pages = get_json(commons, action='query', titles='|'.join(titles), prop='imageinfo',
                         iiprop='url|extmetadata', iiurlwidth=768, format='json')['query']['pages']
        for candidate in pages.values():
            items = candidate.get('imageinfo', [])
            if items:
                result = _licensed_image(items[0], headers)
                if result:
                    return result
    except (requests.RequestException, ValueError, KeyError, IndexError, StopIteration, cv2.error):
        pass
    return None


def generate_image(subject, sketch):
    """Request a free text-guided image. Only the subject and color hints leave the PC."""
    from airdraw.generation.scene_service import color_layout_hint
    from airdraw.generation.free_ai_client import FreeAIClient
    subject = ' '.join(subject.split())[:100]
    if not subject or sketch is None or sketch.ndim != 3:
        raise ValueError('A drawing and object name are required.')
    # These two reviewed photographs provide a reliable, correctly identified
    # fallback when the free image provider returns an unrelated subject.
    # Return attribution so Studio labels the result as a reference photo.
    if subject.casefold() in ('sunflower', 'sunflowers', 'butterfly', 'butterflies'):
        reference = reference_image(subject)
        if reference:
            image, credit = reference
            return image.copy(), credit
    palette = FreeAIClient()._palette_names(sketch)
    colors = (' Colors: ' + ', '.join(palette) + '.') if palette else ''
    prompt = ('professional editorial photograph of ' + image_subject(subject).lower()
              + ', beautiful natural lighting, balanced composition, realistic textures, crisp subject detail, subtle depth of field'
              + colors + color_layout_hint(sketch))
    seed = int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:4], 'big') % 2147483647
    with _lock:
        if prompt in _cache:
            _cache.move_to_end(prompt)
            image, credit = _cache[prompt]
            return image.copy(), credit
        image = None
        for attempt in range(2):
            try:
                response = requests.get('https://image.pollinations.ai/prompt/' + quote(prompt, safe=''),
                                        params={'width': 512, 'height': 512, 'seed': seed},
                                        timeout=(10, 35))
                if response.status_code in (402, 429):
                    break
                response.raise_for_status()
                if response.headers.get('Content-Type', '').lower().startswith('image/'):
                    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
                if image is not None:
                    break
            except requests.RequestException:
                if attempt == 0:
                    time.sleep(2)
        credit = ''
        if image is None:
            reference = reference_image(subject)
            if reference:
                image, credit = reference
        if image is None:
            raise RuntimeError('Image services are unavailable. Your drawing is still here.')
        if credit:
            return image.copy(), credit
        _cache[prompt] = (image, credit)
        while len(_cache) > 4:
            _cache.popitem(last=False)
        return image.copy(), credit


