"""Search and download freely licensed real-motion footage from Wikimedia Commons."""
import html
import re
import time
from urllib.parse import urlparse
import requests

API = 'https://commons.wikimedia.org/w/api.php'
HEADERS = {'User-Agent': 'AirDrawStudio/1.0 (educational desktop application)'}
FORMATS = {'video/webm': '.webm', 'video/ogg': '.ogv', 'video/mp4': '.mp4'}
MAX_BYTES = 32 * 1024 * 1024


def _prefix_pages(subject, session):
    """Find video titles without CirrusSearch when Commons search is busy."""
    params = {'action':'query', 'list':'allimages', 'aiprefix':subject[:1].upper()+subject[1:],
              'ailimit':500, 'aiprop':'size|mime', 'format':'json'}
    titles = []
    for _ in range(2):
        response = session.get(API, params=params, headers=HEADERS, timeout=25)
        response.raise_for_status()
        body = response.json()
        if 'error' in body:
            raise RuntimeError('Wikimedia search is busy. Please retry later.')
        for item in body.get('query', {}).get('allimages', []):
            if item.get('mime') in FORMATS and 0 < item.get('size', 0) <= MAX_BYTES:
                titles.append(item['title'])
                if len(titles) >= 20:
                    break
        if len(titles) >= 20 or 'continue' not in body:
            break
        params.update(body['continue'])
    if not titles:
        return []
    response = session.get(API, params={'action':'query', 'titles':'|'.join(titles),
        'prop':'imageinfo', 'iiprop':'url|size|mime|extmetadata', 'format':'json'},
        headers=HEADERS, timeout=25)
    response.raise_for_status()
    return list(response.json().get('query', {}).get('pages', {}).values())


def plain(value):
    return html.unescape(re.sub(r'<[^>]*>', '', str(value or ''))).strip()


def search(subject, session=requests):
    subject = subject.strip()[:100]
    if not subject:
        raise ValueError('Enter an object to search for.')
    params = {'action':'query', 'generator':'search', 'gsrsearch':'filetype:video ' + subject,
              'gsrnamespace':6, 'gsrlimit':20, 'prop':'imageinfo',
              'iiprop':'url|size|mime|extmetadata', 'format':'json'}
    response = session.get(API, params=params, headers=HEADERS, timeout=25)
    response.raise_for_status()
    body = response.json()
    if 'error' in body:
        if body['error'].get('code') != 'cirrussearch-too-busy-error':
            raise RuntimeError('Wikimedia search is unavailable. Please retry later.')
        pages = _prefix_pages(subject, session)
    else:
        pages = body.get('query', {}).get('pages', {}).values()
    results = []
    for page in sorted(pages, key=lambda p: p.get('index', 999)):
        info = (page.get('imageinfo') or [{}])[0]
        mime = info.get('mime')
        url = info.get('url', '')
        if mime not in FORMATS or not 0 < info.get('size', 0) <= MAX_BYTES:
            continue
        if urlparse(url).scheme != 'https' or urlparse(url).hostname != 'upload.wikimedia.org':
            continue
        meta = info.get('extmetadata', {})
        def field(key):
            return plain(meta.get(key, {}).get('value', ''))
        license_name = field('LicenseShortName')
        if (not license_name.lower().startswith(('cc by', 'cc0', 'public domain', 'pd-'))
                or any(term in license_name.lower() for term in ('-nc', '-nd'))):
            continue
        source = info.get('descriptionurl', '')
        if urlparse(source).hostname != 'commons.wikimedia.org':
            continue
        title = page.get('title', '').removeprefix('File:')
        credit = f"{title}\nCreator: {field('Artist') or 'See source page'}\nLicense: {license_name} {field('LicenseUrl')}\nSource: {source}\nChanges: None"
        results.append({'title':title, 'url':url, 'ext':FORMATS[mime], 'credit':credit})
    return results


def download(item, session=requests):
    url = item['url']
    if urlparse(url).scheme != 'https' or urlparse(url).hostname != 'upload.wikimedia.org':
        raise ValueError('Invalid footage URL.')
    response = session.get(url, headers=HEADERS, timeout=40, stream=True)
    if response.status_code == 429:
        try:
            delay = int(response.headers.get('Retry-After', '10'))
        except ValueError:
            delay = 10
        response.close()
        if 0 < delay <= 15:
            time.sleep(delay)
            response = session.get(url, headers=HEADERS, timeout=40, stream=True)
        else:
            raise RuntimeError('Wikimedia is rate limiting downloads. Try again later.')
    if response.status_code == 429:
        response.close()
        raise RuntimeError('Wikimedia is rate limiting downloads. Try again later.')
    response.raise_for_status()
    data = bytearray()
    try:
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data) > MAX_BYTES:
                raise ValueError('Footage exceeds the 32 MB download limit.')
    finally:
        response.close()
    from airdraw.generation.generated_video import decode_video
    frames, fps = decode_video(bytes(data), item['ext'])
    return (item['title'], frames, bytes(data), fps, item['ext'], item['credit'])
