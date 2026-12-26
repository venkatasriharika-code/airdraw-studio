"""Search Internet Archive for explicitly public domain video."""
import re
from urllib.parse import quote, urlparse

import requests

HEADERS = {'User-Agent': 'AirDrawStudio/1.0'}
LIMIT = 32 * 1024 * 1024


def search(subject):
    words = re.findall(r'[a-z0-9]+', subject.casefold())[:6]
    if not words:
        return []
    phrase = ' '.join(words)
    query = (f'mediatype:movies AND title:"{phrase}" AND '
             '(licenseurl:*publicdomain* OR licenseurl:*licenses/publicdomain*)')
    response = requests.get('https://archive.org/advancedsearch.php',
        params={'q': query, 'output': 'json', 'rows': 12,
                'fl[]': ['identifier', 'title', 'licenseurl']},
        headers=HEADERS, timeout=12)
    response.raise_for_status()
    results = []
    for doc in response.json().get('response', {}).get('docs', [])[:4]:
        identifier = doc.get('identifier', '')
        license_url = doc.get('licenseurl', '')
        if (not re.fullmatch(r'[A-Za-z0-9_.-]+', identifier) or
            urlparse(license_url).hostname not in ('creativecommons.org', 'www.creativecommons.org') or
            '/publicdomain/' not in license_url and '/licenses/publicdomain/' not in license_url):
            continue
        try:
            meta = requests.get('https://archive.org/metadata/' + identifier, headers=HEADERS, timeout=12)
            meta.raise_for_status()
            files = meta.json().get('files', [])
            choices = [f for f in files if f.get('name', '').lower().endswith('.mp4')
                       and str(f.get('size', '')).isdigit()
                       and 0 < int(f['size']) <= LIMIT]
            if not choices:
                continue
            file = min(choices, key=lambda f: int(f['size']))
            url = 'https://archive.org/download/' + identifier + '/' + quote(file['name'], safe='')
            title = str(doc.get('title', identifier))
            credit = f'{title}\nSource: https://archive.org/details/{identifier}\nLicense: {license_url}'
            results.append({'title': title, 'url': url, 'ext': '.mp4', 'credit': credit})
            if len(results) >= 4:
                break
        except (requests.RequestException, ValueError, KeyError):
            continue
    return results


def download(item):
    from airdraw.generation.generated_video import decode_video
    if urlparse(item['url']).hostname != 'archive.org':
        raise ValueError('Invalid archive URL.')
    with requests.get(item['url'], headers=HEADERS, stream=True, timeout=30) as response:
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data) > LIMIT:
                raise ValueError('Video exceeds download limit.')
    frames, fps = decode_video(bytes(data), '.mp4')
    return item['title'], frames, bytes(data), fps, '.mp4', item['credit']
