"""Find freely licensed moving footage for a subject without opening a browser."""
import re
from urllib.parse import urlparse

import requests

from airdraw.generation.free_footage import API, HEADERS, FORMATS, MAX_BYTES, download, plain

VIDEO_CATEGORIES = {
    'computer': 'Videos of computers', 'laptop': 'Videos of laptops',
    'airplane': 'Videos of airplanes', 'plane': 'Videos of airplanes',
    'cat': 'Videos of cats', 'dog': 'Videos of dogs', 'butterfly': 'Videos of butterflies',
    'car': 'Videos of cars', 'fish': 'Videos of fish', 'boat': 'Videos of boats',
    'bird': 'Videos of birds', 'flower': 'Videos of flowers',
}
EXCLUDE = ('animation', 'animated', 'crash', 'accident', 'gameplay', 'screen recording',
           'tutorial', 'newsreel', 'advertisement', 'logo', 'compilation', 'unveils',
           'ribbon cutting', 'computer networks', 'malfunction', 'strange effect')


def find_motion(subject, session=requests):
    """Return ranked, licensed video candidates using Commons categories and search."""
    subject = ' '.join(subject.casefold().split())[:100]
    if not subject:
        return []
    words = set(re.findall(r'[a-z0-9]+', subject)) - {'a', 'an', 'the'}
    if not words:
        return []
    def query(**params):
        response = session.get(API, params=dict(action='query', format='json', **params),
                               headers=HEADERS, timeout=25)
        response.raise_for_status()
        return response.json().get('query', {})
    category = next((VIDEO_CATEGORIES[w] for w in words if w in VIDEO_CATEGORIES), None)
    titles = []
    if category:
        members = query(list='categorymembers', cmtitle='Category:' + category,
                        cmtype='file', cmlimit=100).get('categorymembers', [])
        titles.extend(item['title'] for item in members)
    if not titles:
        matches = query(list='search', srsearch='filetype:video ' + subject,
                        srnamespace=6, srlimit=40).get('search', [])
        titles.extend(item['title'] for item in matches)
    titles = list(dict.fromkeys(t for t in titles if t.lower().endswith(('.webm', '.ogv', '.mp4'))))[:50]
    if not titles:
        return []
    pages = query(titles='|'.join(titles), prop='videoinfo',
                  viprop='url|size|extmetadata').get('pages', {}).values()
    ranked = []
    for page in pages:
        info = (page.get('videoinfo') or [{}])[0]
        meta = info.get('extmetadata', {})
        field = lambda key: plain(meta.get(key, {}).get('value', ''))
        license_name = field('LicenseShortName')
        lower_license = license_name.lower()
        if (not lower_license.startswith(('cc by', 'cc0', 'public domain', 'pd-'))
                or '-nc' in lower_license or '-nd' in lower_license):
            continue
        url = info.get('url', '')
        title = page.get('title', '').removeprefix('File:')
        description = field('ImageDescription')
        text = (title + ' ' + description).casefold()
        extension = '.' + title.rsplit('.', 1)[-1].lower()
        if (extension not in FORMATS.values() or urlparse(url).hostname != 'upload.wikimedia.org'
                or urlparse(url).scheme != 'https' or not 0 < info.get('size', 0) <= MAX_BYTES
                or any(term in text for term in EXCLUDE)):
            continue
        source = info.get('descriptionurl', '')
        if urlparse(source).hostname != 'commons.wikimedia.org':
            continue
        title_words = set(re.findall(r'[a-z0-9]+', title.casefold()))
        matched = sum(w in text or w.rstrip('s') in text for w in words)
        if not matched:
            continue
        duration = info.get('duration', 0)
        score = 5 * sum(w in title_words for w in words) + 2 * matched
        score += 2 if 3 <= duration <= 60 else 0
        if 'computer' in words and 'desktop computer' in text:
            score += 5
        if any(term in text for term in ('laboratory', 'conference', 'review')):
            score -= 4
        credit = (f'{title}\nCreator: {field("Artist") or "See source page"}\n'
                  f'License: {license_name} {field("LicenseUrl")}\nSource: {source}\nChanges: None')
        ranked.append((score, {'title': title, 'url': url, 'ext': extension, 'credit': credit}))
    return [item for _, item in sorted(ranked, key=lambda pair: pair[0], reverse=True)]


def get_motion(subject):
    """Download the first usable matching clip, preserving its attribution."""
    candidates = find_motion(subject)
    for item in candidates[:3]:
        try:
            return download(item)
        except (requests.RequestException, ValueError, RuntimeError, OSError):
            continue
    raise RuntimeError('No usable freely licensed motion clip was found for this subject.')
