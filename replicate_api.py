"""Small client for Replicate official-model file predictions."""
import os
import time
from urllib.parse import urlparse

import requests

API = 'https://api.replicate.com/v1'


def api_token():
    return os.environ.get('REPLICATE_API_TOKEN') or os.environ.get('REPLICATE_API_KEY')


def predict_file(model, inputs, token=None, session=None, timeout=300):
    token = token or api_token()
    if not token:
        raise RuntimeError('Set REPLICATE_API_TOKEN to use Replicate.')
    http = session or requests.Session()
    headers = {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json',
               'Cancel-After': f'{int(timeout)}s'}
    active = False
    url = None
    try:
        response = http.post(f'{API}/models/{model}/predictions', headers=headers,
                             json={'input': inputs}, timeout=45)
        if not response.ok:
            raise RuntimeError(f'Replicate could not start generation (HTTP {response.status_code}). Check your token and credits.')
        prediction = response.json()
        prediction_id = prediction.get('id', '')
        if not prediction_id or not prediction_id.isalnum():
            raise RuntimeError('Replicate returned an invalid prediction ID.')
        url = f'{API}/predictions/{prediction_id}'
        deadline = time.monotonic() + timeout
        active = prediction.get('status') in ('starting', 'processing')
        while prediction.get('status') in ('starting', 'processing'):
            if time.monotonic() >= deadline:
                raise TimeoutError('Generation timed out.')
            time.sleep(2)
            response = http.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            prediction = response.json()
        active = False
        if prediction.get('status') != 'succeeded':
            raise RuntimeError('Generation failed or was canceled on Replicate.')
        output = prediction.get('output')
        if isinstance(output, list) and output:
            output = output[0]
        if not isinstance(output, str) or urlparse(output).scheme != 'https':
            raise RuntimeError('Replicate returned no file URL.')
        # The output host must never receive the API token.
        response = requests.get(output, timeout=60)
        response.raise_for_status()
        if not response.content:
            raise RuntimeError('Replicate returned an empty file.')
        return response.content
    finally:
        if active and url:
            try:
                http.post(url + '/cancel', headers=headers, timeout=15)
            except requests.RequestException:
                pass
        if session is None:
            http.close()
