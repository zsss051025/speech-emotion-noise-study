"""Fetch the pinned CREMA-D held-out waveforms and verify Git-LFS integrity."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import threading
import time
import wave

import requests

from download_cremad_pilot import ROOT, REPO, REVISION, sha

OUT = ROOT / 'outputs/reproduction-emotion2vec/frame_restoration_holdout'
DATA = ROOT / 'data/cremad-restoration-holdout'
PROTOCOL = ROOT / 'reproduction/emotion2vec/FRAME_RESTORATION_HOLDOUT_PROTOCOL.md'
THREAD = threading.local()


def fetch(url):
    if not hasattr(THREAD, 'session'):
        THREAD.session = requests.Session()
        THREAD.session.headers['User-Agent'] = 'speech-emotion-research-pilot/1.0'
    for attempt in range(3):
        try:
            response = THREAD.session.get(url, timeout=(10, 25))
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            if attempt == 2 or getattr(exc.response, 'status_code', None) in (403, 429):
                raise
            time.sleep(attempt + 1)


def atomic_write(path, contents):
    partial = path.with_suffix(path.suffix + '.part')
    partial.write_bytes(contents)
    partial.replace(path)


def download(row):
    filename = row['filename']
    assert row['repository_path'] == f'AudioWAV/{filename}' and Path(filename).name == filename
    rel = row['repository_path']
    pointer_path = DATA / (filename + '.lfs')
    existing_pointer = pointer_path.is_file()
    pointer = (pointer_path.read_bytes() if existing_pointer else
               fetch(f'https://raw.githubusercontent.com/{REPO}/{REVISION}/{rel}'))
    if hashlib.sha1(f'blob {len(pointer)}\0'.encode() + pointer).hexdigest() != row['git_blob_sha']:
        raise ValueError(f'LFS pointer hash mismatch: {filename}')
    if not existing_pointer:
        atomic_write(pointer_path, pointer)
    entries = dict(line.split(' ', 1) for line in pointer.decode().splitlines())
    expected_size = int(entries['size'])
    expected_hash = entries['oid'].removeprefix('sha256:')
    target = DATA / filename
    cached = target.is_file()
    contents = (target.read_bytes() if cached else
                fetch(f'https://media.githubusercontent.com/media/{REPO}/{REVISION}/{rel}'))
    if len(contents) != expected_size or sha(contents) != expected_hash:
        raise ValueError(f'WAV hash or size mismatch: {filename}')
    with wave.open(io.BytesIO(contents), 'rb') as reader:
        assert (reader.getframerate(), reader.getnchannels(), reader.getsampwidth(), reader.getcomptype()) == (16000, 1, 2, 'NONE')
        nframes = reader.getnframes()
        assert len(reader.readframes(nframes)) == nframes * 2
    if not cached:
        atomic_write(target, contents)
    return {'clip_id': row['clip_id'], 'file': filename, 'bytes': expected_size, 'sha256': expected_hash,
            'samples': nframes}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / 'outputs/lesson06/manifest.jsonl'
    split = json.loads((manifest.parent / 'speaker_split.json').read_text(encoding='utf-8'))
    rows = [row for row in map(json.loads, manifest.read_text(encoding='utf-8').splitlines())
            if row['split'] == 'test' and row['eligible_by_metadata']]
    expected = set(split['groups']['test'])
    assert len(rows) == 1142 == len({row['filename'] for row in rows})
    assert {row['speaker_id'] for row in rows} == expected and len(expected) == 14
    assert not expected & set(split['groups']['train'] + split['groups']['validation'])
    lock = OUT / 'input_lock.json'
    locked = {'protocol_sha256': sha(PROTOCOL.read_bytes()), 'manifest_sha256': sha(manifest.read_bytes()),
              'source_revision': REVISION, 'clip_ids': [row['clip_id'] for row in rows],
              'test_speakers': sorted(expected)}
    encoded = json.dumps(locked, indent=2).encode()
    if lock.exists():
        assert lock.read_bytes() == encoded, 'The holdout selection or protocol has changed'
    else:
        atomic_write(lock, encoded)

    verified, errors = [], []
    with ThreadPoolExecutor(max_workers=10) as pool:
        jobs = {pool.submit(download, row): row['clip_id'] for row in rows}
        for job in as_completed(jobs):
            try:
                verified.append(job.result())
            except Exception as exc:
                errors.append({'clip_id': jobs[job], 'error': f'{type(exc).__name__}: {str(exc)[:220]}'})
                if getattr(getattr(exc, 'response', None), 'status_code', None) in (403, 429):
                    for pending in jobs:
                        pending.cancel()
                    break
            n = len(verified) + len(errors)
            if n % 50 == 0 or n == len(rows):
                print(f'Verified {len(verified)} of {len(rows)} WAVs. Errors: {len(errors)}.', flush=True)
    audit = {'lock_sha256': sha(lock.read_bytes()), 'files': sorted(verified, key=lambda x: x['clip_id']),
             'errors': errors, 'total_bytes': sum(v['bytes'] for v in verified)}
    atomic_write(OUT / 'download_audit.json', json.dumps(audit, indent=2).encode())
    if errors or len(verified) != len(rows):
        raise RuntimeError(f'Incomplete holdout audio: {len(verified)}/{len(rows)}. First errors: {errors[:3]}')


if __name__ == '__main__':
    main()
