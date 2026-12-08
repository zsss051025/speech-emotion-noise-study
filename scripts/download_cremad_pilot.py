"""Download a fixed speaker-disjoint CREMA-D pilot from its official pinned revision."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import threading
import time
import wave

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / 'lesson08'
DATA = ROOT / 'data' / 'cremad-pilot'
REVISION = '1658cd342dff90010aa843eaeebd53610a08b1dc'
REPO = 'CheyneyComputerScience/CREMA-D'
THREAD = threading.local()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (ROOT / 'outputs/lesson06/manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    grouped = defaultdict(list)
    for row in rows:
        if row['eligible_by_metadata'] and row['split'] in ('train', 'validation'):
            grouped[(row['split'], row['speaker_id'], row['label_id'])].append(row)
    chosen = []
    for key, candidates in sorted(grouped.items()):
        selected = sorted(candidates, key=lambda r: sha(('cremad-pilot-v1|2028|' + r['clip_id']).encode()))[:2]
        assert len(selected) == 2
        chosen.extend(selected)
    assert len(chosen) == 924
    assert not ({r['speaker_id'] for r in chosen if r['split'] == 'train'} &
                {r['speaker_id'] for r in chosen if r['split'] == 'validation'})
    protocol = {
        'protocol': 'cremad-pilot-v1', 'source_repo': REPO, 'source_revision': REVISION,
        'selection': '2 per speaker per filename-emotion, SHA256(cremad-pilot-v1|2028|clip_id) ascending',
        'split_source': 'outputs/lesson06/speaker_split.json; no final test data used',
        'label_source': 'filename intended emotion, NOT listener vote',
        'counts': dict(Counter(r['split'] for r in chosen)),
        'model': 'frozen original emotion2vec_base + temporal mean + train-only feature standardization + linear 6-class head',
        'training': {'seeds': [2028, 2029, 2030], 'optimizer': 'AdamW', 'lr': 0.01,
                     'weight_decay': 0.001, 'epochs': 200, 'batch': 'full batch',
                     'checkpoint_selection': 'fixed final epoch; no validation hyperparameter selection'},
        'evaluation': {'split': 'validation pilot; exploratory, not final test',
                       'noise': 'Gaussian noise, centered 0.5 s, 10ms ramp',
                       'local_snr_db': [10, 0], 'noise_seeds': [11, 22, 33],
                       'normalization': 'official per-waveform layer_norm for clean and noisy inputs',
                       'metrics': ['accuracy', 'UAR', 'macro_F1', 'paired_correct_to_wrong', 'paired_wrong_to_correct'],
                       'uncertainty': 'paired speaker-cluster bootstrap; seeds not independent speakers'},
        'pretraining_audit': {'source': 'https://aclanthology.org/2024.findings-acl.931.pdf',
                             'reported_emotion_corpora': ['IEMOCAP','MELD','MEAD','CMU-MOSEI','MSP-Podcast'],
                             'initialization': 'data2vec 2.0 pretrained on LibriSpeech 960h',
                             'conclusion': 'CREMA-D not listed; document-level audit only, no waveform deduplication'},
    }
    content = json.dumps(protocol, ensure_ascii=False, indent=2)
    protocol_path = OUT / 'protocol.json'
    if protocol_path.exists() and protocol_path.read_text(encoding='utf-8') != content:
        raise ValueError('Existing protocol differs: do not silently change a running pilot')
    protocol_path.write_text(content, encoding='utf-8')
    (OUT / 'selected_manifest.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in chosen), encoding='utf-8')

    def get(url, limit):
        if not hasattr(THREAD, 'session'):
            THREAD.session = requests.Session()
            THREAD.session.headers['User-Agent'] = 'speech-emotion-research-pilot/1.0'
        last = None
        for attempt in range(3):
            try:
                response = THREAD.session.get(url, timeout=(15, 45))
                response.raise_for_status()
                data = response.content
                if len(data) > limit:
                    raise ValueError('Response exceeds expected file size limit')
                return data
            except requests.RequestException as exc:
                last = exc
                if getattr(exc.response, 'status_code', None) in (403, 429):
                    raise
                if attempt < 2:
                    time.sleep(attempt + 1)
        raise last

    def download(row):
        filename = row['filename']
        pointer_file = DATA / (filename + '.lfs')
        if not pointer_file.exists():
            pointer = get(f'https://raw.githubusercontent.com/{REPO}/{REVISION}/{row["repository_path"]}', 2048)
            # The Git tree records the hash of the LFS pointer blob, not of the WAV.
            blob_hash = hashlib.sha1(f'blob {len(pointer)}\0'.encode() + pointer).hexdigest()
            if blob_hash != row['git_blob_sha']:
                raise ValueError(f'Pointer Git hash mismatch: {filename}')
            pointer_file.write_bytes(pointer)
        pointer = pointer_file.read_bytes()
        if hashlib.sha1(f'blob {len(pointer)}\0'.encode() + pointer).hexdigest() != row['git_blob_sha']:
            raise ValueError(f'Cached pointer changed: {filename}')
        entries = dict(line.split(' ', 1) for line in pointer.decode().splitlines())
        expected_hash = entries['oid'].split(':')[1]
        expected_size = int(entries['size'])
        target = DATA / filename
        cached = target.exists()
        data = target.read_bytes() if cached else get(
            f'https://media.githubusercontent.com/media/{REPO}/{REVISION}/{row["repository_path"]}', 2_000_000)
        if len(data) != expected_size or sha(data) != expected_hash:
            raise ValueError(f'WAV content verification failed: {filename}')
        with wave.open(io.BytesIO(data), 'rb') as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (16000, 1, 2, 'NONE'):
                raise ValueError(f'Unexpected WAV encoding: {filename}')
            duration = wav.getnframes() / 16000
            if not .6 <= duration <= 15:
                raise ValueError(f'Unexpected duration: {filename}: {duration}')
        if not cached:
            partial = target.with_suffix('.wav.part')
            partial.write_bytes(data)
            partial.replace(target)
        return {'clip_id': row['clip_id'], 'bytes': len(data), 'sha256': expected_hash,
                'duration_s': duration, 'cached': cached, 'local_path': str(target)}

    begin = time.perf_counter()
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(download, row): row for row in chosen}
        for future in as_completed(futures):
            row = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                errors.append({'clip_id': row['clip_id'], 'error': f'{type(exc).__name__}: {str(exc)[:180]}'})
            done = len(results) + len(errors)
            if done % 30 == 0 or done == len(chosen):
                print(json.dumps({'done': done, 'total': len(chosen), 'errors': len(errors),
                                  'verified_MB': round(sum(r['bytes'] for r in results)/1e6, 2),
                                  'seconds': round(time.perf_counter()-begin, 1)}), flush=True)
            if errors and any('429' in e['error'] or '403' in e['error'] for e in errors):
                for pending in futures:
                    pending.cancel()
                break
    audit = {'source_revision': REVISION, 'protocol_sha256': sha(protocol_path.read_bytes()),
             'success_count': len(results), 'errors': errors, 'total_bytes': sum(r['bytes'] for r in results),
             'files': sorted(results, key=lambda r: r['clip_id'])}
    (OUT / 'download_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    if errors or len(results) != len(chosen):
        raise RuntimeError(f'Incomplete pilot download: {len(results)}/{len(chosen)}; see download_audit.json')
    print('PILOT_DOWNLOAD_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
