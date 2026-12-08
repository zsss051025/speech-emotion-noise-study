"""Download a pinned public original emotion2vec checkpoint into this workspace."""

import hashlib
import json
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPO = "emotion2vec/emotion2vec_base"
REVISION = "0c9a3152734f9d7a7a05b4ee6bfb3c109d288664"
FILES = {
    "README.md": (4011, None),
    "config.yaml": (3028, "844e4728d4ca9ab355a2f77b905c7a2e74fe21ed3294444e88d1e52fd874f4ef"),
    "configuration.json": (302, "bf0717f50c1e4a016902f7a24b68f3023a1fc0fb539658a6072d61d6681fc57f"),
    "emotion2vec_base.pt": (1125606009, "4f14ddf7ba394bcafdd4bff6ae0f24ab2e4134260d4dd42c58ea791a201b02dd"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    destination = ROOT / "models" / "emotion2vec_base" / REVISION
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for name, (expected_size, expected_hash) in FILES.items():
        target = destination / name
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        if name == "emotion2vec_base.pt":
            # Both official hubs advertise the identical file size and SHA-256.
            # The hash pins the content even though this mirror URL uses master.
            url = ("https://modelscope.cn/api/v1/models/iic/emotion2vec_base/repo"
                   "?Revision=master&FilePath=emotion2vec_base.pt")
        valid = (target.is_file() and target.stat().st_size == expected_size
                 and (expected_hash is None or sha256(target) == expected_hash))
        if not valid:
            partial = target.with_name(target.name + ".part")
            received = 0
            start = last_log = time.monotonic()
            request = urllib.request.Request(url, headers={"User-Agent": "speech-emotion-learning/1.0"})
            with urllib.request.urlopen(request, timeout=45) as response, partial.open("wb") as stream:
                while block := response.read(1024 * 1024):
                    received += len(block)
                    if received > expected_size:
                        raise ValueError(f"{name}: larger than the verified file size")
                    stream.write(block)
                    now = time.monotonic()
                    if now - last_log >= 10:
                        print(f"{name}: {received / 1e6:.1f}/{expected_size / 1e6:.1f} MB, "
                              f"average {received / (now - start) / 1e6:.2f} MB/s", flush=True)
                        last_log = now
            if received != expected_size:
                raise ValueError(f"{name}: incomplete download ({received}/{expected_size})")
            actual_hash = sha256(partial)
            if expected_hash and actual_hash != expected_hash:
                raise ValueError(f"{name}: SHA-256 does not match the official repository")
            partial.replace(target)
        actual_hash = sha256(target)
        records.append({"file": name, "bytes": target.stat().st_size,
                        "sha256": actual_hash, "url": url})
        print(f"Verified: {name} ({target.stat().st_size / 1e6:.2f} MB)", flush=True)
    (destination / "download_manifest.json").write_text(
        json.dumps({"repo": REPO, "revision": REVISION, "files": records}, indent=2),
        encoding="utf-8",
    )
    print(f"Model directory: {destination}", flush=True)


if __name__ == "__main__":
    main()
