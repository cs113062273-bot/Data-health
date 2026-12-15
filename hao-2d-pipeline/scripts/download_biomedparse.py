"""Download the public BiomedParse v1 checkpoint, pin its revision and verify SHA256."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import time
import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "models" / "biomedparse"
DEST.mkdir(parents=True, exist_ok=True)
REPO = "microsoft/BiomedParse"
NAME = "biomedparse_v1.pt"


def main():
    info = requests.get(f"https://huggingface.co/api/models/{REPO}?blobs=true", timeout=30)
    info.raise_for_status()
    info = info.json()
    revision = info["sha"]
    item = next(x for x in info["siblings"] if x["rfilename"] == NAME)
    size = item["size"]
    expected = item.get("lfs", {}).get("sha256")
    if not expected or len(expected) != 64 or not all(c in "0123456789abcdef" for c in expected):
        raise RuntimeError("Model host did not supply an unmasked SHA256")
    target = DEST / NAME
    if target.exists() and hashlib.file_digest(target.open("rb"), "sha256").hexdigest() == expected:
        print("Checkpoint already verified", flush=True)
        return
    url = f"https://huggingface.co/{REPO}/resolve/{revision}/{NAME}"
    # Independent byte ranges allow retries and resuming without loading GBs into RAM.
    chunk = 16 * 1024 * 1024
    parts = DEST / "download_parts"
    parts.mkdir(exist_ok=True)
    ranges = [(i, start, min(size-1, start+chunk-1)) for i,start in enumerate(range(0,size,chunk))]
    def fetch(job):
        i, start, end = job
        p = parts / f"{i:04d}.part"
        if p.exists() and p.stat().st_size == end-start+1:
            return p.stat().st_size
        for attempt in range(5):
            try:
                r = requests.get(url, headers={"Range":f"bytes={start}-{end}"}, stream=True, timeout=(30,90))
                r.raise_for_status()
                if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                    raise RuntimeError("Server did not honor requested byte range")
                with p.open("wb") as stream:
                    for block in r.iter_content(1024*1024):
                        stream.write(block)
                if p.stat().st_size != end-start+1:
                    raise RuntimeError("Incomplete range")
                return p.stat().st_size
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1+attempt)
    total, started = 0, time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for job in as_completed([pool.submit(fetch,r) for r in ranges]):
            total += job.result()
            print(f"Checkpoint {total/size:.1%} ({total/1e6:.0f}/{size/1e6:.0f} MB), {total/1e6/max(1,time.monotonic()-started):.1f} MB/s", flush=True)
    partial = target.with_suffix(".part")
    with partial.open("wb") as output:
        for i, _, _ in ranges:
            with (parts/f"{i:04d}.part").open("rb") as source:
                while data := source.read(1024*1024):
                    output.write(data)
    with partial.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch: {actual} != {expected}")
    partial.replace(target)
    for i, _, _ in ranges:
        (parts/f"{i:04d}.part").unlink()
    parts.rmdir()
    for name in ["config.yaml", "target_dist.json"]:
        r = requests.get(f"https://huggingface.co/{REPO}/resolve/{revision}/{name}", timeout=30)
        r.raise_for_status()
        (DEST/name).write_bytes(r.content)
    (DEST/"provenance.json").write_text(json.dumps(dict(repo=REPO, revision=revision,
        file=NAME, size=size, sha256=actual, license="cc-by-nc-sa-4.0", url=url), indent=2), encoding="utf-8")
    print("Checkpoint SHA256 verified", flush=True)


if __name__ == "__main__":
    main()
