"""Parallel ranged downloader (stdlib only) for a HF/ModelScope repo snapshot.

Usage:
  python parallel_download.py --base https://modelscope.cn/models/k2-fsa/OmniVoice/resolve/master \
      --out D:/project/songvoice/model/OmniVoice \
      --files config.json tokenizer.json model.safetensors ...

Each file is split into CHUNK-byte ranges fetched concurrently. Each finished range is
saved as a part file under `<out_path>.parts/` so an interrupted run can resume. Once
all parts exist they are concatenated into the final file and the parts are removed.
A file whose size already matches is skipped.
"""
import argparse
import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = {"User-Agent": "Mozilla/5.0"}
TIMEOUT = 45


def resolve_size(url):
    """Resolve redirects with a 1-byte ranged GET and read the total size.

    ModelScope's resolve URL 302-redirects to a signed CDN URL; a plain HEAD on the
    resolve URL returns 200 with no Content-Length, so use GET + Range instead.
    """
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                cr = r.headers.get("Content-Range", "")
                if "/" in cr:
                    return int(cr.rsplit("/", 1)[1])
                return int(r.headers.get("Content-Length", 0))
        except Exception as e:  # noqa: BLE001
            print(f"  [warn] resolve {url}: {e}", flush=True)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"cannot resolve {url}")


def fetch_range(url, start, end, retries=6):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
            raise IOError(f"short read {len(data)} != {end - start + 1}")
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def download(url, out_path, chunk_mb=8, workers=8):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    size = resolve_size(url)
    if size == 0:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r, open(out_path, "wb") as f:
            f.write(r.read())
        print(f"[ok] {out_path} (small)", flush=True)
        return
    if os.path.exists(out_path) and os.path.getsize(out_path) == size:
        print(f"[skip] {os.path.basename(out_path)} {size / 1e6:.1f} MB already complete", flush=True)
        return
    chunk = chunk_mb * 1024 * 1024
    ranges = [(s, min(s + chunk - 1, size - 1)) for s in range(0, size, chunk)]
    parts_dir = out_path + ".parts"
    os.makedirs(parts_dir, exist_ok=True)

    todo = []
    for i, (s, e) in enumerate(ranges):
        part = os.path.join(parts_dir, f"{i:04d}.part")
        if os.path.exists(part) and os.path.getsize(part) == e - s + 1:
            continue
        todo.append((i, s, e, part))

    done_bytes = size - sum(e - s + 1 for _, s, e, _ in todo)
    print(f"[start] {os.path.basename(out_path)} {size / 1e6:.1f} MB, {len(todo)}/{len(ranges)} chunks to fetch", flush=True)
    t0 = time.time()
    last_mark = done_bytes // (64 * 1024 * 1024)

    def work(item):
        i, s, e, part = item
        data = fetch_range(url, s, e)
        with open(part + ".tmp", "wb") as f:
            f.write(data)
        os.replace(part + ".tmp", part)
        return e - s + 1

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(work, it) for it in todo]
            for fut in as_completed(futs):
                done_bytes += fut.result()
                mark = done_bytes // (64 * 1024 * 1024)
                if mark != last_mark or done_bytes == size:
                    el = time.time() - t0
                    print(f"  {os.path.basename(out_path)}: {done_bytes / 1e6:.0f}/{size / 1e6:.0f} MB "
                          f"({done_bytes / 1e6 / max(el, 1e-6):.1f} MB/s avg)", flush=True)
                    last_mark = mark

    tmp_out = out_path + ".assembling"
    with open(tmp_out, "wb") as out_f:
        for i, (s, e) in enumerate(ranges):
            with open(os.path.join(parts_dir, f"{i:04d}.part"), "rb") as pf:
                shutil.copyfileobj(pf, out_f, length=8 * 1024 * 1024)
    os.replace(tmp_out, out_path)
    shutil.rmtree(parts_dir, ignore_errors=True)
    assert os.path.getsize(out_path) == size
    print(f"[done] {out_path} {size / 1e6:.1f} MB in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk_mb", type=int, default=8)
    a = ap.parse_args()
    for rel in a.files:
        download(a.base.rstrip("/") + "/" + rel, os.path.join(a.out, rel),
                 chunk_mb=a.chunk_mb, workers=a.workers)


if __name__ == "__main__":
    main()