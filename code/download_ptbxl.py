"""Download PTB-XL records100 + metadata to data/ptbxl.

Uses HTTPS recursive download. Skips files that already exist (-c equivalent).
"""
import os
import re
import sys
import time
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urljoin

import urllib.request
import urllib.error


BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"
DEFAULT_DEST = "data/ptbxl"


def http_get(url, timeout=60, max_retries=3):
    last_err = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = e
            time.sleep(1 + attempt)
    raise last_err


def http_download(url, dest, timeout=120, max_retries=3):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return False
    last_err = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            tmp = dest + ".tmp"
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dest)
            return True
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            time.sleep(1 + attempt)
    raise last_err


def list_dir(url):
    """List files and directories in a PhysioNet listing page by parsing HTML."""
    html = http_get(url).decode("utf-8", "ignore")
    # PhysioNet listing has links like <a href="0/">0/</a> or <a href="00001_lr.dat">00001_lr.dat</a>
    matches = re.findall(r'<a href="([^"?][^"]*)">', html)
    files = []
    dirs = []
    for m in matches:
        if m.startswith("?") or m.startswith("#") or m == "../":
            continue
        if m.endswith("/"):
            dirs.append(m)
        else:
            files.append(m)
    return dirs, files


def walk_download(base_url, dest_root, max_workers=8, only_subdir=None, file_filter=None):
    """Recursively walk base_url and download all files into dest_root mirroring structure."""
    to_visit = [base_url if only_subdir is None else urljoin(base_url, only_subdir)]
    all_files = []
    while to_visit:
        url = to_visit.pop()
        try:
            dirs, files = list_dir(url)
        except Exception as e:
            print(f"  WARN: could not list {url}: {e}", flush=True)
            continue
        rel = url[len(base_url):]
        local_dir = os.path.join(dest_root, rel.replace("/", os.sep))
        os.makedirs(local_dir, exist_ok=True)
        for f in files:
            if file_filter is not None and not file_filter(f):
                continue
            all_files.append((urljoin(url, f), os.path.join(local_dir, f)))
        for d in dirs:
            to_visit.append(urljoin(url, d))
    print(f"  found {len(all_files)} files to consider under {only_subdir or '/'}", flush=True)
    downloaded = 0
    skipped = 0
    failures = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(http_download, u, p): (u, p) for u, p in all_files}
        done = 0
        for fut in as_completed(futures):
            u, p = futures[fut]
            done += 1
            try:
                did = fut.result()
                if did:
                    downloaded += 1
                else:
                    skipped += 1
            except Exception as e:
                failures += 1
                if failures <= 5:
                    print(f"  ERR {u}: {e}", flush=True)
            if done % 500 == 0 or done == len(all_files):
                print(f"  progress: {done}/{len(all_files)} downloaded={downloaded} skipped={skipped} failed={failures} elapsed={time.time()-t0:.1f}s", flush=True)
    return downloaded, skipped, failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=DEFAULT_DEST)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--metadata-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    print(f"Downloading PTB-XL metadata to {args.dest}", flush=True)

    # 1. Get top-level metadata files
    dirs, files = list_dir(BASE_URL)
    for f in files:
        url = urljoin(BASE_URL, f)
        dest = os.path.join(args.dest, f)
        try:
            did = http_download(url, dest)
            print(f"  {'DL' if did else 'SKIP'}  {f}", flush=True)
        except Exception as e:
            print(f"  ERR  {f}: {e}", flush=True)

    if args.metadata_only:
        return 0

    # 2. records100 only (100 Hz)
    print(f"\nDownloading records100/ ...", flush=True)
    dl, sk, fl = walk_download(BASE_URL, args.dest, max_workers=args.workers, only_subdir="records100/",
                               file_filter=lambda f: f.endswith(".hea") or f.endswith(".dat"))
    print(f"records100: downloaded={dl} skipped={sk} failed={fl}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
