import argparse
import base64
import hashlib
import json
import shutil
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path

from cloudproof.paths import data_dir

BUCKET = "sen1floods11"
ATTEMPTS = 8
WORKERS = 4
HAND_LABELLED = "v1.1/data/flood_events/HandLabeled"
PREFIXES = (
    f"{HAND_LABELLED}/S1Hand/",
    f"{HAND_LABELLED}/S2Hand/",
    f"{HAND_LABELLED}/LabelHand/",
    "v1.1/splits/flood_handlabeled/",
)


@dataclass(frozen=True)
class RemoteFile:
    name: str
    size: int
    md5: str


def list_files(prefix: str) -> Iterator[RemoteFile]:
    token = ""
    while True:
        query = urllib.parse.urlencode(
            {
                "prefix": prefix,
                "maxResults": 1000,
                "pageToken": token,
                "fields": "nextPageToken,items(name,size,md5Hash)",
            }
        )
        url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?{query}"
        with urllib.request.urlopen(url, timeout=60) as response:
            page = json.load(response)
        for item in page.get("items", []):
            if not item["name"].endswith("/"):
                yield RemoteFile(item["name"], int(item["size"]), item["md5Hash"])
        token = page.get("nextPageToken", "")
        if not token:
            return


def md5_of(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").digest()
    return base64.b64encode(digest).decode()


def is_complete(path: Path, remote: RemoteFile) -> bool:
    return path.is_file() and path.stat().st_size == remote.size and md5_of(path) == remote.md5


def fetch(remote: RemoteFile, root: Path) -> bool:
    target = root / remote.name
    if is_complete(target, remote):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    url = f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(remote.name)}"
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    if not is_complete(partial, remote):
        partial.unlink()
        raise OSError(f"Checksum mismatch: {remote.name}")
    partial.replace(target)
    return True


def fetch_with_retry(remote: RemoteFile, root: Path) -> bool:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return fetch(remote, root)
        except (OSError, HTTPException):
            if attempt == ATTEMPTS:
                raise
            time.sleep(min(2**attempt, 60))


def main() -> None:
    parser = argparse.ArgumentParser(description="Size or download the hand-labelled Sen1Floods11 files.")
    parser.add_argument("--download", action="store_true", help="download the files; without this, only print sizes")
    parser.add_argument("--dir", type=Path, default=data_dir(), help="where to store the data")
    args = parser.parse_args()

    files = []
    for prefix in PREFIXES:
        group = list(list_files(prefix))
        if not group:
            raise SystemExit(f"No files found under {prefix}")
        size = sum(file.size for file in group)
        print(f"{prefix.rstrip('/').rsplit('/', 1)[-1]:<20}{len(group):>6} files {size:>15,} bytes")
        files.extend(group)
    total = sum(file.size for file in files)
    print(f"{'Total':<20}{len(files):>6} files {total:>15,} bytes ({total / 1e9:.2f} GB)")

    if not args.download:
        return
    with ThreadPoolExecutor(WORKERS) as pool:
        for index, _ in enumerate(pool.map(lambda file: fetch_with_retry(file, args.dir), files), 1):
            print(f"\r{index}/{len(files)}", end="", flush=True)
    print(f"\nSaved to {args.dir}")


if __name__ == "__main__":
    main()
