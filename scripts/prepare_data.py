"""Download and verify the public Omini / Pexels training split for both backbones."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import shutil
import tarfile
import time
from pathlib import Path, PurePosixPath

import requests
import zstandard
from tqdm import tqdm

MANIFEST = Path(__file__).with_name("training_data.json")
BLOCK = 4 * 1024 * 1024


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(group, item, cache):
    dest = cache / group["repo"].split("/")[-1] / item["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")
    size = item["size"]
    if dest.is_file() and dest.stat().st_size == size and sha256(dest) == item["sha256"]:
        return dest
    url = f"https://huggingface.co/datasets/{group['repo']}/resolve/{group['revision']}/{item['path']}"
    for attempt in range(8):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > size:
            raise ValueError(f"Unexpected file size. Check {partial}")
        try:
            if offset < size:
                # Use the actual payload length. The Hub pointer for left part_bg reports a smaller size.
                headers = {"Range": f"bytes={offset}-{size - 1}", "Accept-Encoding": "identity"}
                with requests.get(url, headers=headers, stream=True, timeout=(30, 180)) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        expected = f"bytes {offset}-{size - 1}/{size}"
                        if response.headers.get("Content-Range") != expected:
                            raise OSError(f"Unexpected response range for {dest}")
                    elif response.status_code == 200:
                        offset = 0
                    else:
                        raise OSError(f"Unexpected download status {response.status_code}")
                    with partial.open("ab" if offset else "wb") as out:
                        for chunk in response.iter_content(BLOCK):
                            out.write(chunk)
            if partial.stat().st_size != size:
                raise OSError(f"Incomplete file {partial}")
            if sha256(partial) != item["sha256"]:
                partial.unlink()
                raise OSError(f"Checksum mismatch for {dest}")
            partial.replace(dest)
            return dest
        except (requests.RequestException, OSError) as exc:
            if attempt == 7:
                raise RuntimeError(f"Cannot verify {dest}. Retry the same command to resume.") from exc
            time.sleep(min(90, 2 ** (attempt + 1)))
    raise RuntimeError("Download attempts exhausted")


class Parts:
    """Expose successive pieces of one compressed stream without a second archive copy."""

    def __init__(self, files):
        self.paths = iter(files)
        self.current = None

    def read(self, size):
        while True:
            if self.current is None:
                path = next(self.paths, None)
                if path is None:
                    return b""
                self.current = path.open("rb")
            chunk = self.current.read(size)
            if chunk:
                return chunk
            self.close()

    def close(self):
        if self.current is not None:
            self.current.close()
            self.current = None


def destination(name, group, out):
    # Map only the expected media names. Never extract arbitrary tar paths or links.
    member = PurePosixPath(name)
    if member.is_absolute() or ".." in member.parts:
        raise ValueError(f"Unexpected archive member {name}")
    if group == "videos":
        if re.fullmatch(r"[0-9]+\.mp4", member.name):
            return out / "videos" / "pexels" / "videos-popular" / member.name
    elif re.fullmatch(group + r"_[0-9]+\.png", member.name):
        return out / "images" / f"{group}_images_1280" / member.name
    return None


def extract(group, files, out):
    reader = Parts(files)
    seen = set()
    dctx = zstandard.ZstdDecompressor(max_window_size=2**30)
    with dctx.stream_reader(reader, read_across_frames=True) as stream:
        with tarfile.open(mode="r|", fileobj=stream, bufsize=1024 * 1024) as archive:
            for member in tqdm(archive, desc=f"Extract {group}", unit=" files"):
                if not member.isfile():
                    continue
                path = destination(member.name, group, out)
                if path is None:
                    continue
                if path.name in seen:
                    raise ValueError(f"Duplicate member {path.name}")
                seen.add(path.name)
                if path.is_file():
                    if path.stat().st_size != member.size:
                        raise ValueError(f"Existing file has wrong size: {path}")
                    continue
                path.parent.mkdir(exist_ok=True, parents=True)
                temp = path.with_suffix(path.suffix + ".partial")
                with archive.extractfile(member) as src, temp.open("wb") as target:
                    shutil.copyfileobj(src, target, length=BLOCK)
                if temp.stat().st_size != member.size:
                    raise OSError(f"Incomplete member {path}")
                temp.replace(path)
    if not seen:
        raise ValueError(f"No supported media in {group}")
    return len(seen)


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row.pop("id")
            yield key, row


def prepare(root, manifest, workers=4, keep=False):
    data = json.loads(manifest.read_text())
    cache = root / ".s2v-downloads"
    stamp = root / ".s2v-state"
    stamp.mkdir(parents=True, exist_ok=True)
    captions = data["captions"]
    indices = {item["path"]: download(captions, item, cache) for item in captions["files"]}
    for name in ("left", "right", "videos"):
        group = data[name]
        directory = (
            root / "videos" / "pexels" / "videos-popular"
            if name == "videos"
            else root / "images" / f"{name}_images_1280"
        )
        marker = stamp / (name + ".json")
        if marker.is_file() and directory.is_dir():
            state = json.loads(marker.read_text())
            if (
                state["revision"] == group["revision"]
                and len(list(directory.glob("*.mp4" if name == "videos" else "*.png"))) == state["count"]
            ):
                print(f"{name}: already extracted")
                continue
        print(f"Fetching {name} ({sum(i['size'] for i in group['files']) / 1e9:.1f} GB)", flush=True)
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            files = list(
                tqdm(
                    pool.map(lambda item: download(group, item, cache), group["files"]),
                    total=len(group["files"]),
                    desc=name,
                )
            )
        count = extract(name, files, root)
        save_json(marker, {"revision": group["revision"], "count": count})
        if not keep:
            for path in files:
                path.unlink()
    images = root / "images"
    left = {f.stem.removeprefix("left_") for f in (images / "left_images_1280").glob("left_*.png")}
    right = {f.stem.removeprefix("right_") for f in (images / "right_images_1280").glob("right_*.png")}
    pairs = {k: v for k, v in rows(indices["omini.jsonl"]) if k in left and k in right}
    if not pairs:
        raise ValueError("No image pairs with matching captions")
    videos = dict(rows(indices["pexels.jsonl"]))
    missing = [v["filename"] for v in videos.values() if not (root / "videos" / v["filename"]).is_file()]
    if not videos or missing:
        raise ValueError(f"Video coverage error. Missing {len(missing)} videos")
    save_json(root / "pairs.json", pairs)
    save_json(root / "videos.json", videos)
    print(f"Ready at {root}: {len(pairs):,} captioned pairs and {len(videos):,} captioned videos.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Show required downloads without writing data")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Set --workers to at least 1")
    if args.dry_run:
        for group in json.loads(MANIFEST.read_text()).values():
            print(
                group["repo"],
                len(group["files"]),
                "files",
                f"{sum(f['size'] for f in group['files']) / 1e9:.2f} GB",
            )
        return
    prepare(args.output.expanduser().resolve(), MANIFEST, args.workers, args.keep_archives)


if __name__ == "__main__":
    main()
