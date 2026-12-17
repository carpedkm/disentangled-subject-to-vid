"""Exercise the real chunked zstd + tar layout without downloading the dataset."""

import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import zstandard

from scripts.prepare_data import destination, download, prepare


def archive(members):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        for name, content in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))
    return zstandard.ZstdCompressor().compress(stream.getvalue())


def item(name, body):
    return {"path": name, "size": len(body), "sha256": hashlib.sha256(body).hexdigest()}


class PrepareTest(unittest.TestCase):
    def test_join_filter_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            groups = {}

            def source(name, files):
                folder = root / ".s2v-downloads" / name
                groups[name] = {"repo": "demo/" + name, "revision": "test", "files": []}
                for filename, body in files.items():
                    (folder / filename).parent.mkdir(parents=True, exist_ok=True)
                    (folder / filename).write_bytes(body)
                    groups[name]["files"].append(item(filename, body))

            source(
                "captions",
                {
                    "omini.jsonl": b'{"id":"7","description_0":"left","description_1":"right"}\n{"id":"8","description_0":"left","description_1":"right"}\n',
                    "pexels.jsonl": b'{"id":"pexels/videos-popular/21","filename":"pexels/videos-popular/21.mp4","text":"sunset"}\n',
                },
            )
            for side in ("left", "right"):
                prefix = f"{side}_images_1280/{side}_images_1280/{side}_"
                members = {prefix + "7.png": side.encode()}
                if side == "left":
                    members[prefix + "8.png"] = b"unmatched"
                body = archive(members)
                source(side, {"chunks/part_aa": body[:19], "chunks/part_ab": body[19:]})
            source(
                "videos",
                {"videos.tar.zst": archive({"pexels4000vid/pexels/videos-popular/21.mp4": b"movie"})},
            )
            manifest.write_text(json.dumps(groups))
            with patch(
                "scripts.prepare_data.requests.get", side_effect=AssertionError("unexpected download")
            ):
                prepare(root, manifest)
                prepare(root, manifest)
            self.assertEqual(set(json.loads((root / "pairs.json").read_text())), {"7"})
            self.assertEqual((root / "images/left_images_1280/left_7.png").read_bytes(), b"left")
            record = json.loads((root / "videos.json").read_text())["pexels/videos-popular/21"]
            self.assertEqual((root / "videos" / record["filename"]).read_bytes(), b"movie")

    def test_partial_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "video").mkdir()
            (root / "video/file.partial").write_bytes(b"abc")
            response = MagicMock(status_code=206)
            response.__enter__.return_value = response
            response.headers = {"Content-Range": "bytes 3-5/6"}
            response.iter_content.return_value = [b"def"]
            with patch("scripts.prepare_data.requests.get", return_value=response) as request:
                dest = download({"repo": "demo/video", "revision": "test"}, item("file", b"abcdef"), root)
                self.assertEqual(request.call_args.kwargs["headers"]["Range"], "bytes=3-5")
            self.assertEqual(dest.read_bytes(), b"abcdef")

    def test_no_external_paths(self):
        with self.assertRaises(ValueError):
            destination("../left_7.png", "left", Path("."))
