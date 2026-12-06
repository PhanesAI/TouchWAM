"""Lossless episode shards for the HandsOn RGB preprocessing path."""

import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


def frame_cache_identity(manifest_sha256, split, height, width, cameras, episode_count, *, image_resize_mode="stretch"):
    if image_resize_mode not in ("stretch", "letterbox"):
        raise ValueError(f"Unknown image resize mode: {image_resize_mode}")
    return {
        "format": "handson-rgb-letterbox-episode-zip-v1" if image_resize_mode == "letterbox" else "handson-rgb-episode-zip-v1",
        "manifest_sha256": manifest_sha256,
        "split": split,
        "height": height,
        "width": width,
        "cameras": list(cameras),
        "episode_count": episode_count,
    }


def episode_shard(root, episode_index):
    return Path(root) / f"{int(episode_index):06d}.zip"


class HandsOnFrameCache:
    def __init__(self, root, expected):
        self.root = Path(root).resolve(strict=True)
        metadata = json.loads((self.root / "CACHE_COMPLETE.json").read_text())
        if metadata["identity"] != expected:
            raise ValueError(f"HandsOn frame cache identity mismatch: {self.root}")
        self.size = expected["width"], expected["height"]

    def read(self, episode_index, frame_indices):
        with ZipFile(episode_shard(self.root, episode_index)) as shard:
            return [Image.frombytes("RGB", self.size, shard.read(str(i))) for i in frame_indices]
