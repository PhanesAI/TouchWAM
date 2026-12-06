"""TouchWAM HTTP policy server for the official HandsOn evaluator (`handson-eval-v1`)."""

from __future__ import annotations

import argparse
import io
import json
import logging
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from touchwam.data.handson import CAMERAS, assemble_handson_layout, eef52_to_unified58
from touchwam.serving.engine import JointInferenceEngine
from touchwam.serving.handson_phase2 import absolute_eef52
from touchwam.serving.model_loader import load_from_checkpoint_dir
from touchwam.third_party.wan.models.dit import set_rope_impl


def composite(images: dict[str, np.ndarray], height: int, width: int, resize_mode: str) -> Image.Image:
    """Compose front + left/right wrist RGB arrays into the 3-view TouchWAM canvas."""
    views = {name: Image.fromarray(images[name]).convert("RGB") for name in CAMERAS}
    return assemble_handson_layout(views, height, width, resize_mode)


class HandsOnPolicy:
    """Loads a HandsOn fine-tuned TouchWAM checkpoint and outputs absolute EEF52 chunks."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        ckpt_name: str | None = None,
        device: str = "cuda:0",
        denoise_steps: int = 10,
        action_horizon: int = 16,
    ) -> None:
        cfg, architecture = load_from_checkpoint_dir(
            str(checkpoint_dir),
            device=device,
            ckpt_name=ckpt_name,
            text_encoder_device="cpu",
            offload_vae_decoder=True,
        )
        set_rope_impl(str(OmegaConf.select(cfg, "training.rope_impl", default="fp32")))
        dl = cfg.dataloader
        self.height, self.width = int(dl.height), int(dl.width)
        self.resize_mode = str(dl.image_resize_mode)
        self.horizon = int(dl.horizon)
        self.action_horizon = int(action_horizon)
        self.engine = JointInferenceEngine(
            OmegaConf.merge(
                cfg,
                {
                    "inference": {
                        "height": self.height,
                        "width": self.width,
                        "num_frames": self.horizon + 1,
                        "video_num_frames": self.horizon // int(dl.video_stride) + 1,
                        "denoise_steps": int(denoise_steps),
                        "denoise_mode": "sync",
                        "inference_horizon": self.action_horizon,
                    },
                    "optimization": {
                        "decode_video": False,
                        "prompt_embed_cache": {"enabled": True, "maxsize": 4},
                    },
                },
            ),
            architecture=architecture,
        )
        self.stats_sha256 = getattr(architecture.normalizer, "stats_sha256", None)
        if torch.cuda.is_available():
            print(json.dumps({"model_loaded_mib": round(torch.cuda.memory_allocated() / 2**20, 1)}), flush=True)

    def predict(
        self,
        state: np.ndarray,
        images: dict[str, np.ndarray],
        prompt: str,
        seed: int = 42,
    ) -> np.ndarray:
        started = time.monotonic()
        anchor = np.asarray(state, dtype=np.float32).reshape(1, 52)
        with torch.inference_mode():
            result = self.engine.generate(
                {
                    "first_frame_image": [composite(images, self.height, self.width, self.resize_mode)],
                    "proprio": eef52_to_unified58(anchor),
                    "prompt": prompt,
                    "seed": int(seed),
                }
            )
        commands = absolute_eef52(result["actions"], anchor)
        metrics = {
            "output_shape": list(commands.shape),
            "seconds": round(time.monotonic() - started, 3),
        }
        if torch.cuda.is_available():
            metrics["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        print(json.dumps(metrics), flush=True)
        return commands


def build_handler(
    policy: HandsOnPolicy,
    metadata: dict,
    *,
    seed: int = 42,
    action_horizon: int = 16,
):
    """Create the HTTP request handler compatible with `handson.evaluation.suite`."""
    try:
        from handson.interfaces import validate_actions
        from handson.policies.common import VIEWS, validate_observation
    except ImportError:
        VIEWS = CAMERAS

        def validate_observation(state, images, prompt, history_frames):
            del images, prompt, history_frames
            arr = np.asarray(state, dtype=np.float32)
            if arr.shape[-1] != 52 or not np.isfinite(arr).all():
                raise ValueError(f"Expected finite state ending in 52 dims, got {arr.shape}")
            return arr

        def validate_actions(actions, horizon):
            arr = np.asarray(actions, dtype=np.float32)
            if arr.shape != (horizon, 52) or not np.isfinite(arr).all():
                raise ValueError(f"Expected finite ({horizon}, 52) actions, got {arr.shape}")
            return arr

    expected_horizon = int(getattr(policy, "horizon", 32))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code: int, value: dict) -> None:
            payload = json.dumps(value, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self.reply(200, metadata)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 96 * 1024**2:
                    raise ValueError("Invalid observation packet size")
                with np.load(io.BytesIO(self.rfile.read(length)), allow_pickle=False) as data:
                    images = {key: data[key] for key in VIEWS}
                    prompt = str(data["prompt"].item())
                    state = validate_observation(data["state"], images, prompt, 1)
                actions = validate_actions(policy.predict(state, images, prompt, seed), expected_horizon)
                self.reply(200, {"actions": actions[:action_horizon].tolist()})
            except Exception as exc:
                traceback.print_exc()
                self.reply(500, {"error": str(exc)})

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="HandsOn fine-tuned checkpoint directory.")
    parser.add_argument("--ckpt-name", type=str, default=None, help="Optional safetensors filename inside --ckpt-dir.")
    parser.add_argument("--metadata", type=Path, default=None, help="Optional policy metadata JSON returned on GET /.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--denoise-steps", type=int, default=10)
    parser.add_argument("--action-horizon", type=int, default=16)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    policy = HandsOnPolicy(
        args.ckpt_dir,
        ckpt_name=args.ckpt_name,
        device=args.device,
        denoise_steps=args.denoise_steps,
        action_horizon=args.action_horizon,
    )
    if args.metadata is not None:
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
        if metadata.get("normalization_sha256") and policy.stats_sha256 != metadata["normalization_sha256"]:
            raise ValueError("Normalization digest does not match --metadata")
    else:
        metadata = {
            "name": "TouchWAM HandsOn",
            "model": "touchwam_handson_phase2",
            "normalization_sha256": policy.stats_sha256,
            "uses_task_identifier": False,
            "uses_evaluator_seed": False,
            "diffusion_seed": args.seed,
            "denoise_steps": args.denoise_steps,
            "denoise_mode": "sync",
            "action_horizon": args.action_horizon,
            "history_frames": 1,
        }

    handler = build_handler(policy, metadata, seed=args.seed, action_horizon=args.action_horizon)
    with HTTPServer((args.host, args.port), handler) as server:
        logging.info("Serving TouchWAM HandsOn policy on http://%s:%d", args.host, args.port)
        server.serve_forever()


if __name__ == "__main__":
    main()
