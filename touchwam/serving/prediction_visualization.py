"""Offline, timestamp-aligned review of regional TouchWAM predictions."""
from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from touchwam.serving.prediction_recording import SCHEMA, unpack_latents

BG = (15, 22, 34)
FG = (232, 239, 248)
MUTED = (161, 178, 198)


class CheckpointVideoDecoder:
    """Load only the checkpoint VAE; no DiT, text encoder or action model."""
    def __init__(self, checkpoint_dir, device="cuda:0"):
        import torch
        from omegaconf import OmegaConf
        from safetensors import safe_open
        from touchwam.third_party.wan.models.vae import WanVideoVAE38

        self.root = Path(checkpoint_dir)
        self.meta = json.loads((self.root / "benchmark_metadata.json").read_text())
        path = self.root / self.meta["checkpoint_filename"]
        if path.parent != self.root or path.stat().st_size != self.meta["checkpoint_bytes"]:
            raise ValueError("Checkpoint path or size differs from its export metadata")
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != self.meta["checkpoint_sha256"]:
            raise ValueError("Checkpoint SHA256 mismatch")
        cfg = OmegaConf.load(self.root / "config.yaml")
        specs = [s for s in cfg.model.video_backbone.components if s.attr == "vae"]
        if len(specs) != 1 or specs[0].model_class != "touchwam.third_party.wan.models.vae.WanVideoVAE38":
            raise ValueError("Offline decoder currently supports the native WanVideoVAE38 checkpoint only")
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        # Initialize without allocating random weights, then load only 196 VAE tensors.
        from accelerate import init_empty_weights
        with init_empty_weights(include_buffers=False):
            self.vae = WanVideoVAE38(**dict(specs[0].get("extra_kwargs") or {}))
        prefix = "video_backbone.vae."
        with safe_open(path, framework="pt", device="cpu") as saved:
            weights = {k[len(prefix):]: saved.get_tensor(k) for k in saved.keys() if k.startswith(prefix)}
        self.vae.load_state_dict(weights, strict=True, assign=True)
        del weights
        self.vae.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)

    def verify(self, metadata):
        if (metadata.get("checkpoint") or {}).get("sha256") != self.meta["checkpoint_sha256"]:
            raise ValueError("Saved predictions belong to a different checkpoint")

    def __call__(self, array, dtype):
        import torch
        from touchwam.third_party.wan.encode import latents_to_frames

        tensor = unpack_latents(array, dtype).to(device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            video = self.vae.decode(tensor, device=self.device, tiled=True)
        return [np.asarray(im, dtype=np.uint8) for im in latents_to_frames(video)]


def font(size):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def text(draw, xy, value, size=18, color=FG):
    draw.text(xy, str(value), font=font(size), fill=color)


def observation(handle, step):
    key = f"observations/{step:06d}"
    if key not in handle:
        return None
    group = handle[key]
    return dict(image=np.asarray(Image.open(io.BytesIO(group["image_jpeg"][...].tobytes())).convert("RGB")),
                maps=group["tactile_maps"][...], valid=group["tactile_valid"][...],
                ids=group["tactile_region_ids"][...])


def aligned_touch(actual, ids):
    if actual is None:
        return None, None
    lookup = {int(value): i for i, value in enumerate(actual["ids"])}
    maps = np.zeros((len(ids), 1, 32, 32), np.float32)
    valid = np.zeros(len(ids), bool)
    for i, value in enumerate(ids):
        source = lookup.get(int(value))
        if source is not None:
            maps[i] = actual["maps"][source]
            valid[i] = actual["valid"][source]
    return maps, valid


def heatmap(values):
    values = np.clip(values, 0, 1)
    dark, bright = np.array([25, 35, 58]), np.array([255, 192, 51])
    return Image.fromarray((dark + values[..., None] * (bright-dark)).astype(np.uint8))


def short_region(name):
    parts = name.split(".")
    side = "R " if parts[0] == "right" else "L "
    if parts[1] == "gripper":
        return side + "jaw " + parts[2].removeprefix("jaw_").upper()
    fingers = dict(thumb="Th", index="In", middle="Mi", ring="Ri", pinky="Li")
    return side + fingers.get(parts[1], parts[1][:2])


def finger_row(canvas, x, y, maps, valid, names):
    draw = ImageDraw.Draw(canvas)
    for i, name in enumerate(names):
        left = x + i * 67
        text(draw, (left, y), short_region(name), 13, MUTED)
        if maps is None or not valid[i]:
            draw.rectangle((left, y+25, left+59, y+84), fill=(62, 68, 78))
            text(draw, (left+8, y+44), "N/A", 14)
        else:
            canvas.paste(heatmap(maps[i, 0]).resize((60, 60), Image.Resampling.NEAREST), (left, y+25))


def paste_rgb(canvas, pixels, xy, size=(320, 384)):
    if pixels is None:
        text(ImageDraw.Draw(canvas), (xy[0], xy[1]+140), "Future observation unavailable", 16, MUTED)
    else:
        image = Image.fromarray(pixels)
        image.thumbnail(size)
        canvas.paste(image, xy)


def render_frame(meta, pred, video, current, actual_rgb, actual_touch, *, step, offset):
    """Use the recorded control clock and offsets; label held RGB timestamps."""
    fps = meta["control_fps"]
    offsets = pred["video_offsets"]
    vi = max(0, int(np.searchsorted(offsets, offset, side="right") - 1))
    voff = int(offsets[vi])
    ti = int(np.searchsorted(pred["future_tactile_offsets"], offset, side="right") - 1)
    ti = ti if ti >= 0 else None
    touch_time = pred["future_tactile_offsets"][ti]/fps if ti is not None else None
    canvas = Image.new("RGB", (1440, 760), BG)
    draw = ImageDraw.Draw(canvas)
    checkpoint = (meta.get("checkpoint") or {}).get("filename", "unknown checkpoint")
    text(draw, (24, 14), "TouchWAM | GENERATED FUTURE vs ACTUAL ROLLOUT", 25)
    text(draw, (24, 51), f"{meta['task']} | episode {meta['episode']} | replan step {step} (t={step/fps:.2f}s)", 17, MUTED)
    text(draw, (24, 81), checkpoint, 15, MUTED)
    text(draw, (24, 112), f"PREDICTED RGB +{voff/fps:.2f}s" if voff else "t=0 RECONSTRUCTION (not a forecast)", 18, (255, 198, 79))
    text(draw, (756, 112), f"ACTUAL RGB at +{voff/fps:.2f}s", 18, (83, 206, 194))
    paste_rgb(canvas, video[vi], (24, 147))
    paste_rgb(canvas, actual_rgb["image"] if actual_rgb else None, (756, 147))
    text(draw, (386, 151), "Observed at replan", 16, MUTED)
    paste_rgb(canvas, current["image"] if current else None, (386, 185), (200, 240))
    text(draw, (1115, 165), "Prediction horizons", 17, MUTED)
    rgb_rate = fps / np.median(np.diff(offsets))
    touch_offsets = pred['future_tactile_offsets']
    touch_rate = fps / np.median(np.diff(np.r_[0, touch_offsets]))
    text(draw, (1115, 199), f"RGB: {offsets[-1]/fps:.2f}s / {rgb_rate:g} Hz", 17)
    text(draw, (1115, 239), f"Touch: {touch_offsets[-1]/fps:.2f}s / {touch_rate:g} Hz", 17)
    text(draw, (1115, 295), f"Shown offset: +{offset/fps:.2f}s", 17)
    if offset != voff or (touch_time is not None and touch_time != offset/fps):
        text(draw, (1115, 329), "Signals held at labeled times", 14, MUTED)
    text(draw, (1115, 391), "Blue = 0   Yellow = 1", 16, MUTED)
    text(draw, (1115, 425), "Grey N/A = unavailable", 16, MUTED)
    pm = pred["future_tactile_maps"][ti] if ti is not None else None
    pv = pred["future_tactile_valid"][ti] if ti is not None else None
    am, av = aligned_touch(actual_touch, pred["tactile_region_ids"])
    names = pred["region_names"]
    touch_label = f"+{touch_time:.2f}s" if touch_time is not None else "N/A before first forecast"
    text(draw, (24, 553), f"Predicted tactile intensity {touch_label}", 18, (255, 198, 79))
    text(draw, (756, 553), f"Actual tactile intensity {touch_label}", 18, (83, 206, 194))
    finger_row(canvas, 24, 588, pm, pv, names)
    finger_row(canvas, 756, 588, am, av, names)
    text(draw, (24, 697), "Intensity is the model's simulated tactile signal, not force or contact probability. Fixed scale 0..1.", 16, MUTED)
    horizon = meta["inference_horizon"] / fps
    text(draw, (24, 726), f"Beyond +{horizon:.2f}s the actual rollout follows replanning; it is not a replay of the full predicted action chunk.", 15, MUTED)
    return canvas


def render_recording(path, decoder, *, max_chunks=0, output_dir=None):
    """Read sealed capture only; stream decode/encode one chunk at a time."""
    import imageio.v2 as imageio

    path = Path(path)
    out = Path(output_dir) if output_dir else path.parent / "visuals"
    out.mkdir(parents=True, exist_ok=True)
    final, partial = out / "forecast_review.mp4", out / "forecast_review.partial.mp4"
    started = time.perf_counter()
    chunks, frames = [], 0
    with h5py.File(path, "r") as handle:
        meta = json.loads(handle.attrs["metadata"])
        if meta.get("schema") != SCHEMA or not handle.attrs.get("sealed"):
            raise ValueError("Expected sealed regional prediction capture")
        decoder.verify(meta)
        keys = sorted(handle.get("predictions", {}))
        if max_chunks > 0 and len(keys) > max_chunks:
            keys = [keys[i] for i in np.linspace(0, len(keys)-1, max_chunks, dtype=int)]
        if not keys:
            raise ValueError("No predictions captured")
        stride = meta["observation_stride"]
        with imageio.get_writer(str(partial), fps=meta["control_fps"]/stride,
                                codec="libx264", pixelformat="yuv420p", macro_block_size=1,
                                ffmpeg_log_level="error", output_params=["-threads", "2", "-preset", "fast",
                                "-crf", "20", "-movflags", "+faststart"]) as writer:
            for key in keys:
                group = handle["predictions"][key]
                pred = {k: group[k][...] for k in group if k != "video_latents"}
                pred["region_names"] = json.loads(group.attrs["region_names"])
                if not 1 <= len(pred["region_names"]) <= 10:
                    raise ValueError("Visualization supports one to ten identified tactile regions")
                if len(pred["region_names"]) != pred["future_tactile_maps"].shape[1]:
                    raise ValueError("Tactile region names and predictions differ")
                video = decoder(group["video_latents"][...], group.attrs["latent_dtype"])
                if len(video) != len(pred["video_offsets"]):
                    raise ValueError("Decoded video length differs from captured offsets")
                step = int(key)
                current = observation(handle, step)
                chunks.append(dict(control_step=step, review_frame_start=frames))
                eligible_preview = pred["future_tactile_offsets"][
                    pred["future_tactile_offsets"] <= meta["inference_horizon"]]
                preview_offset = int(eligible_preview[-1]) if len(eligible_preview) else 0
                for offset in range(0, int(pred["video_offsets"][-1])+1, stride):
                    vi = max(0, int(np.searchsorted(pred["video_offsets"], offset, side="right")-1))
                    actual_rgb = observation(handle, step+int(pred["video_offsets"][vi]))
                    ti = int(np.searchsorted(pred["future_tactile_offsets"], offset, side="right")-1)
                    actual_touch = observation(handle, step+int(pred["future_tactile_offsets"][ti])) if ti >= 0 else None
                    canvas = render_frame(meta, pred, video, current, actual_rgb, actual_touch,
                                          step=step, offset=offset)
                    writer.append_data(np.asarray(canvas))
                    if len(chunks) == 1 and offset == preview_offset:
                        canvas.save(out / "preview.jpg", quality=92)
                    frames += 1
    partial.replace(final)
    report = dict(schema=SCHEMA, source=str(path.resolve()), checkpoint=meta["checkpoint"],
                  video=str(final), chunks=chunks, frames=frames, seconds=time.perf_counter()-started,
                  bytes=final.stat().st_size, sampling="all" if max_chunks == 0 else "evenly spaced",
                  note="Forecast-review timeline, not a real-time playback of the episode")
    (out / "index.json").write_text(json.dumps(report, indent=2)+"\n")
    return report
