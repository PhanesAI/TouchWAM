"""Unit tests for HandsOn Phase-2 serving geometry, normalizer dispatch, and HTTP server."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from benchmarks.handson.serve import build_handler, composite
from touchwam.data.eef_base_delta import relative
from touchwam.data.handson import CAMERAS, DST, UNIFY_MAP, eef52_to_unified58
from touchwam.data.handson_phase2 import slots
from touchwam.data.utils.normalization_package import SCHEMA_VERSION
from touchwam.serving.handson_phase2 import HandsOnPhase2Normalizer, absolute_eef52
from touchwam.serving.model_loader import _build_normalizer, resolve_action_contract


def _sample_eef52(rng: np.random.Generator, n: int) -> np.ndarray:
    out = np.zeros((n, 52), dtype=np.float32)
    for base in (0, 26):
        out[:, base : base + 3] = rng.uniform(-0.5, 0.5, size=(n, 3))
        out[:, base + 3 : base + 6] = rng.uniform(-0.4, 0.4, size=(n, 3))
        out[:, base + 6 : base + 26] = rng.uniform(-1.0, 1.0, size=(n, 20))
    return out


def test_absolute_eef52_inverts_handson_phase2_relative():
    rng = np.random.default_rng(7)
    anchor52 = _sample_eef52(rng, 1)
    future52 = _sample_eef52(rng, 32)
    anchor_slots = slots(eef52_to_unified58(anchor52))[0]
    rel58 = relative(slots(eef52_to_unified58(future52)), anchor_slots)[:, DST]

    recovered = absolute_eef52(rel58, anchor52[0])
    assert recovered.shape == (32, 52)
    np.testing.assert_allclose(recovered, future52, atol=1e-5, rtol=1e-5)


def test_handson_normalizer_and_model_loader_dispatch(tmp_path: Path):
    stats = {
        "eef": {
            "q01": np.full((32, 58), -1.0, dtype=np.float64),
            "q99": np.full((32, 58), 1.0, dtype=np.float64),
            "clip": np.full((58,), 2.0, dtype=np.float64),
        },
        "eef_state": {
            "q01": np.full((58,), -1.0, dtype=np.float64),
            "q99": np.full((58,), 1.0, dtype=np.float64),
            "clip": np.full((58,), 2.0, dtype=np.float64),
        },
    }
    from touchwam.data.utils.stats_io import save_stats_dict

    stats_path = tmp_path / "normalization_stats.json"
    save_stats_dict(stats_path, stats)
    stats_sha = hashlib.sha256(stats_path.read_bytes()).hexdigest()

    pkg = {
        "schema_version": SCHEMA_VERSION,
        "sources": {
            "handson": {
                "training_modality": "video_action",
                "stats_file": "normalization_stats.json",
                "stats_sha256": stats_sha,
                "config": {
                    "normalization_layout": "raw_58_stepwise",
                    "unify_action_map": list(UNIFY_MAP),
                    "unify_state_map": list(UNIFY_MAP),
                },
            }
        },
    }
    (tmp_path / "normalization_sources.json").write_text(json.dumps(pkg), encoding="utf-8")

    cfg = OmegaConf.create(
        {
            "dataloader": {
                "type": "handson_phase2",
                "action_mode": "eef_base_delta",
                "normalize_mode": "quantile",
                "unify_action": True,
                "unify_action_map": list(UNIFY_MAP),
                "unify_state_map": list(UNIFY_MAP),
                "horizon": 32,
                "video_stride": 4,
                "image_resize_mode": "letterbox",
            }
        }
    )

    assert resolve_action_contract(cfg, str(tmp_path), str(tmp_path), model_dim=80) is None
    norm = _build_normalizer(cfg, str(tmp_path))
    assert isinstance(norm, HandsOnPhase2Normalizer)
    # Generation pins the 22 unsupervised slots of the 80-D head on the noise path (training masks them out).
    import torch
    from types import SimpleNamespace
    from touchwam.models.architectures.base import BaseTouchWAMArchitecture

    inactive = BaseTouchWAMArchitecture._resolve_inactive_action_dims(
        SimpleNamespace(normalizer=norm, action_dim=80), None, torch.device("cpu"))
    assert inactive is not None and int(inactive.sum()) == 80 - len(DST) == 22
    assert not inactive[torch.as_tensor(DST)].any()
    assert norm.stats_sha256 == stats_sha

    raw_state = np.linspace(-0.5, 0.5, 58, dtype=np.float32)
    unified = norm.normalize(raw_state)
    assert unified.shape == (80,)
    np.testing.assert_allclose(unified[DST], raw_state, atol=1e-5)

    model_chunk = np.zeros((32, 80), dtype=np.float32)
    model_chunk[:, DST] = raw_state[None, :]
    raw_chunk = norm.unnormalize(model_chunk)
    assert raw_chunk.shape == (32, 58)
    np.testing.assert_allclose(raw_chunk[0], raw_state, atol=1e-5)


def test_composite_and_http_handler_roundtrip():
    images = {name: np.full((64, 64, 3), i * 50, dtype=np.uint8) for i, name in enumerate(CAMERAS)}
    canvas = composite(images, 384, 320, "letterbox")
    assert canvas.size == (320, 384)

    class _StubPolicy:
        horizon = 32

        def predict(self, state, imgs, prompt, seed):
            assert prompt == "rotate the spheres"
            assert seed == 42
            assert set(imgs) >= set(CAMERAS)
            return np.broadcast_to(np.asarray(state, dtype=np.float32).reshape(1, 52), (32, 52)).copy()

    metadata = {"name": "TouchWAM HandsOn", "action_horizon": 16}
    handler = build_handler(_StubPolicy(), metadata, seed=42, action_horizon=16)
    server = HTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            assert json.loads(resp.read()) == metadata

        buf = io.BytesIO()
        state = np.arange(52, dtype=np.float32) * 0.01
        np.savez(buf, state=state, prompt=np.array("rotate the spheres"), **images)
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/",
            data=buf.getvalue(),
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            body = json.loads(resp.read())
        actions = np.asarray(body["actions"], dtype=np.float32)
        assert actions.shape == (16, 52)
        np.testing.assert_allclose(actions[0], state, atol=1e-6)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_handson_policy_defaults_rope_impl_when_absent_from_config(monkeypatch, tmp_path):
    from benchmarks.handson import serve as handson_serve

    rope_calls: list[str] = []
    cfg = OmegaConf.create(
        {
            "dataloader": {
                "type": "handson_phase2",
                "height": 384,
                "width": 320,
                "image_resize_mode": "letterbox",
                "horizon": 32,
                "video_stride": 4,
            },
            "training": {"mixed_precision": "bf16"},
        }
    )

    class _FakeEngine:
        def __init__(self, merged_cfg, *, architecture=None):
            self.cfg = merged_cfg
            self.architecture = architecture

    fake_arch = type("Arch", (), {"normalizer": type("Norm", (), {"stats_sha256": "abc"})()})()
    monkeypatch.setattr(handson_serve, "load_from_checkpoint_dir", lambda *a, **kw: (cfg, fake_arch))
    monkeypatch.setattr(handson_serve, "set_rope_impl", lambda impl: rope_calls.append(impl))
    monkeypatch.setattr(handson_serve, "JointInferenceEngine", _FakeEngine)

    policy = handson_serve.HandsOnPolicy(tmp_path, device="cpu")
    assert rope_calls == ["fp32"]
    assert policy.horizon == 32
    assert policy.stats_sha256 == "abc"
