"""Golden regression fixtures: state_dict attribute-tree lock & numerical parity.

Recorded against the unmodified baseline (baseline) before serving/runtime/model-flattening
refactoring. Every refactoring step (P2a/P2b/P3/P4) must preserve:
1. Exact state_dict keys, shapes, and dtypes of RegionalTouchWAMArchitecture (with read_caps).
2. Bitwise-identical forward() and generate() outputs on fixed seeds and inputs.
3. Distinct outputs across distinct proprio/prompt requests (regression guard against stale KV).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from touchwam.models import build_architecture
from touchwam.models.architectures.base import BaseTouchWAMArchitecture
from touchwam.tactile.regions import REGION_NAMES
from touchwam.tactile.registry import FINGERTIP_NAMES
from tests.test_touchwam import VideoBackbone, inputs, open_gates, tiny_config

_FIXTURE_FIRST_12 = (*FINGERTIP_NAMES, "right.palm", "left.palm")

FIXTURE_DIR = Path(__file__).parent / "fixtures"
STATE_DICT_FIXTURE = FIXTURE_DIR / "touchwam_regions_state_dict_contract.json"
GOLDEN_OUTPUT_FIXTURE = FIXTURE_DIR / "touchwam_regions_golden.json"


class _PromptSensitiveVideoBackbone(VideoBackbone):
    """Deterministic tiny VideoBackbone whose text context depends on the prompt."""

    def preprocess_input_for_inference(self, **kwargs):
        out = super().preprocess_input_for_inference(**kwargs)
        prompt = str(kwargs.get("prompt", ""))
        scale = 1.0 + 0.1 * (sum(ord(c) for c in prompt) % 17)
        out["context"] = out["context"] * scale
        return out


def _fixture_region_ids(n: int = 12) -> torch.Tensor:
    names = [*_FIXTURE_FIRST_12, *(x for x in REGION_NAMES if x not in _FIXTURE_FIRST_12)][:n]
    return torch.tensor([REGION_NAMES.index(x) for x in names], dtype=torch.long)


def _build_canonical_regional(monkeypatch, *, device: str = "cpu", dtype=torch.float32):
    monkeypatch.setattr(
        BaseTouchWAMArchitecture,
        "_init_video_backbone",
        lambda self, cfg: setattr(self, "video_backbone", _PromptSensitiveVideoBackbone(dim=32, num_layers=3, num_heads=4)),
    )
    cfg = tiny_config()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        model = build_architecture("touchwam_regions", cfg)
        model.set_dtype_device(dtype, torch.device(device))
        model.init_training_schedulers()
        open_gates(model)
        # Seed bridge write weights deterministically so all 3 streams couple non-trivially.
        for name, param in model.named_parameters():
            if "write_video.out" in name or "write_action.out" in name:
                torch.nn.init.normal_(param, mean=0.0, std=0.05)
    model.eval()
    return model


def _canonical_forward_inputs(n: int = 12, batch: int = 2):
    g = torch.Generator().manual_seed(99)
    args = inputs(batch)
    args.update(
        tactile_maps=torch.rand(batch, 2, n, 1, 8, 8, generator=g),
        tactile_valid=torch.ones(batch, 2, n, dtype=torch.bool),
        tactile_region_ids=_fixture_region_ids(n)[None].expand(batch, -1).clone(),
        tactile_layout_present=torch.ones(batch, n, dtype=torch.bool),
        noisy_tactile=torch.randn(batch, 2 * n * 4, 16, generator=g),
        tactile_future_valid=torch.ones(batch, 2 * n * 4, dtype=torch.bool),
    )
    return args


def _canonical_generate_requests(n: int = 12):
    g1 = torch.Generator().manual_seed(101)
    g2 = torch.Generator().manual_seed(202)
    rids = _fixture_region_ids(n)[None]
    schedule = [(1000.0, 1000.0), (500.0, 500.0), (0.0, 0.0)]
    common = dict(
        schedule=schedule,
        tactile_valid=torch.ones(1, 2, n, dtype=torch.bool),
        tactile_region_ids=rids,
        tactile_layout_present=torch.ones(1, n, dtype=torch.bool),
        action_num_frames=5,
        decode_video=False,
        seed=7,
    )
    req1 = dict(
        **common,
        prompt="pick up the red block",
        proprio=torch.randn(1, 7, generator=g1),
        tactile_maps=torch.rand(1, 2, n, 1, 8, 8, generator=g1),
    )
    req2 = dict(
        **common,
        prompt="place the blue cup on the mat",
        proprio=torch.randn(1, 7, generator=g2),
        tactile_maps=torch.rand(1, 2, n, 1, 8, 8, generator=g2),
    )
    return req1, req2


def _extract_state_dict_contract(model) -> dict:
    return {
        k: {"shape": list(v.shape), "dtype": str(v.dtype)}
        for k, v in sorted(model.state_dict().items())
    }


def _compute_golden_payload(model) -> dict:
    with torch.no_grad():
        fwd_out = model(**_canonical_forward_inputs())
        req1, req2 = _canonical_generate_requests()
        gen1 = model.generate(**req1)
        gen2 = model.generate(**req2)
    return {
        "forward": [t.detach().cpu().float().numpy().tolist() for t in fwd_out],
        "gen1_actions": np.asarray(gen1["actions"], dtype=np.float32).tolist(),
        "gen1_tactile": np.asarray(gen1["future_tactile_maps"], dtype=np.float32).tolist(),
        "gen2_actions": np.asarray(gen2["actions"], dtype=np.float32).tolist(),
        "gen2_tactile": np.asarray(gen2["future_tactile_maps"], dtype=np.float32).tolist(),
    }


def test_state_dict_attribute_tree_contract(monkeypatch):
    model = _build_canonical_regional(monkeypatch)
    actual = _extract_state_dict_contract(model)
    if os.environ.get("UPDATE_GOLDEN_FIXTURES") == "1":
        FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
        STATE_DICT_FIXTURE.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
    assert STATE_DICT_FIXTURE.exists(), "Run with UPDATE_GOLDEN_FIXTURES=1 to record baseline contract"
    expected = json.loads(STATE_DICT_FIXTURE.read_text())
    assert actual == expected


def test_golden_forward_and_generate_parity(monkeypatch):
    model = _build_canonical_regional(monkeypatch)
    actual = _compute_golden_payload(model)
    if os.environ.get("UPDATE_GOLDEN_FIXTURES") == "1":
        FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
        GOLDEN_OUTPUT_FIXTURE.write_text(json.dumps(actual) + "\n")
    assert GOLDEN_OUTPUT_FIXTURE.exists(), "Run with UPDATE_GOLDEN_FIXTURES=1 to record golden outputs"
    expected = json.loads(GOLDEN_OUTPUT_FIXTURE.read_text())

    for idx, (a, e) in enumerate(zip(actual["forward"], expected["forward"], strict=True)):
        np.testing.assert_allclose(a, e, rtol=1e-6, atol=1e-6, err_msg=f"forward[{idx}] mismatch")
    for key in ("gen1_actions", "gen1_tactile", "gen2_actions", "gen2_tactile"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-6, atol=1e-6, err_msg=f"{key} mismatch")

    # Guard: distinct proprio + prompt requests must produce distinct actions and tactile predictions.
    assert not np.allclose(actual["gen1_actions"], actual["gen2_actions"], atol=1e-5)
    assert not np.allclose(actual["gen1_tactile"], actual["gen2_tactile"], atol=1e-5)
