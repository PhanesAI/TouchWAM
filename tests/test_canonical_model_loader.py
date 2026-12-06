"""Tests for canonical model.safetensors discovery and bundled tactile_encoder path resolution."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from touchwam.serving.model_loader import _find_latest_checkpoint
from touchwam.training.utils.checkpointing import find_latest_weights


def test_find_latest_checkpoint_supports_canonical_model_safetensors(tmp_path: Path):
    model_file = tmp_path / "model.safetensors"
    model_file.write_bytes(b"dummy")
    assert _find_latest_checkpoint(str(tmp_path)) == str(model_file)
    assert find_latest_weights(str(tmp_path)) == str(model_file)


def test_find_latest_checkpoint_prefers_numbered_step_over_canonical(tmp_path: Path):
    (tmp_path / "model.safetensors").write_bytes(b"dummy")
    step_file = tmp_path / "checkpoint_step_100.safetensors"
    step_file.write_bytes(b"dummy")
    assert _find_latest_checkpoint(str(tmp_path)) == str(step_file)
    assert find_latest_weights(str(tmp_path)) == str(step_file)


def test_find_latest_checkpoint_missing_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        _find_latest_checkpoint(str(tmp_path))
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        find_latest_weights(str(tmp_path))


def test_ckpt_model_loader_resolves_relative_tactile_encoder_root(tmp_path: Path, monkeypatch):
    from omegaconf import OmegaConf

    from touchwam.training.utils import ckpt_model_loader as cml

    ckpt_dir = tmp_path / "TouchWAM-Pretrain"
    enc_dir = ckpt_dir / "tactile_encoder"
    enc_dir.mkdir(parents=True)
    (ckpt_dir / "model.safetensors").write_bytes(b"dummy")
    OmegaConf.save(
        OmegaConf.create(
            {
                "model": {
                    "video_backbone": {"name": "wan_ti2v_5b"},
                    "architecture": {
                        "framework": "touchwam",
                        "variant": "touchwam_regions",
                        "tactile": {
                            "observation_encoder": {
                                "root": "./tactile_encoder",
                            }
                        },
                    },
                }
            }
        ),
        ckpt_dir / "config.yaml",
    )

    # Run from a completely different CWD to prove resolution is relative to ckpt_dir, not CWD
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    captured: dict = {}

    def _fake_resolve(model_cfg):
        captured["resolved_root"] = OmegaConf.select(
            model_cfg, "architecture.tactile.observation_encoder.root"
        )
        raise StopIteration("captured")

    monkeypatch.setattr("touchwam.models.resolve_architecture_config", _fake_resolve)
    with pytest.raises(StopIteration, match="captured"):
        cml.build_architecture_from_ckpt_dir(str(ckpt_dir), weights_required=False)

    assert captured["resolved_root"] == os.path.normpath(str(enc_dir))
