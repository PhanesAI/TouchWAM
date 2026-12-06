"""Metadata-only fine-tune from the 30 Hz unified latent checkpoint to 20 Hz Bench2Dex."""

import copy
import json

import pytest

from touchwam.models.architectures.touchwam.bench2dex_migration import POLICY_PHASE2, validate_metadata


def specs():
    old = dict(fps=30, future_stride=4, history=4, future_clock="dataset", prediction="latent")
    new = copy.deepcopy(old)
    new.update(fps=20)
    return (
        dict(model_version="touchwam_regions_v1", tactile_spec=json.dumps(old)),
        dict(model_version="touchwam_regions_v1", tactile_spec=json.dumps(new)),
        new,
    )


def test_phase2_fps_migration_is_accepted():
    old, target, new = specs()
    audit = validate_metadata(old, target, POLICY_PHASE2)
    assert audit["target_tactile_spec"] == new and audit["initialized_tensor_names"] == []


def test_nothing_else_may_change():
    old, target, new = specs()
    new["history"] = 8
    with pytest.raises(ValueError, match="Only the tactile fps"):
        validate_metadata(old, dict(target, tactile_spec=json.dumps(new)), POLICY_PHASE2)
    with pytest.raises(ValueError, match="identity"):
        validate_metadata(old, dict(target, model_version="other"), POLICY_PHASE2)
    with pytest.raises(ValueError, match="Unknown tactile metadata migration"):
        validate_metadata(old, target, "unknown_policy")
