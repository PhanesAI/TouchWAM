"""training.tactile_fast_path: deferred modality layout sync and validation window contracts."""
import pytest
import torch

from touchwam.training.utils.modality_optimizer import (
    DeferredModalitySync,
    _check_layout_states,
    _local_layout_state,
    validate_global_modality_layout,
)


def tactile_samples():
    return [{"training_modality": "video_tactile", "tactile_region_names": ["one"]},
            {"training_modality": "video_tactile", "tactile_region_names": ["one", "two"]}]


def test_layout_state_split_matches_blocking_check():
    samples = tactile_samples()
    assert _check_layout_states([_local_layout_state(samples)]) == validate_global_modality_layout(samples, "cpu")
    bad = [_local_layout_state(samples), [0, 1, *_local_layout_state(samples)[2:]]]
    with pytest.raises(ValueError, match="one global modality"):
        _check_layout_states(bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned host buffer and CUDA event")
def test_deferred_sync_single_process_resolves_layout_codec_and_encoders():
    samples = tactile_samples()
    sync = DeferredModalitySync(torch.device("cuda"), 4, blocking_steps=0)
    sync.start_layout(samples, step=5)
    sync.start_encoders(torch.tensor([0, 1, 0, 1], device="cuda"))
    modality, _, ids = sync.resolve()
    assert modality == validate_global_modality_layout(samples, "cpu") and ids == [1, 3]
    with pytest.raises(RuntimeError, match="before start_layout"):
        sync.resolve()


def test_switches_skip_models_without_a_tactile_path():
    from types import SimpleNamespace

    from touchwam.training.trainer import TouchWAMTrainer

    trainer = TouchWAMTrainer.__new__(TouchWAMTrainer)
    trainer.cfg = SimpleNamespace(training={"tactile_fast_path": {"deferred_modality_sync": True, "input_validation_steps": 20}})
    trainer._configure_tactile_fast_path(object())
    assert trainer._deferred_modality is None and trainer._input_validation_steps is None


def test_p1_windows_count_local_steps_after_resume():
    """A resumed run starts at a large global step; the input checks still switch off after
    ``input_validation_steps`` local steps (once), and the deferred layout check still blocks first."""
    from types import SimpleNamespace

    from touchwam.training.trainer import TouchWAMTrainer

    calls = []
    arch = SimpleNamespace(configure_training_fastpath=lambda **kw: calls.append(kw))
    trainer = TouchWAMTrainer.__new__(TouchWAMTrainer)
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
    trainer.architecture = arch
    trainer._input_validation_steps = 3
    trainer._global_step = 9000  # resumed: never equals the window
    steps = [trainer._advance_tactile_fast_path() for _ in range(6)]
    assert steps == [0, 1, 2, 3, 4, 5]
    assert calls == [{"validate_inputs": False}]
    assert trainer._input_validation_steps is None


def test_p1_validation_window_off_keeps_checks():
    from types import SimpleNamespace

    from touchwam.training.trainer import TouchWAMTrainer

    calls = []
    trainer = TouchWAMTrainer.__new__(TouchWAMTrainer)
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
    trainer.architecture = SimpleNamespace(configure_training_fastpath=lambda **kw: calls.append(kw))
    trainer._input_validation_steps = None
    for _ in range(5):
        trainer._advance_tactile_fast_path()
    assert calls == []
