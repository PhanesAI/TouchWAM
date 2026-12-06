"""Cache identity must be checked against restored, not initial, weights."""
import json
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from touchwam.data.utils.encode_cache import verify_encoder_weights, text_encoder_fingerprint, tree_digest
from touchwam.training.trainer import TouchWAMTrainer


def fixture(tmp_path):
    run = tmp_path / 'run'
    tokenizer = run / 'tokenizer'
    tokenizer.mkdir(parents=True)
    (tokenizer / 'vocab.json').write_text('{"token": 1}')
    cache = tmp_path / 'cache'
    cache.mkdir()
    vb = SimpleNamespace(text_encoder=torch.nn.Linear(2, 3, bias=False))
    original = vb.text_encoder.weight.detach().clone()
    (cache / 'meta.json').write_text(json.dumps({
        'encoder_fingerprint': text_encoder_fingerprint(vb),
        'tokenizer_sha256': tree_digest(tokenizer)}))
    cfg = OmegaConf.create({'dataloader': {'text_cache_dir': str(cache)},
        'training': {'finetune_ckpt_path': None, 'resume_ckpt_path': str(run)}})
    return cfg, SimpleNamespace(video_backbone=vb), original, run


def test_resume_checks_only_restored_encoder_and_rejects_stale_tokenizer(tmp_path, monkeypatch):
    monkeypatch.setenv('LOCAL_RANK', '0')
    cfg, arch, original, run = fixture(tmp_path)
    state = run / 'accel_state_step_4'
    state.mkdir()
    (state / 'trainer_state.json').write_text(json.dumps({
        'global_step': 4, 'opt_step': 4, 'epoch': 0,
        'batches_per_epoch': 10, 'gradient_accumulation_steps': 1, 'optimizer_boundary': True}))
    with torch.no_grad():
        arch.video_backbone.text_encoder.weight.zero_()
    with pytest.raises(ValueError, match='different encoder weights'):
        verify_encoder_weights(cfg, arch)
    trainer = TouchWAMTrainer.__new__(TouchWAMTrainer)
    trainer.cfg = cfg
    trainer.architecture = arch
    trainer.accelerator = SimpleNamespace(is_main_process=True, unwrap_model=lambda a: a)
    def restore(accelerator, path):
        with torch.no_grad():
            arch.video_backbone.text_encoder.weight.copy_(original)
    monkeypatch.setattr('touchwam.training.trainer.load_full_state', restore)
    assert trainer.resume_if_configured(str(state), [None] * 10, 1) == (4, 4, 0, 4)
    (run / 'tokenizer/vocab.json').write_text('{"token": 2}')
    with pytest.raises(ValueError, match='different tokenizer'):
        trainer.resume_if_configured(str(state), [None] * 10, 1)


@pytest.mark.parametrize('kind', ['finetune_file', 'finetune_dir', 'resume_dir', 'resume_state'])
def test_tokenizer_source_resolution(tmp_path, monkeypatch, kind):
    monkeypatch.setenv('LOCAL_RANK', '0')
    cfg, arch, _, run = fixture(tmp_path)
    if kind.startswith('finetune'):
        cfg.training.resume_ckpt_path = None
        cfg.training.finetune_ckpt_path = str(run / 'checkpoint_step_4.safetensors' if kind.endswith('file') else run)
    elif kind == 'resume_state':
        cfg.training.resume_ckpt_path = str(run / 'accel_state_step_4')
    verify_encoder_weights(cfg, arch)


def test_resume_still_rejects_different_restored_weights(tmp_path, monkeypatch):
    monkeypatch.setenv('LOCAL_RANK', '0')
    cfg, arch, _, _ = fixture(tmp_path)
    with torch.no_grad():
        arch.video_backbone.text_encoder.weight.add_(1)
    with pytest.raises(ValueError, match='different encoder weights'):
        verify_encoder_weights(cfg, arch)


@pytest.mark.parametrize("empty", [False, True])
def test_missing_or_empty_tokenizer_never_has_a_valid_fingerprint(tmp_path, empty):
    from touchwam.data.utils.encode_cache import checkpoint_tokenizer_dir
    run = tmp_path / "run"
    if empty:
        (run / "tokenizer").mkdir(parents=True)
    cfg = OmegaConf.create({"training": {"finetune_ckpt_path": str(run / "checkpoint.safetensors")}})
    with pytest.raises(ValueError, match="Missing or empty"):
        checkpoint_tokenizer_dir(cfg)
