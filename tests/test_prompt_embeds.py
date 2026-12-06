"""Precomputed prompts: same conditioning as online UMT5, and no way to serve a wrong one."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from touchwam.serving import engine as engine_module
from touchwam.serving import server as server_module
from touchwam.serving.prompt_embeds import (
    encode_prompts,
    load_prompt_embeds,
    release_text_encoder,
    resolve_prompt_embed_path,
    save_prompt_embeds,
)
from touchwam.third_party.wan import encode as wan_encode

ROOT = Path(__file__).resolve().parents[1]
TOKENS = 12
DIM = 8


class Tokenizer:
    """Prompt length in words + 1 valid tokens, padded to the requested width."""

    def __call__(self, prompts, return_mask, add_special_tokens, max_length, padding, truncation):
        width = 512 if padding == "max_length" else max(len(p.split()) + 1 for p in prompts)
        mask = torch.zeros(len(prompts), width, dtype=torch.long)
        for row, prompt in enumerate(prompts):
            mask[row, : len(prompt.split()) + 1] = 1
        return mask.clone(), mask


class TextEncoder(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.randn(DIM, generator=torch.Generator().manual_seed(seed)))

    def forward(self, ids, mask):
        position = torch.arange(ids.shape[1], dtype=self.scale.dtype, device=ids.device)
        return (position[None, :, None] + 1) * self.scale * ids[..., None].to(self.scale.dtype)


def backbone(seed=0):
    return SimpleNamespace(_tokenizer=Tokenizer(), text_encoder=TextEncoder(seed), device=torch.device("cpu"),
                           dtype=torch.float32)


@pytest.fixture
def built(tmp_path):
    vb = backbone()
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer/vocab.json").write_text("{}")
    path = tmp_path / "prompt_embeds.safetensors"
    save_prompt_embeds(path, encode_prompts(vb, ["", "insert the plug", ""], device="cpu"), backbone=vb,
                       ckpt_dir=tmp_path, device="cpu")
    return vb, path, tmp_path


def test_rebuilt_context_is_exactly_the_online_context(built):
    vb, path, _ = built
    embeds = load_prompt_embeds(path)
    assert list(embeds.rows) == ["", "insert the plug"]
    for prompt in embeds.rows:
        with torch.no_grad():
            online = wan_encode.encode_text([prompt], tokenizer=vb._tokenizer, text_encoder=vb.text_encoder,
                                            device="cpu")
        cached = embeds.context(prompt, device="cpu", dtype=torch.float32)
        assert cached[0].shape == online[0].shape == (1, 512, DIM)
        assert torch.equal(cached[0], online[0])
        assert torch.equal(cached[1], online[1])


def test_cpu_encoding_is_recorded_and_warned_about(built, caplog):
    _, path, _ = built
    with caplog.at_level("WARNING", logger="touchwam.serving.prompt_embeds"):
        assert load_prompt_embeds(path).encoder_device == "cpu"
    assert "differs slightly from GPU encoding" in caplog.text


def test_context_is_cast_to_the_model_dtype(built):
    _, path, _ = built
    context, _ = load_prompt_embeds(path).context("", device="cpu", dtype=torch.bfloat16)
    assert context.dtype == torch.bfloat16


def test_release_drops_the_matching_encoder(built):
    vb, path, ckpt_dir = built
    release_text_encoder(vb, load_prompt_embeds(path), dtype=torch.float32, ckpt_dir=ckpt_dir)
    assert vb.text_encoder is None


def test_release_refuses_embeddings_from_another_encoder(built):
    _, path, ckpt_dir = built
    other = backbone(seed=1)
    with pytest.raises(ValueError, match="different text encoder"):
        release_text_encoder(other, load_prompt_embeds(path), dtype=torch.float32, ckpt_dir=ckpt_dir)
    assert other.text_encoder is not None


def test_release_refuses_embeddings_from_another_tokenizer(built):
    vb, path, ckpt_dir = built
    (ckpt_dir / "tokenizer/vocab.json").write_text('{"a": 1}')
    with pytest.raises(ValueError, match="different tokenizer"):
        release_text_encoder(vb, load_prompt_embeds(path), dtype=torch.float32, ckpt_dir=ckpt_dir)


def test_missing_file_says_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_prompt_embeds.py"):
        load_prompt_embeds(tmp_path / "absent.safetensors")


def test_foreign_file_is_refused(tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "foreign.safetensors"
    save_file({"row_0": torch.zeros(1, DIM)}, path, metadata={"format": "other"})
    with pytest.raises(ValueError, match="touchwam_prompt_embeds_v1"):
        load_prompt_embeds(path)


def test_uncached_prompt_without_encoder_names_the_prompt():
    with pytest.raises(ValueError, match="pull the plug"):
        wan_encode.encode_text_for_inference("pull the plug", vace_cache=None, prompt_embed_cache={},
                                             tokenizer=Tokenizer(), text_encoder=None, device="cpu")


def test_cached_prompt_needs_no_encoder(built):
    _, path, _ = built
    cache = load_prompt_embeds(path).prompt_cache(device="cpu", dtype=torch.float32)
    result = wan_encode.encode_text_for_inference("insert the plug", vace_cache=None, prompt_embed_cache=cache,
                                                  tokenizer=Tokenizer(), text_encoder=None, device="cpu")
    assert result is cache["insert the plug"]


def bare_engine(optimization, vb):
    engine = object.__new__(engine_module.JointInferenceEngine)
    engine.cfg = OmegaConf.create({"optimization": optimization})
    engine.architecture = SimpleNamespace(video_backbone=vb)
    engine._init_optimizations()
    return engine


def test_engine_keeps_every_precomputed_prompt_past_the_lru_size(built):
    vb, path, _ = built
    engine = bare_engine({"prompt_embed_cache": {"enabled": True, "maxsize": 1}, "prompt_embed_file": str(path)}, vb)
    assert set(engine._prompt_embed_cache) == {"", "insert the plug"}


def test_engine_refuses_a_file_with_the_cache_disabled(built):
    vb, path, _ = built
    with pytest.raises(ValueError, match="prompt_embed_cache"):
        bare_engine({"prompt_embed_cache": {"enabled": False}, "prompt_embed_file": str(path)}, vb)


def test_engine_default_stays_empty():
    assert len(bare_engine({}, None)._prompt_embed_cache) == 0


def test_relative_file_is_found_in_the_checkpoint_directory(tmp_path):
    assert resolve_prompt_embed_path("embeds.safetensors", tmp_path) == tmp_path / "embeds.safetensors"
    assert resolve_prompt_embed_path("/abs/e.safetensors", tmp_path) == Path("/abs/e.safetensors")


def test_server_hands_the_resolved_file_to_loader_and_engine(tmp_path, monkeypatch):
    import touchwam.serving
    import touchwam.serving.model_loader as model_loader

    seen = {}

    def load(ckpt_dir, **kwargs):
        seen.update(kwargs)
        return OmegaConf.create({}), object()

    monkeypatch.setattr(model_loader, "load_from_checkpoint_dir", load)
    monkeypatch.setattr(touchwam.serving, "JointInferenceEngine", lambda cfg, architecture: cfg)
    monkeypatch.setattr(server_module, "PolicyServer", lambda engine, cfg, readiness_token: engine)
    cfg = OmegaConf.create({"optimization": {"prompt_embed_file": "embeds.safetensors"}})
    merged = server_module.build_server_from_config(cfg, str(tmp_path), device="cpu")
    assert seen["prompt_embed_file"] == str(tmp_path / "embeds.safetensors")
    assert merged.optimization.prompt_embed_file == str(tmp_path / "embeds.safetensors")


def test_builder_always_includes_the_empty_prompt(tmp_path):
    spec = importlib.util.spec_from_file_location("build_prompt_embeds", ROOT / "scripts/precompute/build_prompt_embeds.py")
    builder = importlib.util.module_from_spec(spec)
    path_before = list(sys.path)
    spec.loader.exec_module(builder)
    sys.path[:] = path_before
    prompts_file = tmp_path / "prompts.txt"
    prompts_file.write_text("second\n\nfirst\n")
    assert builder.collect_prompts(["first"], prompts_file, tmp_path) == ["", "first", "second"]
    with pytest.raises(ValueError, match="no prompts"):
        builder.collect_prompts([""], None, tmp_path)


def test_builder_takes_the_benchmark_prompts_of_the_checkpoint(tmp_path):
    spec = importlib.util.spec_from_file_location("build_prompt_embeds", ROOT / "scripts/precompute/build_prompt_embeds.py")
    builder = importlib.util.module_from_spec(spec)
    path_before = list(sys.path)
    spec.loader.exec_module(builder)
    sys.path[:] = path_before
    (tmp_path / "benchmark_metadata.json").write_text(json.dumps({"task_prompts": {"26": "place", "73": "assemble"}}))
    assert builder.collect_prompts(None, None, tmp_path) == ["", "place", "assemble"]


def test_local_preset_serves_precomputed_prompts_without_text_encoder_placement():
    optimization = OmegaConf.load(ROOT / "configs/deploy_bench2dex_4090.yaml").optimization
    assert optimization.prompt_embed_file == "prompt_embeds.safetensors"
    assert "text_encoder_device" not in optimization


def test_builder_refuses_cpu_unless_asked(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("build_prompt_embeds", ROOT / "scripts/precompute/build_prompt_embeds.py")
    builder = importlib.util.module_from_spec(spec)
    path_before = list(sys.path)
    spec.loader.exec_module(builder)
    sys.path[:] = path_before
    monkeypatch.setattr(sys, "argv", ["build", "--ckpt-dir", "x", "--prompt", "p", "--device", "cpu"])
    with pytest.raises(SystemExit):
        builder.main()
    assert "--allow-cpu" in capsys.readouterr().err
