"""Serving runtime: StepContext + GraphedStep, tactile cap folding, FP8 FFN, RTC under graph.

GPU tests run a tiny real Wan + ActionDiT regional TouchWAM (random weights) on CUDA; the
FP8 tests additionally need compute capability >= 8.9.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from touchwam.serving.runtime import (
    Fp8Linear,
    attach_serving_runtime,
    fold_tactile_caps,
    unfold_tactile_caps,
    verify_fp8_kernel,
)
from touchwam.serving.runtime.fold import tactile_caps_folded
from touchwam.models import build_architecture
from touchwam.models.architectures.base import BaseTouchWAMArchitecture
from touchwam.models.architectures.touchwam.modules import TactileFlowBlock
from tests.test_oss_golden_contract import _build_canonical_regional, _canonical_forward_inputs, _fixture_region_ids
from tests.test_touchwam import open_gates, tiny_config

CUDA = torch.cuda.is_available()
SM89 = CUDA and torch.cuda.get_device_capability() >= (8, 9)
needs_cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")
needs_fp8 = pytest.mark.skipif(not SM89, reason="FP8 needs compute capability >= 8.9")
N_REGIONS = 12
MAX_TEXT = 16


@pytest.fixture(autouse=True)
def _restore_pinned_input_h2d():
    """GraphedStep turns pinned input H2D on process-wide; keep that out of later test modules."""
    from touchwam.models.h2d import pinned_input_h2d, set_pinned_input_h2d

    previous = pinned_input_h2d()
    yield
    set_pinned_input_h2d(previous)


# ---------------------------------------------------------------- tiny real-Wan model


def _prompt_wan_class():
    from touchwam.models.video_backbone.wan_backbone import Wan21

    class PromptWan(Wan21):
        """Real Wan DiT; preprocessing is synthetic: prompt-dependent text of prompt-dependent length."""

        def preprocess_input_for_inference(self, *, prompt, seed, **_):
            weight = self.dit.patch_embedding.weight
            noise = torch.Generator().manual_seed(seed)
            latents = torch.randn(1, 4, 3, 4, 4, generator=noise)
            length = 3 + len(prompt) % 7
            text = torch.Generator().manual_seed(sum(map(ord, prompt)))
            context = torch.randn(1, length, 32, generator=text)
            latents = latents.to(weight.device, weight.dtype)
            return dict(
                latents=latents,
                noise=latents,
                first_frame_latents=latents[:, :, :1].clone(),
                fuse_vae_embedding_in_latents=True,
                context=context.to(weight.device, weight.dtype),
                seq_lens=torch.tensor([length], device=weight.device),
                prompt=prompt,
                seed=seed,
                num_inference_steps=10,
            )

    return PromptWan


def build_wan_touchwam(monkeypatch, *, device="cuda", dtype=torch.bfloat16):
    from touchwam.models.action_backbone.scheduler import ActionScheduler
    from touchwam.third_party.wan.models.dit import WanModel

    prompt_wan = _prompt_wan_class()

    def init_video(self, cfg):
        dit = WanModel(dim=96, in_dim=4, out_dim=4, ffn_dim=192, text_dim=32, freq_dim=32, eps=1e-6,
                       patch_size=(1, 2, 2), num_heads=4, num_layers=3, has_image_input=False,
                       seperated_timestep=True, fuse_vae_embedding_in_latents=True)
        self.video_backbone = prompt_wan(SimpleNamespace(dit=dit, scheduler=ActionScheduler()))

    monkeypatch.setattr(BaseTouchWAMArchitecture, "_init_video_backbone", init_video)
    cfg = tiny_config()
    cfg.update(attn_head_dim=24, video_dim=96)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4321)
        model = build_architecture("touchwam_regions", cfg)
        open_gates(model)
        for name, param in model.named_parameters():
            if "write_video.out" in name or "write_action.out" in name:
                torch.nn.init.normal_(param, mean=0.0, std=0.05)
    model.set_dtype_device(dtype, torch.device(device))
    model.init_training_schedulers()
    model.eval()
    return model


def request(prompt, proprio_seed, *, seed=7, **extra):
    g = torch.Generator().manual_seed(proprio_seed)
    return dict(
        prompt=prompt,
        proprio=torch.randn(1, 7, generator=g),
        tactile_maps=torch.rand(1, 2, N_REGIONS, 1, 8, 8, generator=g),
        tactile_valid=torch.ones(1, 2, N_REGIONS, dtype=torch.bool),
        tactile_region_ids=_fixture_region_ids(N_REGIONS)[None],
        tactile_layout_present=torch.ones(1, N_REGIONS, dtype=torch.bool),
        schedule=[(1000.0, 1000.0), (750.0, 750.0), (500.0, 500.0), (250.0, 250.0), (0.0, 0.0)],
        action_num_frames=5,
        decode_video=False,
        seed=seed,
        unnormalize=False,
        **extra,
    )


REQ1 = ("pick up the red block", 11)
REQ2 = ("place the blue cup on the striped mat", 22)  # different text length and proprio


def outputs(result):
    return np.asarray(result["actions"]), np.asarray(result["future_tactile_maps"])


def generate(model, req, monkeypatch, *, graph=True):
    monkeypatch.setenv("TOUCHWAM_CUDA_GRAPH", "1" if graph else "0")
    return outputs(model.generate(**req))


def assert_bitwise(a, b):
    for x, y in zip(a, b):
        assert x.shape == y.shape
        np.testing.assert_array_equal(x, y)


# ---------------------------------------------------------------- 1. StepContext + GraphedStep


@needs_cuda
def test_graph_step_context_fresh_proprio_and_prompt_per_request(monkeypatch):
    model = build_wan_touchwam(monkeypatch)
    req1, req2 = request(*REQ1), request(*REQ2)
    req1_other_proprio = request(REQ1[0], 33)
    with attach_serving_runtime(model, "bf16", max_text_len=MAX_TEXT) as runtime:
        graph1 = generate(model, req1, monkeypatch)
        graph2 = generate(model, req2, monkeypatch)
        graph3 = generate(model, req1_other_proprio, monkeypatch)
        graph1_again = generate(model, req1, monkeypatch)
        graphed = model._cuda_graph_step
        assert not graphed.disabled and graphed.replays >= 4 * 4
        # Fixed-length text padding: prompts of different lengths share one graph.
        assert graphed.captures == 1
        assert runtime.builder.reallocations == len(runtime.builder._buffers)
        assert tactile_caps_folded(model)
        eager1 = generate(model, req1, monkeypatch, graph=False)
        eager2 = generate(model, req2, monkeypatch, graph=False)
        eager3 = generate(model, req1_other_proprio, monkeypatch, graph=False)
    assert_bitwise(graph1, eager1)
    assert_bitwise(graph2, eager2)
    assert_bitwise(graph3, eager3)
    assert_bitwise(graph1_again, graph1)  # nothing of request 2/3 is left in the graph inputs
    for a, b in ((graph1, graph2), (graph1, graph3)):  # prompt and proprio both reach the replay
        assert not np.allclose(a[0], b[0], atol=1e-3)
        assert not np.allclose(a[1], b[1], atol=1e-3)
    assert "_serving_runtime" not in model.__dict__ and not tactile_caps_folded(model)


@needs_cuda
def test_step_context_projects_once_per_request(monkeypatch):
    """K/V projections and the tactile caps leave the per-step path entirely."""
    from touchwam.models.action_backbone.separate_action_dit import BridgeCrossAttention
    from touchwam.models.architectures.touchwam import modules as touch_modules
    from touchwam.third_party.wan.models.dit import CrossAttention

    model = build_wan_touchwam(monkeypatch)
    calls = {"video_kv": 0, "action_kv": 0, "spectral_cap": 0}

    def counting(key, fn):
        def wrapper(*args, **kwargs):
            calls[key] += 1
            return fn(*args, **kwargs)
        return wrapper

    monkeypatch.setattr(CrossAttention, "text_kv", counting("video_kv", CrossAttention.text_kv))
    monkeypatch.setattr(BridgeCrossAttention, "context_kv", counting("action_kv", BridgeCrossAttention.context_kv))
    monkeypatch.setattr(touch_modules, "_spectral_cap", counting("spectral_cap", touch_modules._spectral_cap))
    steps, blocks = 4, len(model.video_backbone.dit.blocks)
    generate(model, request(*REQ1), monkeypatch, graph=False)
    assert calls == {"video_kv": steps * blocks, "action_kv": steps * blocks,
                     "spectral_cap": steps * 4 * len(model.touch_v2.blocks)}
    with attach_serving_runtime(model, "bf16", max_text_len=MAX_TEXT):
        calls.update(video_kv=0, action_kv=0, spectral_cap=0)
        generate(model, request(*REQ1), monkeypatch, graph=False)
        generate(model, request(*REQ2), monkeypatch, graph=False)
    assert calls == {"video_kv": 2 * blocks, "action_kv": 2 * blocks, "spectral_cap": 0}


@needs_cuda
def test_step_context_matches_unattached_forward_fp32(monkeypatch):
    """Padding + precomputed K/V + folded caps: the same math as the unattached model."""
    model = build_wan_touchwam(monkeypatch, dtype=torch.float32)
    req = request(*REQ2)
    baseline = generate(model, req, monkeypatch, graph=False)
    with attach_serving_runtime(model, "bf16", max_text_len=MAX_TEXT):
        served = generate(model, req, monkeypatch, graph=False)
        served_graph = generate(model, req, monkeypatch)
    for a, b in zip(baseline, served):
        np.testing.assert_allclose(a, b, rtol=0, atol=2e-5)
    assert_bitwise(served, served_graph)


@needs_cuda
def test_profile_change_and_rope_impl_recapture_and_roll_back(monkeypatch):
    from touchwam.third_party.wan.models import dit as wan_dit

    model = build_wan_touchwam(monkeypatch)
    req = request(*REQ1)
    with attach_serving_runtime(model, "bf16", max_text_len=MAX_TEXT) as runtime:
        generate(model, req, monkeypatch)
        key = model._cuda_graph_step.signature[0]
        assert key == runtime.graph_key() and key[1] == "bf16"
        with pytest.raises(ValueError, match="already attached"):
            attach_serving_runtime(model, "bf16")
    with attach_serving_runtime(model, "bf16", max_text_len=MAX_TEXT, rope_impl="fp32"):
        assert all(b.rope_impl == "fp32" for b in model.video_backbone.dit.blocks)
        assert wan_dit._ROPE_IMPL == "fp64"  # per model, no global mutation
        generate(model, req, monkeypatch)
        assert model._cuda_graph_step.signature[0][3] == "fp32"
    assert all(b.rope_impl is None for b in model.video_backbone.dit.blocks)
    with pytest.raises(ValueError, match="Unknown serving profile"):
        attach_serving_runtime(model, "fp4")


# ---------------------------------------------------------------- 2. tactile cap folding


def _binding_block(seed=0, device="cpu", dtype=torch.float32):
    torch.manual_seed(seed)
    block = TactileFlowBlock(16, 4, 32, 24)
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(0, 0.3)
        # Non-identity LayerNorm gammas, and weights/biases far above every cap.
        block.read_norm.weight.uniform_(0.2, 3.0)
        block.video_read[0].weight.uniform_(0.2, 3.0)
        block.action_read[0].weight.uniform_(0.2, 3.0)
        for lin in (block.video_read[1], block.action_read[1], block.read_va.q, block.read_va.k):
            lin.weight.mul_(40)
            lin.bias.mul_(20)
        for ln in (block.video_read[0], block.action_read[0], block.read_norm):
            ln.bias.mul_(20)
    block = block.to(device=device, dtype=dtype).eval()
    ratios = block.read_cap_ratios()
    assert all(v > 1.0 for v in ratios.values()), ratios  # every cap binds
    return block


def _block_inputs(device="cpu", dtype=torch.float32):
    g = torch.Generator().manual_seed(3)
    f = lambda *s: torch.randn(*s, generator=g).to(device=device, dtype=dtype)  # noqa: E731
    future_valid = torch.ones(2, 6, dtype=torch.bool, device=device)
    history_valid = torch.ones(2, 5, dtype=torch.bool, device=device)
    history_valid[1, 2] = False
    return (f(2, 6, 16), f(2, 5, 16), future_valid, history_valid, f(2, 16), f(2, 9, 32), f(2, 4, 24)), 3


@pytest.mark.parametrize("device,dtype", [("cpu", torch.float32)] + ([("cuda", torch.bfloat16)] if CUDA else []))
def test_fold_tactile_caps_bitwise(device, dtype):
    block = _binding_block(device=device, dtype=dtype)
    args, clean = _block_inputs(device, dtype)
    with torch.no_grad():
        reference = block(*args, clean_video_tokens=clean)
        assert fold_tactile_caps(block) == 1 and block._folded_read_caps is not None
        folded = block(*args, clean_video_tokens=clean)
        q_w = block._folded_read_caps["read_va_q_weight"]
        assert not torch.equal(q_w, block.read_va.q.weight)  # the gamma-aware cap is active
    for a, b in zip(reference, folded):
        assert torch.equal(a, b), float((a.float() - b.float()).abs().max())
    # Training never reads folded tensors (weights may change).
    block.train()
    poisoned = {k: torch.full_like(v, float("nan")) for k, v in block._folded_read_caps.items()}
    block._folded_read_caps = poisoned
    with torch.no_grad():
        assert all(torch.isfinite(t).all() for t in block(*args, clean_video_tokens=clean))
    with pytest.raises(ValueError, match="eval-only"):
        fold_tactile_caps(block)
    block.eval()
    assert unfold_tactile_caps(block) == 1 and block._folded_read_caps is None


def test_fold_tactile_caps_full_model_bitwise_and_state_dict_unchanged(monkeypatch):
    model = _build_canonical_regional(monkeypatch)
    keys = set(model.state_dict())
    with torch.no_grad():
        reference = model(**_canonical_forward_inputs())
        assert fold_tactile_caps(model) == len(model.touch_v2.blocks) > 0
        folded = model(**_canonical_forward_inputs())
    assert set(model.state_dict()) == keys
    for a, b in zip(reference, folded):
        assert torch.equal(a, b)
    unfold_tactile_caps(model)


# ---------------------------------------------------------------- 3. FP8


@needs_fp8
def test_fp8_kernel_and_recompute_gelu_never_bypasses_fp8(monkeypatch):
    verify_fp8_kernel("cuda")
    from touchwam.third_party.wan import fused_block as wan_fused

    model = build_wan_touchwam(monkeypatch)
    block = model.video_backbone.dit.blocks[0]
    x = torch.randn(1, 12, 96, device="cuda", dtype=torch.bfloat16)
    zeros = torch.zeros(1, 1, 96, device="cuda", dtype=torch.bfloat16)
    calls = []
    real = wan_fused.recompute_gelu_linear
    monkeypatch.setattr(wan_fused, "recompute_gelu_linear", lambda h, lin: calls.append(lin) or real(h, lin))
    wan_fused.post_cross_attn(block, x, torch.zeros_like(x), zeros, zeros, zeros + 1)
    assert len(calls) == 1  # plain nn.Linear keeps the memory-saving kernel
    linear = block.ffn[2]
    block.ffn[2] = Fp8Linear(linear, static=False)
    linear.weight.data = linear.weight.data.cpu()  # an offloaded BF16 weight must never be read
    out = wan_fused.post_cross_attn(block, x, torch.zeros_like(x), zeros, zeros, zeros + 1)
    assert len(calls) == 1 and torch.isfinite(out).all()


@needs_fp8
def test_fp8_dynamic_and_static_profiles(monkeypatch, tmp_path):
    model = build_wan_touchwam(monkeypatch)
    blocks = model.video_backbone.dit.blocks
    originals = {(i, j): blocks[i].ffn[j].weight.detach().clone() for i in range(len(blocks)) for j in (0, 2)}
    req1, req2 = request(*REQ1), request(*REQ2)
    with attach_serving_runtime(model, "bf16", max_text_len=MAX_TEXT):
        reference = generate(model, req1, monkeypatch)
    free_before = torch.cuda.memory_allocated()

    with attach_serving_runtime(model, "fp8_dynamic", max_text_len=MAX_TEXT) as runtime:
        assert all(isinstance(b.ffn[j], Fp8Linear) for b in blocks for j in (0, 2))
        assert runtime.quantization.offloaded_bytes > 0
        assert torch.cuda.memory_allocated() < free_before + runtime.quantization.offloaded_bytes
        dynamic = generate(model, req1, monkeypatch)
        assert not model._cuda_graph_step.disabled and model._cuda_graph_step.captures == 1
        assert_bitwise(dynamic, generate(model, req1, monkeypatch, graph=False))
        with pytest.raises(RuntimeError, match="quantized serving runtime"):
            model.save_checkpoint(str(tmp_path / "quantized.safetensors"))
    assert np.abs(dynamic[0] - reference[0]).mean() < 0.05
    assert np.abs(dynamic[1] - reference[1]).mean() < 0.05

    with attach_serving_runtime(model, "fp8_static", max_text_len=MAX_TEXT,
                                calibration_fn=[req1, req2], calibration_requests=2) as runtime:
        modules = runtime.quantization.modules
        assert all(m.static and m.scale_locked and not m.collecting_scales for m in modules)
        assert all(float(m.act_scale) > 0 for m in modules)
        digest = runtime.calibration_hash
        assert digest and model.__dict__.get("_serving_graph_suspended") is False
        static = generate(model, req1, monkeypatch)
        graphed = model._cuda_graph_step
        assert not graphed.disabled and graphed.signature[0] == ("serving", "fp8_static", digest, None)
        assert_bitwise(static, generate(model, req1, monkeypatch, graph=False))
        # Recalibration drops the graph; the next request captures the new static branch.
        from touchwam.serving.runtime import calibrate_static_fp8

        new_digest = calibrate_static_fp8(model, [req2], calibration_requests=1)
        assert model.__dict__.get("_cuda_graph_step") is None
        generate(model, req1, monkeypatch)
        assert model._cuda_graph_step.signature[0][2] == new_digest
    assert np.abs(static[0] - reference[0]).mean() < 0.05

    # close() restores the exact BF16 modules on the device and allows saving again.
    assert runtime.quantization.modules == []  # _replaced cleared so FP8 tensors are freed
    for (i, j), weight in originals.items():
        layer = blocks[i].ffn[j]
        assert type(layer) is torch.nn.Linear and layer.weight.is_cuda and torch.equal(layer.weight, weight)
    assert not getattr(model, "_serving_quantized", False)
    model.save_checkpoint(str(tmp_path / "restored.safetensors"))
    with attach_serving_runtime(model, "bf16", max_text_len=MAX_TEXT):
        assert_bitwise(generate(model, req1, monkeypatch), reference)


@needs_fp8
def test_fp8_quantize_midway_failure_rolls_back_cleanly(monkeypatch):
    from touchwam.serving.runtime import fp8 as fp8_mod

    model = build_wan_touchwam(monkeypatch)
    blocks = model.video_backbone.dit.blocks
    originals = {(i, j): blocks[i].ffn[j] for i in range(len(blocks)) for j in (0, 2)}
    orig_cls = fp8_mod.Fp8Linear
    calls = 0

    def flaky_fp8(linear, *, static):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected midway quantization failure")
        return orig_cls(linear, static=static)

    monkeypatch.setattr(fp8_mod, "Fp8Linear", flaky_fp8)
    with pytest.raises(RuntimeError, match="injected midway quantization failure"):
        fp8_mod.quantize_wan_ffn_fp8(model, static=False)
    for (i, j), orig_layer in originals.items():
        assert blocks[i].ffn[j] is orig_layer and orig_layer.weight.is_cuda
    assert not getattr(model, "_serving_quantized", False)


@needs_fp8
def test_fp8_static_requires_calibration(monkeypatch):
    model = build_wan_touchwam(monkeypatch)
    with pytest.raises(ValueError, match="calibration_fn"):
        attach_serving_runtime(model, "fp8_static")
    assert "_serving_runtime" not in model.__dict__
    assert all(type(b.ffn[0]) is torch.nn.Linear for b in model.video_backbone.dit.blocks)


# ---------------------------------------------------------------- 4. RTC under the graph


@needs_cuda
@pytest.mark.parametrize("attached", [True, False])
def test_rtc_prefix_runs_in_graph_and_matches_eager(monkeypatch, attached):
    model = build_wan_touchwam(monkeypatch)
    g = torch.Generator().manual_seed(5)
    prefix = torch.randn(1, 4, 7, generator=g).to(torch.bfloat16).float()
    req = request(*REQ1, action_prefix=prefix, prefix_length=2)
    runtime = attach_serving_runtime(model, "bf16", max_text_len=MAX_TEXT) if attached else None
    try:
        graph = generate(model, req, monkeypatch)
        graphed = model._cuda_graph_step
        assert not graphed.disabled and graphed.captures == 1 and graphed.replays == 4
        eager = generate(model, req, monkeypatch, graph=False)
        no_prefix = generate(model, request(*REQ1), monkeypatch)
    finally:
        if runtime is not None:
            runtime.close()
    assert_bitwise(graph, eager)
    np.testing.assert_array_equal(graph[0][:2], prefix[0, :2].numpy())
    assert not np.allclose(graph[0][2:], no_prefix[0][2:], atol=1e-3)


# ---------------------------------------------------------------- generate(unnormalize=...)


def test_generate_unnormalize_flag(monkeypatch):
    model = _build_canonical_regional(monkeypatch)
    model.normalizer = SimpleNamespace(unnormalize=lambda a: a * 2 + 1)
    from tests.test_oss_golden_contract import _canonical_generate_requests

    req, _ = _canonical_generate_requests()
    raw = model.generate(**req, unnormalize=False)["actions"]
    default = model.generate(**req)["actions"]
    np.testing.assert_array_equal(default, raw * 2 + 1)


# ---------------------------------------------------------------- bench


@needs_fp8
def test_bench_reports_latency_vram_and_action_tactile_errors(monkeypatch):
    from touchwam.serving.runtime.bench import Workload, benchmark, format_report

    monkeypatch.setenv("TOUCHWAM_CUDA_GRAPH", "1")
    model = build_wan_touchwam(monkeypatch)
    workload = Workload(model, evaluation=[request(*REQ1), request(*REQ2, seed=9)],
                        calibration=[request(*REQ2)], max_text_len=MAX_TEXT)
    report = benchmark(workload, ["fp8_dynamic", "fp8_static"], repeats=1, warmup=0)
    assert list(report["profiles"]) == ["bf16", "fp8_dynamic", "fp8_static"]
    base = report["profiles"]["bf16"]
    assert base["errors"]["action"]["max_abs"] == 0 and base["errors"]["tactile"]["max_abs"] == 0 and base["passed"]
    for name in ("fp8_dynamic", "fp8_static"):
        entry = report["profiles"][name]
        assert entry["latency_ms"]["p50"] > 0 and entry["peak_vram_gib"] > 0
        assert entry["cuda_graph"]["captures"] == 1 and not entry["cuda_graph"]["disabled"]
        assert len(entry["errors"]["action"]["mae_by_dimension"]) == 7
        assert len(entry["errors"]["tactile"]["p99_by_dimension"]) == N_REGIONS
        assert set(entry["checks"]) == {"action_mae<=0.015", "action_max_abs<=0.1", "tactile_mae<=0.015"}
    assert report["profiles"]["fp8_static"]["calibration_hash"]
    assert "fp8_static" in format_report(report)
    assert "_serving_runtime" not in model.__dict__


def test_cuda_device_context_selects_non_zero_cuda_device(monkeypatch):
    import contextlib

    from touchwam.models.architectures.touchwam.cuda_graph import _cuda_device_context

    seen: list = []

    @contextlib.contextmanager
    def fake_device(dev):
        seen.append(dev)
        yield

    monkeypatch.setattr(torch.cuda, "device", fake_device)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

        @property
        def device(self):
            return torch.device("cuda:1")

    t = _FakeCudaTensor._make_subclass(_FakeCudaTensor, torch.zeros(1))
    with _cuda_device_context([torch.zeros(1), t]):
        pass
    assert seen == [torch.device("cuda:1")]
    with _cuda_device_context([torch.zeros(1)]):
        pass
    assert seen == [torch.device("cuda:1")]
