"""Joint Euler inference for the compact third tactile stream."""

from __future__ import annotations

import time

import torch

from touchwam.models.architectures.base import _assert_decode_video_supported, _expand_inputs_for_cfg


def _ensure_cfg_context(backbone, shared, prompt_embed_cache=None):
    """Native Wan preprocessing is conditional-only; encode empty text once.

    Other backbones can supply their own unconditional context. Each text
    branch keeps its own padding mask, including merged CFG batches.
    """
    if isinstance(shared.get("uncond_context"), torch.Tensor):
        return
    if not hasattr(backbone, "_tokenizer") or not hasattr(backbone, "text_encoder"):
        raise ValueError("CFG requires an unconditional text encoder/context")
    from touchwam.third_party.wan.encode import encode_text_for_inference

    context, lengths = encode_text_for_inference(
        "", vace_cache=None, prompt_embed_cache=prompt_embed_cache,
        tokenizer=backbone._tokenizer, text_encoder=backbone.text_encoder, device=backbone.device,
    )
    if context.shape != shared["context"].shape:
        raise ValueError("Conditional and unconditional text context shapes differ")
    shared["uncond_context"] = context
    shared["uncond_context_mask"] = torch.arange(context.shape[1], device=context.device)[None] < lengths[:, None]
    if shared.get("context_mask") is None:
        positions = torch.arange(context.shape[1], device=context.device)[None]
        shared["context_mask"] = (positions < shared["seq_lens"][:, None]) if "seq_lens" in shared else (
            torch.ones(context.shape[:2], dtype=torch.bool, device=context.device)
        )


def _rtc_step(model, actions, at, touch, shared, vt, tt, rtc=None):
    """One conditional denoising step; ``rtc=(action_prefix, prefix_mask)`` pins the executed prefix
    inside the step (graph-static inputs), exactly as the eager loop does before ``_predict``."""
    if rtc is not None:
        action_prefix, prefix_mask = rtc
        actions = torch.where(prefix_mask, action_prefix, actions)
        at = torch.where(prefix_mask.squeeze(-1), 0.0, at)
    return _predict(model, actions, at, touch, shared, vt, 1, False, tt=tt)


def _predict(model, actions, at, touch, shared, vt, scale, merge, *, tt=None):
    tt = at if tt is None else tt
    touch_args = dict(noisy_tactile=touch, tactile_timestep=tt)
    if scale == 1:
        return model(actions, at, **touch_args, **shared, timestep=vt)
    if not isinstance(shared.get("uncond_context"), torch.Tensor):
        raise ValueError("CFG requires uncond_context from the video preprocessor")
    if merge:
        expanded, ax, vx_t, ax_t = _expand_inputs_for_cfg(
            shared,
            action_latents=actions,
            v_timestep=vt,
            a_timestep=at,
        )
        expanded["touch_condition"] = tuple(torch.cat((x, x)) if isinstance(x, torch.Tensor) else x
                                            for x in shared["touch_condition"])
        if isinstance(expanded["touch_condition"][-1], dict):
            extras = {k: torch.cat((v, v)) if isinstance(v, torch.Tensor) else v
                      for k, v in expanded["touch_condition"][-1].items()}
            expanded["touch_condition"] = (*expanded["touch_condition"][:-1], extras)
        expanded["tactile_future_valid"] = torch.cat((shared["tactile_future_valid"],) * 2)
        if "uncond_context_mask" in shared:
            expanded["context_mask"] = torch.cat((shared["uncond_context_mask"], shared["context_mask"]))
        predictions = model(
            ax, ax_t, noisy_tactile=torch.cat((touch, touch)), tactile_timestep=torch.cat((tt, tt)),
            **expanded, timestep=vx_t,
        )
        pairs = [prediction.chunk(2) if prediction is not None else (None, None) for prediction in predictions]
    else:
        conditional = model(actions, at, **touch_args, **shared, timestep=vt)
        uncond_inputs = dict(shared, context=shared["uncond_context"])
        # Respect separate text padding when supplied by a preprocessor.
        if "uncond_context_mask" in shared:
            uncond_inputs["context_mask"] = shared["uncond_context_mask"]
        unconditional = model(actions, at, **touch_args, **uncond_inputs, timestep=vt)
        pairs = zip(unconditional, conditional)
    return tuple(None if cond is None else uncond + scale * (cond - uncond) for uncond, cond in pairs)


@torch.no_grad()
def generate_three_stream(
    model,
    schedule,
    prompt,
    *,
    generation_modality=None,
    tactile_maps=None,
    tactile_valid=None,
    tactile_region_ids=None,
    tactile_layout_present=None,
    tactile_query_mask=None,
    tactile_spatial_valid=None,
    tactile_sensor_ids=None,
    tactile_palm_mode=None,
    tactile_codec=None,
    tactile_observation_maps=None,
    tactile_observation_spatial_valid=None,
    tactile_encoder_ids=None,
    future_tactile_times_s=None,
    vace_video=None,
    first_frame_image=None,
    num_frames=9,
    action_num_frames=None,
    height=384,
    width=320,
    seed=42,
    tiled=True,
    input_video_latents=None,
    num_inference_steps=50,
    shift=5.0,
    dit_cache=None,
    decode_video=True,
    return_video_latents=False,
    profile=False,
    vace_cache=None,
    prompt_embed_cache=None,
    proprio=None,
    cfg_scale=1.0,
    cfg_merge=False,
    active_action_mask=None,
    action_prefix=None,
    prefix_length=0,
    unnormalize=True,
):
    """Generate V, VA, VT or VAT using the training modality names.

    With actions, schedule pairs remain (video timestep, action timestep),
    and touch follows the action *sigma*. Without actions, the second axis is
    the tactile timestep (VT) or an unused video-scale axis (V). No dummy
    actions/proprio are introduced for ego VT. Omission preserves the old
    action-generating API; explicit modes enforce their modality contract.

    ``unnormalize=False`` returns the actions in the model's normalized space (the
    serving engine unnormalizes itself). With a serving runtime attached
    (``touchwam.serving.runtime.attach_serving_runtime``) and ``cfg_scale == 1``, VA/VAT
    requests read their text/proprio conditioning from a per-request ``StepContext``.
    """
    model.eval()
    tactile_options = (tactile_maps, tactile_valid, tactile_region_ids, tactile_layout_present,
                       tactile_query_mask, tactile_spatial_valid, tactile_sensor_ids,
                       tactile_observation_maps, tactile_observation_spatial_valid, tactile_encoder_ids, future_tactile_times_s)
    has_touch_input = any(value is not None for value in tactile_options) or tactile_codec is not None
    explicit_modality = generation_modality is not None
    if generation_modality is None:
        generation_modality = "video_action_tactile" if has_touch_input else "video_action"
    modes = {"video_only", "video_action", "video_tactile", "video_action_tactile"}
    if generation_modality not in modes:
        raise ValueError(f"Unknown generation_modality: {generation_modality}")
    with_action = generation_modality in ("video_action", "video_action_tactile")
    with_touch = generation_modality in ("video_tactile", "video_action_tactile")
    if not with_action:
        if not model.supports_video_only_training:
            raise ValueError("V/VT generation requires a regional TouchWAM checkpoint")
        if proprio is not None or active_action_mask is not None or action_prefix is not None or prefix_length:
            raise ValueError("V/VT generation cannot consume proprio or an action mask")
    if explicit_modality and not with_touch and has_touch_input:
        raise ValueError("V/VA generation cannot consume a tactile layout/history; select VT/VAT")
    if dit_cache is not None:
        raise ValueError("TouchWAM V2 requires DiT cache disabled: the legacy cache stores only V/A predictions")
    if cfg_scale < 1:
        raise ValueError("cfg_scale must be >= 1")
    schedule = [(float(v), float(a)) for v, a in schedule]
    if len(schedule) < 2:
        raise ValueError("A denoising schedule needs at least two endpoints")
    nv, na = model.video_scheduler.num_train_timesteps, model.action_scheduler.num_train_timesteps
    nt = model.tactile_scheduler.num_train_timesteps
    auxiliary_steps = na if with_action else nt if with_touch else nv
    if schedule[0] != (float(nv), float(auxiliary_steps)) or schedule[-1] != (0.0, 0.0):
        raise ValueError("Generation from noise requires sigma endpoints 1 -> 0 for both schedule axes")
    if any(not (0 <= v <= nv and 0 <= a <= auxiliary_steps) for v, a in schedule):
        raise ValueError("Denoising timesteps outside [0,num_train_timesteps]")
    if any(v1 > v0 or a1 > a0 for (v0, a0), (v1, a1) in zip(schedule, schedule[1:])):
        raise ValueError("Denoising schedule must be non-increasing")
    s = model.tactile_spec
    action_num_frames = int(action_num_frames if action_num_frames is not None else 33)
    if with_action and action_num_frames - 1 < s["future_frames"] * s["future_stride"]:
        raise ValueError("Action chunk must cover the configured future tactile horizon")
    start = time.perf_counter()
    device, dtype, vb = model.device, model.dtype, model.video_backbone
    shared = vb.preprocess_input_for_inference(
        prompt=prompt,
        vace_video=vace_video,
        first_frame_image=first_frame_image,
        num_frames=num_frames,
        height=height,
        width=width,
        seed=seed,
        num_inference_steps=num_inference_steps,
        shift=shift,
        tiled=tiled,
        vace_cache=vace_cache,
        prompt_embed_cache=prompt_embed_cache,
        cfg_scale=cfg_scale,
        cfg_merge=cfg_merge,
    )
    if cfg_scale > 1:
        _ensure_cfg_context(vb, shared, prompt_embed_cache)
    if input_video_latents is not None:
        shared["latents"] = input_video_latents.to(device=device, dtype=dtype)
    if shared["latents"].shape[0] != 1:
        raise ValueError("generate currently accepts one observation; forward/compute_loss support batches")
    ref = shared.get("first_frame_latents")
    if ref is not None:
        shared["latents"] = shared["latents"].clone()
        shared["latents"][:, :, : ref.shape[2]] = ref
    if not with_action:
        shared["_strict_video_only"] = True
        shared.pop("proprio", None)
    elif model.uses_proprioception:
        if proprio is None:
            raise ValueError("use_proprioception=True requires proprio")
        shared["proprio"] = torch.as_tensor(proprio, device=device, dtype=dtype)
    codec_options = {"tactile_codec": tactile_codec} if tactile_codec is not None else {}
    if future_tactile_times_s is not None:
        if s.get("future_clock") != "dataset":
            raise ValueError("Per-request future tactile times require tactile.future_clock=dataset")
        times = torch.as_tensor(future_tactile_times_s, dtype=torch.float32).detach().cpu()
        if times.shape == (1, s["future_frames"]):
            times = times[0]
        steps = torch.arange(1, s["future_frames"] + 1)
        if (times.shape != steps.shape or not torch.isfinite(times).all() or times[0] <= 0
                or not torch.allclose(times, steps * times[0], atol=1e-6, rtol=0)):
            raise ValueError("Future tactile query times must be positive evenly spaced seconds on the dataset clock")
        codec_options["future_times"] = times
    if any(x is not None for x in (tactile_observation_maps, tactile_observation_spatial_valid, tactile_encoder_ids)):
        codec_options.update(observation_maps=tactile_observation_maps,
                             observation_spatial_valid=tactile_observation_spatial_valid,
                             encoder_ids=tactile_encoder_ids)
    history, future_valid, token_valid = model.prepare_tactile_generation(
        tactile_maps, tactile_valid, region_ids=tactile_region_ids,
        layout_present=tactile_layout_present, query_mask=tactile_query_mask,
        spatial_valid=tactile_spatial_valid, sensor_ids=tactile_sensor_ids,
        palm_mode=tactile_palm_mode,
        **codec_options,
    )
    shared["touch_condition"] = history
    shared["tactile_future_valid"] = token_valid
    if explicit_modality and with_touch and future_valid.shape[-1] == 0:
        raise ValueError("VT/VAT generation requires a nonempty explicit tactile layout")
    actions = torch.randn(
        1,
        action_num_frames - 1,
        model.action_dim,
        device=device,
        dtype=dtype,
        generator=torch.Generator(device=device).manual_seed(seed),
    ) if with_action else None
    prefix_mask = None
    if isinstance(prefix_length, bool) or not isinstance(prefix_length, int):
        raise ValueError("prefix_length must be integer")
    if not 0 <= prefix_length < action_num_frames - 1:
        raise ValueError("prefix_length must be in [0, H)")
    if action_prefix is not None:
        action_prefix = torch.as_tensor(action_prefix, device=device, dtype=dtype)
        if action_prefix.shape != actions.shape or not torch.isfinite(action_prefix).all():
            raise ValueError("action_prefix must be finite normalized [1,H,D]")
        prefix_mask = torch.arange(actions.shape[1], device=device)[None, :, None] < prefix_length
    elif prefix_length:
        raise ValueError("prefix_length requires action_prefix")
    # A separate RNG preserves the base model's initial action noise for paired checks.
    touch = model.sample_tactile_noise(history, token_valid, seed)
    inactive = model._resolve_inactive_action_dims(active_action_mask, device) if with_action else None
    inactive_noise = actions[..., inactive].clone() if inactive is not None else None
    if prefix_mask is not None and inactive is not None:
        if action_prefix[:, :prefix_length, inactive].any():
            raise ValueError("Inactive normalized action-prefix dimensions must be zero")
    runtime = model.__dict__.get("_serving_runtime")
    step_context = None
    if runtime is not None and cfg_scale == 1 and with_action:
        # Once per request, outside the graph: padded text + proprio token, projections, per-block K/V.
        step_context = runtime.build_step_context(shared, shared.get("proprio"))
    graphed = None
    if cfg_scale == 1 and device.type == "cuda" and not model.__dict__.get("_serving_graph_suspended", False):
        from touchwam.models.architectures.touchwam import cuda_graph
        if cuda_graph.enabled():
            graphed = getattr(model, "_cuda_graph_step", None)
            if graphed is None:
                graphed = cuda_graph.GraphedStep(
                    lambda a, at_, t, sh, v, tt_, rtc=None: _rtc_step(model, a, at_, t, sh, v, tt_, rtc), model=model)
                model._cuda_graph_step = graphed
    rtc = (action_prefix, prefix_mask) if prefix_mask is not None else None
    first_step = True
    for (tv, ta), (tv_next, ta_next) in zip(schedule, schedule[1:]):
        if tv == tv_next and (ta == ta_next or not (with_action or with_touch)):
            continue
        vt = torch.tensor([tv], device=device, dtype=dtype)
        at = torch.tensor([ta], device=device, dtype=dtype) if with_action else None
        if prefix_mask is not None and graphed is None:
            actions = torch.where(prefix_mask, action_prefix, actions)
            at = torch.where(prefix_mask.squeeze(-1), 0.0, at)
        touch_time = ta if nt == auxiliary_steps else ta * (nt / auxiliary_steps)
        tt = torch.tensor([touch_time], device=device, dtype=dtype)
        inputs = shared if step_context is None else runtime.step_inputs(shared, step_context)
        if graphed is not None:
            # The prefix is pinned inside the step; outside, only its positions differ until the
            # post-update pin below, so the Euler update is identical to the eager loop's.
            pv, pa, pt = graphed(actions, at, touch, inputs, vt, tt, rtc=rtc, new_request=first_step)
        else:
            pv, pa, pt = _predict(model, actions, at, touch, inputs, vt, cfg_scale, cfg_merge, tt=tt)
        first_step = False
        shared["latents"] = shared["latents"] + pv * ((tv_next - tv) / nv)
        if ref is not None:
            shared["latents"][:, :, : ref.shape[2]] = ref
        if with_action:
            actions = actions + pa * ((ta_next - ta) / na)
        touch = (touch + pt * ((ta_next - ta) / auxiliary_steps)).masked_fill(~token_valid[..., None], 0)
        if inactive is not None:
            actions[..., inactive] = inactive_noise * (ta_next / na)
        if prefix_mask is not None:
            actions = torch.where(prefix_mask, action_prefix, actions)
    if decode_video:
        _assert_decode_video_supported(vb)
        video = vb.decode_video(shared["latents"], tiled=tiled)
    else:
        video = None
    actions = actions[0].float().cpu().numpy() if actions is not None else None
    normalizer = getattr(model, "normalizer", None)
    if normalizer is not None and actions is not None and unnormalize:
        actions = normalizer.unnormalize(actions)
    result = dict(
        video=video,
        actions=actions,
        generation_modality=generation_modality,
        **model.decode_tactile_generation(touch, future_valid, history),
        future_tactile_offsets=torch.arange(1, s["future_frames"] + 1).numpy() * s["future_stride"],
        tactile_fps=s["fps"] if future_tactile_times_s is None else s["future_stride"] / float(times[0]),
        tactile_prediction_kind="generated",
    )
    if return_video_latents:
        # Capture the exact sample used for these actions. Decoding happens
        # offline; no second sampler, RNG change, or decoder residency here.
        result["video_latents"] = shared["latents"].detach().to("cpu", copy=True)
        result["video_num_frames"] = int(num_frames)
    if profile:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        result["generation_seconds"] = time.perf_counter() - start
    return result
