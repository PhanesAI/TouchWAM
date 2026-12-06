"""Recording must preserve actions, tensor values, identity and future timing."""
import json
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pytest
import torch
from PIL import Image

from touchwam.serving.prediction_recording import PredictionRecorder, pack_latents, unpack_latents
from touchwam.serving.prediction_visualization import aligned_touch, render_recording
from tests.test_touchwam_generation_modalities import model, history

NAMES = [f"{side}.{finger}.tip" for side in ("right", "left")
         for finger in ("thumb", "index", "middle", "ring", "pinky")]
CKPT = dict(filename="checkpoint_step_6000.safetensors", sha256="a"*64)


def obs(step):
    return dict(prediction_context=dict(group="evaluation", task="26_test", episode=1,
                                       attempt="attempt_01", control_step=step, timestamp_s=step/20),
                prompt="Test fixture", image=Image.fromarray(np.full((384, 320, 3), step, np.uint8)),
                tactile_maps=np.full((4, 10, 1, 32, 32), step/100, np.float32),
                tactile_valid=np.ones((4, 10), bool), tactile_region_ids=np.arange(10),
                tactile_codec="tactile_intensity_v1")


def prediction():
    return dict(video_latents=torch.arange(1*48*3*24*20).reshape(1,48,3,24,20).to(torch.bfloat16),
                video_num_frames=9, actions=np.arange(32*58, dtype=np.float32).reshape(32,58),
                future_tactile_maps=np.full((8,10,1,32,32), .125, np.float32),
                future_tactile_valid=np.ones((8,10), bool), future_tactile_offsets=np.arange(2,17,2),
                tactile_region_ids=np.arange(10), tactile_spatial_valid=np.ones((10,1,32,32), bool),
                tactile_history_available=np.ones(10, bool), tactile_region_names=NAMES,
                tactile_prediction_kind="generated", tactile_codec="tactile_intensity_v1")


def recorder(tmp_path):
    return PredictionRecorder(tmp_path, checkpoint=CKPT, region_names=NAMES, queue_size=1)


def test_capture_preserves_sampler_actions_and_rng_bitwise(model):
    kwargs = dict(history(), proprio=torch.zeros(1, 7), action_num_frames=5, decode_video=False)
    schedule = [(1000,1000), (500,500), (0,0)]
    with patch.object(model.video_backbone, "decode_video", side_effect=AssertionError("online decode")):
        initial = torch.random.get_rng_state().clone()
        baseline = model.generate(schedule, "pick", **kwargs)
        state = torch.random.get_rng_state().clone()
        torch.random.set_rng_state(initial)
        captured = model.generate(schedule, "pick", **kwargs, return_video_latents=True)
        torch.testing.assert_close(torch.random.get_rng_state(), state, rtol=0, atol=0)
    np.testing.assert_array_equal(baseline["actions"], captured["actions"])
    np.testing.assert_array_equal(baseline["future_tactile_maps"], captured["future_tactile_maps"])
    assert "video_latents" not in baseline
    assert captured["video_latents"].device.type == "cpu"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_latents_are_saved_losslessly(dtype):
    value = torch.randn(1,48,3,24,20).to(dtype)
    array, name = pack_latents(value)
    restored = unpack_latents(array, name)
    torch.testing.assert_close(value, restored, rtol=0, atol=0)


def test_capture_is_immutable_bounded_and_sealed(tmp_path):
    rec = recorder(tmp_path)
    p = prediction()
    original = p["actions"].copy()
    for step in range(34):
        observation = obs(step)
        rec.observe(observation)
        if step == 0:
            rec.prediction(observation, p)
            p["actions"][:] = -100
        observation["tactile_maps"][:] = -100
    stats = rec.flush()
    rec.close()
    assert stats["observations"] == 17 and stats["predictions"] == 1
    assert not list(tmp_path.rglob("*.partial.h5"))
    with h5py.File(next(tmp_path.rglob("records.h5")), "r") as saved:
        assert saved.attrs["sealed"]
        meta = json.loads(saved.attrs["metadata"])
        assert meta["checkpoint"] == CKPT
        np.testing.assert_array_equal(saved["predictions/000000/actions"], original)
        np.testing.assert_array_equal(saved["predictions/000000/future_tactile_offsets"], np.arange(2,17,2))
        np.testing.assert_allclose(saved["observations/000032/tactile_maps"], .32)


@pytest.mark.parametrize("field,value", [("task","../escape"), ("episode", True),
                                         ("control_step", -1), ("timestamp_s",float("nan"))])
def test_reject_bad_context_before_capture(tmp_path, field, value):
    rec = recorder(tmp_path)
    observation = obs(0)
    observation["prediction_context"][field] = value
    with pytest.raises(ValueError): rec.observe(observation)
    rec.close()
    assert not list(tmp_path.rglob("records.h5"))


def test_existing_capture_is_not_overwritten(tmp_path):
    rec = recorder(tmp_path)
    rec.observe(obs(0)); rec.flush()
    with pytest.raises(RuntimeError, match="overwrite"):
        rec.observe(obs(0))
        rec.flush()
    rec.closed = True
    rec.thread.join(2)


def test_region_alignment_and_missing_reference():
    actual = dict(ids=np.array([9,2]), maps=np.stack([np.full((1,32,32),.9), np.full((1,32,32),.2)]),
                  valid=np.array([True,True]))
    values, valid = aligned_touch(actual, [2,5,9])
    np.testing.assert_allclose(values[:,0,0,0], [.2,0,.9])
    assert valid.tolist() == [True,False,True]
    assert aligned_touch(None, [2]) == (None,None)


@pytest.mark.parametrize("fps,names", [(20,NAMES), (30,["right.gripper.jaw_a.surface", "right.gripper.jaw_b.surface"])])
def test_render_time_alignment_and_missing_future(tmp_path, monkeypatch, fps, names):
    import touchwam.serving.prediction_visualization as visual
    stride = 1 if fps == 30 else 2
    rec = PredictionRecorder(tmp_path, checkpoint=CKPT, region_names=names, fps=fps,
                             observation_stride=stride)
    for step in range(18):
        observed = obs(step)
        observed["prediction_context"]["timestamp_s"] = step/fps
        for key in ("tactile_maps", "tactile_valid"):
            observed[key] = observed[key][:,:len(names)]
        observed["tactile_region_ids"] = np.arange(len(names))
        rec.observe(observed)
        if step == 0:
            pred = prediction()
            for key in ("future_tactile_maps", "future_tactile_valid"):
                pred[key] = pred[key][:,:len(names)]
            for key in ("tactile_region_ids", "tactile_spatial_valid", "tactile_history_available"):
                pred[key] = pred[key][:len(names)]
            pred["tactile_region_names"] = names
            if fps == 30:
                pred["future_tactile_offsets"] = np.arange(3,25,3)
            rec.prediction(observed, pred)
    rec.close()
    calls=[]
    original = visual.render_frame
    def checked(meta, pred, video, current, actual_rgb, actual_touch, **kw):
        offset = kw["offset"]
        calls.append(offset)
        ti = np.searchsorted(pred["future_tactile_offsets"], offset, side="right")-1
        touch_step = int(pred["future_tactile_offsets"][ti]) if ti >= 0 else None
        if touch_step is None or touch_step >= 18:
            assert actual_touch is None
        else:
            np.testing.assert_allclose(actual_touch["maps"], touch_step/100)
        if offset == 2:
            np.testing.assert_allclose(actual_rgb["maps"], 0)
            if fps == 20:
                np.testing.assert_allclose(actual_touch["maps"], .02)
        return original(meta,pred,video,current,actual_rgb,actual_touch,**kw)
    monkeypatch.setattr(visual,"render_frame",checked)
    class FixtureDecoder:
        def verify(self, meta): assert meta["checkpoint"] == CKPT
        def __call__(self,array,dtype):
            return [np.full((384,320,3), i*20, np.uint8) for i in range(9)]
    report=render_recording(next(tmp_path.rglob("records.h5")),FixtureDecoder())
    assert calls == list(range(0,33,stride))
    assert report["frames"] == len(calls) and Path(report["video"]).stat().st_size > 0
    assert (Path(report["video"]).parent/"preview.jpg").exists()
