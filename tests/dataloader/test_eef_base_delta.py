"""touchwam/data/eef_base_delta.py: base-frame relative actions, step-wise tables, group statistics."""
import json

import numpy as np
import pytest

from touchwam.data.eef_base_delta import (GRIPS, HANDS, ID6, REL_CLIP, ROT, WIDTH, XYZ, _anchored, _export_roots,
                                               apply_table, compose, finish_group, invert_table, relative, robot_type_of,
                                               rot6d, rot_matrices)


def rand_rot(rng, n):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def rows(rng, n, tool=None):
    """Absolute slot rows with random poses on both sides (optionally right-multiplied by a tool frame)."""
    out = np.full((n, WIDTH), np.nan)
    for b in (0, 34):
        r = rand_rot(rng, n)
        if tool is not None:
            r = r @ tool
        out[:, b:b + 3] = rng.normal(size=(n, 3))
        out[:, b + 3:b + 9] = rot6d(r)
        out[:, b + 9] = rng.random(n)
    return out


def test_relative_is_the_base_frame_delta_and_compose_inverts_it():
    rng = np.random.default_rng(0)
    target, anchor = rows(rng, 5), rows(rng, 1)[0]
    rel = relative(target, anchor)
    for b in (0, 34):
        np.testing.assert_allclose(rel[:, b:b + 3], target[:, b:b + 3] - anchor[b:b + 3])
        r = rot_matrices(target[:, b + 3:b + 9]) @ rot_matrices(anchor[b + 3:b + 9]).T
        np.testing.assert_allclose(rel[:, b + 3:b + 9], rot6d(r), atol=1e-12)
        np.testing.assert_allclose(rel[:, b + 9], target[:, b + 9])  # grippers stay absolute
    np.testing.assert_allclose(compose(rel, anchor)[:, :WIDTH], target, atol=1e-10)
    np.testing.assert_allclose(relative(anchor[None], anchor)[0, ROT[:6]], ID6, atol=1e-12)


def test_tool_frames_cancel_in_base_frame_deltas_but_not_in_body_frame_deltas():
    rng = np.random.default_rng(1)
    tool = rand_rot(rng, 1)[0]
    plain, anchor = rows(np.random.default_rng(2), 4), rows(np.random.default_rng(3), 1)[0]
    tooled, t_anchor = rows(np.random.default_rng(2), 4, tool), rows(np.random.default_rng(3), 1, tool)[0]
    np.testing.assert_allclose(relative(plain, anchor)[:, ROT], relative(tooled, t_anchor)[:, ROT], atol=1e-10)
    body = rot_matrices(plain[:, 3:9]).transpose(0, 2, 1) @ rot_matrices(anchor[3:9])
    body_t = rot_matrices(tooled[:, 3:9]).transpose(0, 2, 1) @ rot_matrices(t_anchor[3:9])
    assert not np.allclose(body, body_t, atol=1e-3)


def test_an_invalid_anchor_or_target_invalidates_only_that_side():
    rng = np.random.default_rng(4)
    target, anchor = rows(rng, 3), rows(rng, 1)[0]
    target[1, 36] = np.nan
    anchor[4] = np.nan
    rel = relative(target, anchor)
    assert np.isnan(rel[:, 0:9]).all() and np.isfinite(rel[:, 9]).all()
    assert np.isnan(rel[1, 34:43]).all() and np.isfinite(rel[[0, 2], 34:43]).all()


def test_tables_keep_zero_motion_at_zero_and_invert():
    t = 4
    q01, q99 = np.tile(-1.0, (t, WIDTH)), np.tile(1.0, (t, WIDTH))
    clip = np.ones(WIDTH)
    s = np.array([0.01, 0.02, 0.04, 0.08])
    q01[:, XYZ[0]], q99[:, XYZ[0]], clip[XYZ[0]] = -s, s, REL_CLIP
    q01[:, ROT[0]], q99[:, ROT[0]], clip[ROT[0]] = 1 - s, 1 + s, REL_CLIP
    q01[:, GRIPS[0]], q99[:, GRIPS[0]] = 0.0, 1.0
    x = np.zeros((t, WIDTH))
    x[:, ROT[0]] = 1.0
    x[:, GRIPS[0]] = [0.0, 0.5, 1.0, 0.25]
    x[2, XYZ[0]] = 0.02
    x[3, XYZ[0]] = 1.0  # far outside: clipped at +2
    y = apply_table(x, q01, q99, clip)
    assert y[0, XYZ[0]] == 0 and y[2, XYZ[0]] == pytest.approx(0.5) and y[3, XYZ[0]] == REL_CLIP
    np.testing.assert_allclose(y[:, ROT[0]], 0, atol=1e-12)
    np.testing.assert_allclose(y[:, GRIPS[0]], [-1, 0, 1, -0.5])
    np.testing.assert_allclose(invert_table(y, q01, q99)[:3, [XYZ[0], ROT[0], GRIPS[0]]], x[:3, [XYZ[0], ROT[0], GRIPS[0]]])
    # a shorter window reads the first rows of the table; a 1-D table (proprio) applies to every row
    assert apply_table(x[:2], q01, q99, clip).shape == (2, WIDTH)
    assert apply_table(x[:1], q01[0], q99[0], clip).shape == (1, WIDTH)


def test_group_statistics_are_centred_step_wise_and_report_clipping():
    rng = np.random.default_rng(5)
    m, t = 4000, 3
    dp = rng.normal(size=(m, t, 6)) * (np.arange(1, t + 1)[None, :, None] * 0.01)
    dp[:, :, 3:] = np.nan  # a one-armed robot
    dev = np.abs(rng.normal(size=(m, t, 2))) * 0.01
    dev[:, :, 1] = np.nan
    dp[:20, 2, 0] = 1.0  # 0.5 % outliers beyond twice the scale (q99 itself unaffected)
    state = np.full((1000, WIDTH), np.nan)
    state[:, XYZ[:3]] = rng.normal(size=(1000, 3))
    state[:, GRIPS[0]] = rng.random(1000) * 0.6  # never fully open: still 2x - 1, not stretched
    state[:, HANDS[0]] = 0.3  # constant joint: degenerate, kept finite
    action = state.copy()
    g = finish_group(dp, dev, state, action, t)
    a_q01, a_q99 = np.asarray(g["action"]["q01"]), np.asarray(g["action"]["q99"])
    assert a_q01.shape == (t, WIDTH)
    np.testing.assert_allclose(a_q01[:, XYZ[:3]], -a_q99[:, XYZ[:3]])
    assert (np.diff(a_q99[:, XYZ[1]]) > 0).all()  # scale grows with the step
    np.testing.assert_allclose(a_q99[:, ROT[0]] + a_q01[:, ROT[0]], 2 * ID6[0])
    assert (a_q01[:, GRIPS] == 0).all() and (a_q99[:, GRIPS] == 1).all()
    assert g["state"]["q01"][GRIPS[0]] == 0 and g["state"]["q99"][GRIPS[0]] == 1
    assert g["state"]["q01"][ROT[0]] == -1 and g["state"]["q99"][ROT[0]] == 1
    assert HANDS[0] in g["degenerate_dims"]["state"]
    assert g["action"]["clip"][XYZ[0]] == REL_CLIP
    assert any(f["step"] == 2 and f["dim"] == "left_x" for f in g["clipped_over_threshold"])
    assert g["clip_fraction"]["dp"][0][3] == 0  # dims without data report nothing
    assert a_q99[0, XYZ[3]] == 1.0  # and keep an identity scale (never valid)


def test_anchored_samples_stop_at_the_span_end():
    rng = np.random.default_rng(6)
    n, t = 10, 4
    S = rows(rng, n)
    A = np.roll(S, -1, axis=0)  # action = next pose
    dp, dev = _anchored(S.astype(np.float32), A.astype(np.float32), np.array([0, 6]), np.array([8, 8]), t)
    assert np.isfinite(dp[0]).all() and np.isfinite(dp[1, :3]).all() and np.isnan(dp[1, 3]).all()
    np.testing.assert_allclose(dp[0, 2, :3], S[3, 0:3] - S[0, 0:3], atol=1e-5)


def test_robot_type_of_takes_the_longest_export_root(tmp_path):
    (tmp_path / "EXPORT.json").write_text(json.dumps({"roots": [
        {"root": ".", "robot_type": "default"}, {"root": "basic_tasks/franka", "robot_type": "Franka"},
        {"root": "basic_tasks/franka_x", "robot_type": "Other"}]}))
    _export_roots.cache_clear()
    assert robot_type_of(tmp_path, "basic_tasks/franka/pick") == "Franka"
    assert robot_type_of(tmp_path, "basic_tasks/franka_x/pick") == "Other"
    assert robot_type_of(tmp_path, "articulation/genie1") == "default"


def test_a_window_of_num_frames_rows_gives_num_frames_minus_one_steps():
    from touchwam.data.eef_base_delta import EefBaseDeltaDataset

    rng = np.random.default_rng(7)
    n, steps = 33, 32
    absolute = rows(rng, n)
    r = EefBaseDeltaDataset.__new__(EefBaseDeltaDataset)
    r._has_action, r._num_frames = True, n
    r._raw_slots = lambda win, stream, k: absolute[:k]
    q01, q99 = np.tile(-1.0, (steps, WIDTH)), np.tile(1.0, (steps, WIDTH))
    r._tables = {"action": (q01, q99, np.full(WIDTH, REL_CLIP))}
    out = r._action_20d(list(range(n)))
    assert out.shape == (steps, WIDTH)
    np.testing.assert_allclose(out[:, XYZ[:3]], np.clip(absolute[:steps, :3] - absolute[0, :3], -REL_CLIP, REL_CLIP), atol=1e-5)
    assert r._action_20d(list(range(5))).shape == (5, WIDTH)  # a tail window keeps its rows (masked later)


def test_video_root_serves_v3_and_v2_buckets_and_falls_back_per_bucket(tmp_path):
    """A re-encoded tree mirrors the source paths: file-per-chunk for LeRobot v3, file-per-episode for v2.1;
    a bucket the tree does not hold keeps its own videos."""
    from pathlib import Path

    from touchwam.data.eef_base_delta import EefBaseDeltaDataset

    tree = tmp_path / "tree"
    (tree / "held_v3/videos").mkdir(parents=True)
    (tree / "held_v2/videos").mkdir(parents=True)
    v3 = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    v2 = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"

    def reader(bucket, video, data, root=tree):
        r = object.__new__(EefBaseDeltaDataset)
        r._snap_video_root, r._snap_bucket, r._dataset_dir = root, bucket, Path("/raw") / bucket
        r._video_path_template, r._data_path_template = video, data
        return r
    v3_data, v2_data = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    assert reader("held_v3", v3, v3_data)._video_file_path("cam", 1, 2) == tree / "held_v3/videos/cam/chunk-001/file-002.mp4"
    assert reader("held_v2", v2, v2_data)._video_file_path("cam", 1, 1234) == tree / "held_v2/videos/chunk-001/cam/episode_001234.mp4"
    assert reader("other_v3", v3, v3_data)._video_file_path("cam", 1, 2) == Path("/raw/other_v3/videos/cam/chunk-001/file-002.mp4")
    assert reader("other_v2", v2, v2_data)._video_file_path("cam", 1, 1234) == Path("/raw/other_v2/videos/chunk-001/cam/episode_001234.mp4")
    # Without a tree both layouts read their own videos.
    assert reader("held_v2", v2, v2_data, root=None)._video_file_path("cam", 0, 7) == Path("/raw/held_v2/videos/chunk-000/cam/episode_000007.mp4")
    assert reader("held_v3", v3, v3_data, root=None)._video_file_path("cam", 0, 7) == Path("/raw/held_v3/videos/cam/chunk-000/file-007.mp4")

