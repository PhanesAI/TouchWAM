"""decode_video_frames indexes frames by decode order even when the first pts is not zero.

RW-RL G2 videos start at pts = 1.98 frames; indexing by round(pts / pts_per_frame)
returned frame k-2 for a request of frame k (and fell back to sequential decode only
near the file start), shifting video against actions by two frames.
"""
import fractions

import numpy as np
import pytest

av = pytest.importorskip("av")

from touchwam.data.utils import video_io  # noqa: E402

N = 60


def _clip(path, start_offset_frames):
    out = av.open(str(path), "w", format="mp4")
    st = out.add_stream("libx264", rate=fractions.Fraction(30))
    st.width, st.height, st.pix_fmt = 64, 48, "yuv420p"
    st.codec_context.time_base = fractions.Fraction(1, 30)
    st.options = {"g": "8", "bf": "0", "crf": "0", "preset": "ultrafast"}
    for n in range(N):
        img = np.full((48, 64, 3), 4 * n, np.uint8)
        fr = av.VideoFrame.from_ndarray(img, format="rgb24")
        fr.pts, fr.time_base = n + start_offset_frames, fractions.Fraction(1, 30)
        for p in st.encode(fr):
            out.mux(p)
    for p in st.encode():
        out.mux(p)
    out.close()
    return str(path)


@pytest.mark.parametrize("offset", [0, 2])
@pytest.mark.parametrize("indices", [[0, 4, 8], [1, 2], [20, 24, 28, 32], [N - 3, N - 1]])
def test_frame_index_is_decode_order(tmp_path, offset, indices):
    path = _clip(tmp_path / f"o{offset}.mp4", offset)
    with av.open(path) as c:
        assert (c.streams.video[0].start_time or 0) > 0 if offset else True
    frames = video_io.decode_video_frames(path, indices, 48, 64)
    got = [int(round(np.asarray(f, np.float32).mean() / 4)) for f in frames]
    assert got == indices
