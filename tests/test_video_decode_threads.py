"""training.video_decode_threads changes the decoder's thread count, never the decoded frames."""
import numpy as np
import pytest

av = pytest.importorskip("av")

from touchwam.data.utils import video_io  # noqa: E402


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.mp4"
    rng = np.random.default_rng(0)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for _ in range(40):
            frame = av.VideoFrame.from_ndarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return str(path)


def test_frames_do_not_depend_on_decode_threads(clip):
    indices = [3, 7, 11, 30]
    try:
        video_io.set_decode_threads(None)
        reference = video_io.decode_video_frames(clip, indices, 48, 64)
        for threads in (1, 4):
            video_io.set_decode_threads(threads)
            for a, b in zip(video_io.decode_video_frames(clip, indices, 48, 64), reference):
                assert np.array_equal(np.asarray(a), np.asarray(b))
    finally:
        video_io.set_decode_threads(None)


@pytest.mark.parametrize("bad", [0, -1, 1.5, "1"])
def test_rejects_invalid_thread_count(bad):
    with pytest.raises(ValueError):
        video_io.set_decode_threads(bad)
