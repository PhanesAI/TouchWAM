"""training.tactile_max_grad_norm: the tactile streams are clipped to their own budget."""

import pytest
import torch

from touchwam.training.utils.modality_optimizer import ModalityAwareAdamW, install_tactile_grad_clip


class FakeZero:
    """The parts of DeepSpeed's ZeRO-1/2 optimizer the clip uses, with its step order."""

    def __init__(self, grads, streams):
        self.averaged_gradients = {i: [g.clone()] for i, g in enumerate(grads)}
        self.params_in_partition = {i: [torch.zeros_like(g)] for i, g in enumerate(grads)}
        self.loss_scale, self.cpu_offload = 1.0, False
        self.optimizer = type("Base", (), {})()
        self.optimizer.param_groups = [{"touchwam_stream": s} for s in streams]
        self.global_norm = None

    def get_grad_norm_direct(self, gradients, params):
        if not gradients:
            return torch.tensor(0.0)
        n = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.double()) for g in gradients])).float()
        return torch.where(torch.isfinite(n), n, torch.tensor(-1.0))

    def step(self):  # DeepSpeed: global norm over all groups first, then clip and update
        self.global_norm = float(torch.linalg.vector_norm(torch.stack(
            [torch.linalg.vector_norm(g[0]) for g in self.averaged_gradients.values()])))


def _norm(t):
    return float(torch.linalg.vector_norm(t))


def test_zero_tactile_spike_is_clipped_before_the_global_norm():
    video, tactile = torch.full((100,), 0.05), torch.full((10,), 30.0)  # norms 0.5 and ~94.9
    zero = FakeZero([video, tactile], ["video", "tactile"])
    clip = install_tactile_grad_clip(zero, 0.3)
    zero.step()
    assert torch.equal(zero.averaged_gradients[0][0], video)  # backbone untouched
    assert _norm(zero.averaged_gradients[1][0]) == pytest.approx(0.3, rel=1e-4)
    assert float(clip.last_norm) == pytest.approx(_norm(tactile), rel=1e-5)  # logged before the clip
    # The engine's global clip (max 1.0) now sees ~0.58, so the video update is no longer shrunk ~190x.
    assert zero.global_norm == pytest.approx((0.5**2 + 0.3**2) ** 0.5, rel=1e-4)


def test_zero_small_gradients_are_unchanged():
    tactile = torch.full((10,), 0.01)
    zero = FakeZero([torch.ones(4), tactile], ["action", "tactile"])
    install_tactile_grad_clip(zero, 0.3)
    zero.step()
    assert torch.equal(zero.averaged_gradients[1][0], tactile)


def test_zero_several_tactile_groups_share_one_budget():
    zero = FakeZero([torch.full((4,), 3.0), torch.full((4,), 4.0), torch.ones(4)],
                    ["tactile", "tactile_observation_image:a", "video"])
    install_tactile_grad_clip(zero, 1.0)
    zero.step()
    joint = (_norm(zero.averaged_gradients[0][0]) ** 2 + _norm(zero.averaged_gradients[1][0]) ** 2) ** 0.5
    assert joint == pytest.approx(1.0, rel=1e-4)
    assert _norm(zero.averaged_gradients[0][0]) / _norm(zero.averaged_gradients[1][0]) == pytest.approx(0.75)


def test_zero_non_finite_norm_is_left_to_the_engine():
    bad = torch.tensor([float("inf"), 1.0])
    zero = FakeZero([torch.ones(2), bad], ["video", "tactile"])
    install_tactile_grad_clip(zero, 0.3)
    zero.step()
    assert torch.equal(zero.averaged_gradients[1][0], bad)


def test_plain_optimizer_path():
    torch.manual_seed(0)
    v, t = torch.nn.Parameter(torch.zeros(3)), torch.nn.Parameter(torch.zeros(5))
    opt = ModalityAwareAdamW([{"params": [v], "touchwam_stream": "video", "touchwam_active_in_window": True},
                              {"params": [t], "touchwam_stream": "tactile", "touchwam_active_in_window": True}], lr=0.0)
    v.grad, t.grad = torch.full((3,), 2.0), torch.full((5,), 10.0)
    clip = install_tactile_grad_clip(opt, 0.5)
    opt.step()
    assert torch.equal(v.grad, torch.full((3,), 2.0))
    assert _norm(t.grad) == pytest.approx(0.5, rel=1e-4)
    assert float(clip.last_norm) == pytest.approx(_norm(torch.full((5,), 10.0)), rel=1e-5)


def test_requires_a_tactile_group_and_positive_budget():
    zero = FakeZero([torch.ones(2)], ["video"])
    with pytest.raises(ValueError):
        install_tactile_grad_clip(zero, 0.3)
    with pytest.raises(ValueError):
        install_tactile_grad_clip(FakeZero([torch.ones(2)], ["tactile"]), 0.0)
