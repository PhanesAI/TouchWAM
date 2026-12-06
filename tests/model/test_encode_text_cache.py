import torch

from touchwam.third_party.wan.encode import load_cached_text


def test_load_cached_text_longest_restores_zero_padding():
    rows = [torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
            torch.arange(20, dtype=torch.bfloat16).reshape(5, 4)]
    context, lengths = load_cached_text(rows, [3, 5], device="cpu", padding="longest")
    assert tuple(context.shape) == (2, 5, 4)
    assert lengths.tolist() == [3, 5]
    assert torch.equal(context[0, :3], rows[0])
    assert torch.count_nonzero(context[0, 3:]) == 0


def test_load_cached_text_max_length_uses_requested_shape():
    row = torch.ones(2, 3, dtype=torch.bfloat16)
    context, lengths = load_cached_text([row], [2], device="cpu", padding="max_length", max_length=7)
    assert tuple(context.shape) == (1, 7, 3)
    assert lengths.tolist() == [2]
    assert torch.equal(context[0, :2], row)
    assert torch.count_nonzero(context[0, 2:]) == 0
