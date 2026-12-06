"""The order of the region registry does not reach the tactile encoder: it reads a region by its name."""

import torch

import touchwam.tactile_encoder.topology as topology
from touchwam.tactile.registry import REGION_NAMES
from touchwam.tactile_encoder.model import IMAGE_SIZE, UnifiedTactileEncoder

SETTINGS = dict(width=32, heads=4, local_depth=1, global_depth=1, out_width=12)

NAMES = ["left.thumb.tip", "left.index.middle", "right.index.tip", "right.palm.central", "right.pinky.base"]


def encode(order, weights=None):
    """Encode one fixed clip with the registry in ``order``, the regions given by their ids in that order."""
    saved = topology.REGION_NAMES
    topology.REGION_NAMES = order                       # what the encoder's address table and distance graph read
    try:
        encoder = UnifiedTactileEncoder(**SETTINGS)
    finally:
        topology.REGION_NAMES = saved
    if weights is not None:
        encoder.load_state_dict(weights)
    encoder.eval()
    generator = torch.Generator().manual_seed(3)
    b, t, n = 1, 3, len(NAMES)
    maps = torch.rand(b, t, n, 1, IMAGE_SIZE, IMAGE_SIZE, generator=generator)
    visible = torch.ones(b, t, n, dtype=torch.bool)
    spatial = torch.ones(b, n, 1, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.bool)
    regions = torch.tensor([[list(order).index(x) for x in NAMES]])
    sensors = torch.zeros(b, n, dtype=torch.long)
    times = torch.tensor([[0.0, 1 / 30, 2 / 30]])
    with torch.no_grad():
        return encoder, encoder("gray", maps, visible, spatial, regions, sensors, times)


def test_encoder_outputs_do_not_depend_on_the_registry_order():
    torch.manual_seed(0)
    reordered, before = encode(tuple(reversed(REGION_NAMES)))
    assert not any(v.dim() and v.shape[0] == 67 for v in reordered.state_dict().values())
    _, after = encode(REGION_NAMES, reordered.state_dict())
    assert tuple(topology.REGION_NAMES) == REGION_NAMES
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert torch.equal(topology.address_table()[[REGION_NAMES.index(x) for x in NAMES]],
                       torch.tensor([topology.address(x) for x in NAMES]))
