# Canonical Tactile Regions (`touchwam_regions_67_v3`)

TouchWAM maps every tactile sensor onto a frozen vocabulary of **67 anatomical regions** aligned with the **80-D unified action space** (24 anatomical hand slots + gripper + base-frame arm pose per side).

- **Authoritative definition**: [`touchwam/tactile/registry.py`](../../touchwam/tactile/registry.py)
- **Frozen JSON registry**: [`region_registry_v3.json`](region_registry_v3.json)
- **One map per region**: each canonical region carries at most one tactile observation per sample. Multiple native taxel pads covering the same region are composed into a single map by the dataset layout adapter before entering the model.

<p align="center">
  <img src="../../assets/repo_images/hand_slots.png" alt="Unified 24 anatomical hand slots and tactile regions" width="95%">
</p>

## Ordering & Action Correspondence

Region IDs follow the exact ordering of the 80-D unified action vector:

1. **Left side before right side** (matching left-arm block dims `0–33` and right-arm block dims `34–67`).
2. **Fingers from thumb to little finger**, matching the 24 hand slots per hand.
3. **Proximal to distal along each finger** (`base`, `proximal`, `middle`, `tip`; thumb uses `base_thenar`, `proximal`, `tip`), matching CMC/MCP through DIP.

| ID Range | Regions |
|---|---|
| `0–18` / `29–47` | Left / right five fingers (base to tip) |
| `19–24` / `48–53` | Left / right whole palm and 5 palm sub-regions (`thenar`, `hypothenar`, `central`, `distal`, `proximal`) |
| `25–28` / `54–57` | Left / right `hand.dorsal`, `hand.other`, `wrist`, `forearm` |
| `58–60` / `61–63` | Left / right gripper (`jaw_a.surface`, `jaw_b.surface`, `base`) |
| `64–66` | Generic contact surfaces (`generic.surface`, `generic.tool`, `generic.body`) |

Each region also records the action dimensions that actuate it (`touchwam.tactile.registry.action_dims`):

| Tactile Region | Coupled Action Slots |
|---|---|
| Fingertip (`*.tip`) | DIP (IP for thumb) |
| Middle phalanx (`*.middle`) | PIP |
| Proximal phalanx (`*.proximal`) | MCP flexion/extension & abduction/adduction |
| Thumb base (`*.thumb.base_thenar`) | Thumb CMC FE & AA |
| Pinky base / `palm.hypothenar` | Pinky CMC |
| `*.wrist` | Wrist FE & AA |
| Gripper jaws & base | Corresponding arm gripper slot (`9` left / `43` right) |

Because the frozen unified tactile encoder (`touchwam/tactile_encoder/`) derives region embeddings from canonical region names and the anatomical hand-distance graph rather than raw integer indices, its representations are invariant to registry ordering.

## Single-Arm & Multi-Sensor Mapping Rules

- **Single-arm grippers** map canonically to the right-side gripper regions (`right.gripper.jaw_a.surface`, `right.gripper.jaw_b.surface`, `right.gripper.base`), matching single-arm action slots.
- **Duplicate region IDs** within a sample are rejected by layouts, collators, and model forward passes.
- **Multi-sensor composition**: when multiple native pads share one canonical region, declare a `touchwam_region_layout_v2` JSON layout with explicit `tiles` (see [`configs/tactile_layouts/`](../../configs/tactile_layouts/)) and compose them via [`touchwam/tactile/layout.py`](../../touchwam/tactile/layout.py):

```python
from touchwam.tactile.layout import SurfaceLayout

layout = SurfaceLayout.load("configs/tactile_layouts/single_arm_composed_deform_example.json")
frame = layout.compose(packets_by_native_key, observed=observed_by_key, dtype="uint8")
# Returns frame["maps"][region], frame["valid"][region], and frame["spatial_valid"][region]
```

## Example Layouts

- [`configs/tactile_layouts/sharpa_ten_fingertips.json`](../../configs/tactile_layouts/sharpa_ten_fingertips.json): 10 fingertip deformation regions
- [`configs/tactile_layouts/univtac_isaac51_gripper.json`](../../configs/tactile_layouts/univtac_isaac51_gripper.json): dual-jaw optical RGB gripper regions
- [`configs/tactile_layouts/dual_gripper_deform_example.json`](../../configs/tactile_layouts/dual_gripper_deform_example.json): bimanual 4-jaw gripper example
