# TouchWAM Benchmark Evaluation Guide

TouchWAM includes closed-loop evaluation adapters for four dexterous manipulation suites, plus a reusable WebSocket client (`benchmarks/utils/`) for custom robots or simulators.

## Bundled Benchmarks

| Benchmark | Simulator | Transport | Modality | Released Checkpoint | Guide |
|---|---|---|---|---|---|
| **Bench2Dex** | Isaac Sim | WebSocket (`scripts/deploy.py`) | Vision + Action + Tactile | None (fine-tune first) | [benchmarks/bench2dex/README.md](bench2dex/README.md) |
| **DexJoCo** | MuJoCo | WebSocket (`scripts/deploy.py`) | Vision + Action (+ DJ-TFA-2.0 Tactile) | `PHANES-AI/TouchWAM-DexJoCo-VA` (video-action) | [benchmarks/dexjoco/README.md](dexjoco/README.md) |
| **UniVTAC** | Isaac Lab / TacEx | In-process | Vision + Action + Dual RGB Tactile | `PHANES-AI/TouchWAM-UniVTAC` (one subdirectory per task) | [benchmarks/univtac/README.md](univtac/README.md) |
| **HandsOn** | Isaac Sim / Isaac Lab | HTTP (`handson-eval-v1`) | Vision + Action | `PHANES-AI/TouchWAM-HandsOn` | [benchmarks/handson/README.md](handson/README.md) |

## Custom WebSocket Client Integration

For new robots or simulators connecting to `touchwam-serve` / `scripts/deploy.py`, use the wire constants in [`benchmarks/utils/transport.py`](utils/transport.py) and client helper in [`benchmarks/utils/client.py`](utils/client.py).

- **Observation (`Client -> Server`)**: up to three lossless base64 PNG views (`head_camera` required; `left_wrist_camera` / `right_wrist_camera` optional, black-filled when missing), verbatim task `prompt`, and the raw proprioceptive `state` in the robot's own layout, before mapping to the 80-D unified vector.
- **Action (`Server -> Client`)**: denormalized physical action chunk step (`{"type": "action", "action": [...], "step": int, "latency_ms": float, "action_space": ...}`). With `"action_space": "chunk_relative"` (for example DexJoCo relative EEF or UniVTAC `eef_base_delta` checkpoints) the client composes the action with the state the chunk was generated from.
- **Episode reset**: always send `client.reset()` (`{"type": "reset"}`) before each episode to clear cached action chunks and executor state.

**Finding the state layout.** The raw state width is the number of indices in `dataloader.unify_state_map` of the checkpoint's `config.yaml` (for example, 50 for DexJoCo: `[0-8, 10-12, 14-26, 34-42, 44-46, 48-60]`). When the server runs the checkpoint through an action contract, `client.ping()` returns its summary under `"action_contract"` (otherwise `null`), including `state_raw_dim`, `action_raw_dim`, `representation` and the per-group `raw_indices`. Requests to such a server must declare `protocol_version=2` and the `contract_sha`; the server then returns absolute actions (see [`benchmarks/bench2dex/policy.py`](bench2dex/policy.py)).

Run from the repository root (needs only `numpy`, `Pillow` and `websockets`):

```python
import numpy as np
from benchmarks.utils import WSPolicyClient, build_payload, encode_numpy_b64

STATE_DIM = 50  # raw state width of the served checkpoint (50 for TouchWAM-DexJoCo-VA)

with WSPolicyClient("ws://127.0.0.1:8848", timeout=300.0) as client:
    contract = client.ping().get("action_contract")
    client.reset()
    head = np.zeros((480, 640, 3), dtype=np.uint8)         # HxWx3 RGB uint8 camera frame
    current_state = np.zeros(STATE_DIM, dtype=np.float32)  # replace with real proprioception
    payload = build_payload(
        head=encode_numpy_b64(head),
        prompt="pick up the red bottle",
        state=current_state.tolist(),
    )
    if contract is not None:
        payload.update(protocol_version=2, contract_sha=contract["contract_sha"])
    reply = client.predict(payload)
    print(reply["action"], reply.get("action_space"))
```

Use `encode_path_b64("/path/to/frame.png")` to send image files instead of arrays.

For launching and accelerating the policy server (`bf16`, `fp8_dynamic`, `fp8_static`), see [Serving & Acceleration](../README.md#serving--acceleration).
