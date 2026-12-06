"""The phase-2 single-arm EEF representation for UniVTAC training and rollout."""

import numpy as np

from touchwam.data import eef_base_delta as phase2


CHUNK_STEPS = 32
ACTION_MAP = ("0-9",)


def _slots(eef):
    """Place the single arm in the first pose/gripper slots of the phase-2 table."""
    eef = np.asarray(eef)
    if eef.shape[-1] != 10:
        raise ValueError(f"Expected a UniVTAC EEF10, got shape {eef.shape}")
    slots = np.full((*eef.shape[:-1], phase2.WIDTH), np.nan, np.float32)
    slots[..., :10] = eef
    # Franka FK and IK encode -1 closed / +1 open. Phase-2 tables use open fraction.
    slots[..., 9] = (eef[..., 9] + 1.0) * 0.5
    return slots


def fit_phase2_stats(train_states, train_actions):
    """Fit step-wise quantiles on real transitions, with no anchors crossing episodes."""
    dp, rotation_dev, states, actions = [], [], [], []
    for state, action in zip(train_states, train_actions, strict=True):
        state, action = _slots(state), _slots(action)
        if len(action) != len(state) - 1 or not len(action):
            raise ValueError("Expected one next-state target per episode transition")
        rows = np.arange(len(action))
        shifts, deviations = phase2._anchored(
            state, action, rows, np.full_like(rows, len(action) - 1), CHUNK_STEPS,
        )
        dp.append(shifts)
        rotation_dev.append(deviations)
        states.append(state)
        actions.append(action)
    group = phase2.finish_group(
        np.concatenate(dp), np.concatenate(rotation_dev), np.concatenate(states),
        np.concatenate(actions), CHUNK_STEPS,
    )
    return {
        key: {field: np.asarray(value, np.float32)[..., :10] for field, value in group[stream].items()}
        for key, stream in ((phase2.ACTION_MODE, "action"), (phase2.ACTION_MODE + "_state", "state"))
    }


def compose_actions(relative_eef, anchor_eef):
    """Restore each physical relative target to the absolute FK/IK frame of its chunk."""
    delta = np.asarray(relative_eef)
    rows = np.atleast_2d(delta)
    absolute = phase2.compose(_slots(rows), _slots(anchor_eef).reshape(phase2.WIDTH))
    absolute[:, 9] = delta[..., 9]  # target opening is already absolute in FK/IK units
    return absolute[:, :10].astype(np.float32).reshape(delta.shape)


class Phase2ActionTransform:
    """Normalize FK EEF10 and restore predicted local action chunks in FK/IK units."""

    def __init__(self, payload):
        def table(name, shape):
            block = payload[name]
            lo, hi, clip = (np.asarray(block[key], np.float64) for key in ("q01", "q99", "clip"))
            if (lo.shape != shape or hi.shape != shape or clip.shape != (10,)
                    or not all(np.isfinite(x).all() for x in (lo, hi, clip))
                    or np.any(hi <= lo) or np.any(clip <= 0)):
                raise ValueError(f"Invalid UniVTAC phase-2 quantile table {name}")
            return lo, hi, clip

        self.action = table(phase2.ACTION_MODE, (CHUNK_STEPS, 10))
        self.state = table(phase2.ACTION_MODE + "_state", (10,))

    def normalize(self, eef):
        """Absolute measured FK10 -> normalized proprio10."""
        return phase2.apply_table(_slots(eef)[..., :10], *self.state).astype(np.float32)

    def normalize_actions(self, target_eef, anchor_eef):
        raw = phase2.relative(_slots(target_eef), _slots(anchor_eef).reshape(phase2.WIDTH))
        return phase2.apply_table(raw[:, :10], *self.action).astype(np.float32)

    def unnormalize(self, normalized):
        """Inverse the step table on a chunk starting at horizon step one, before composition."""
        inputs = np.asarray(normalized)
        rows = np.atleast_2d(inputs)
        if rows.ndim != 2 or rows.shape[1] != 10 or len(rows) > CHUNK_STEPS:
            raise ValueError(f"Expected a phase-2 action chunk of at most {CHUNK_STEPS} EEF10 steps")
        raw = phase2.invert_table(rows, *self.action[:2])
        raw[:, 9] = raw[:, 9] * 2.0 - 1.0
        return raw.astype(np.float32).reshape(inputs.shape)

    def decode_actions(self, normalized, anchor_eef):
        return compose_actions(self.unnormalize(normalized), anchor_eef)
