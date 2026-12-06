# Adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio, Apache-2.0), which
# implements Wan2.2 (https://github.com/Wan-Video/Wan2.2, Copyright 2024-2025 The Alibaba Wan Team
# Authors, Apache-2.0). Modified by the TouchWAM contributors; see license/NOTICE.
def WanVideoVAEStateDictConverter(state_dict):
    state_dict_ = {}
    if "model_state" in state_dict:
        state_dict = state_dict["model_state"]
    for name in state_dict:
        state_dict_["model." + name] = state_dict[name]
    return state_dict_
