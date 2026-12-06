# Adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio, Apache-2.0), which
# implements Wan2.2 (https://github.com/Wan-Video/Wan2.2, Copyright 2024-2025 The Alibaba Wan Team
# Authors, Apache-2.0). Modified by the TouchWAM contributors; see license/NOTICE.
from .torch_device import (
    IS_CUDA_AVAILABLE as IS_CUDA_AVAILABLE,
)
from .torch_device import (
    get_available_device_type as get_available_device_type,
)
from .torch_device import (
    parse_device_type as parse_device_type,
)
from .torch_device import (
    parse_nccl_backend as parse_nccl_backend,
)
