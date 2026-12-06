# Import architecture packages to trigger @register_architecture decorators
from touchwam.models import architectures, touchwam  # noqa: F401
from touchwam.models.touchwam import TouchWAMModel
from touchwam.models.action_backbone.separate_action_dit import ActionDiT, ActionDiTState
from touchwam.models.architectures import (
    ARCHITECTURE_METADATA,
    ARCHITECTURE_REGISTRY,
    ARCHITECTURE_SUPPORT,
    ActionState,
    BaseTouchWAMArchitecture,
    CanonicalArchitectureSpec,
    build_architecture,
    get_architecture_support,
    list_supported_architectures,
    normalize_architecture_spec,
    resolve_architecture_config,
)

__all__ = [
    "ActionDiT",
    "ActionDiTState",
    "BaseTouchWAMArchitecture",
    "TouchWAMModel",
    "ActionState",
    "ARCHITECTURE_METADATA",
    "ARCHITECTURE_REGISTRY",
    "ARCHITECTURE_SUPPORT",
    "build_architecture",
    "get_architecture_support",
    "list_supported_architectures",
    "normalize_architecture_spec",
    "resolve_architecture_config",
    "CanonicalArchitectureSpec",
]
