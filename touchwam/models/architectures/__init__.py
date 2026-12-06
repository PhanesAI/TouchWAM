"""Architecture package exports and side-effect registration."""

from touchwam.models.architectures import dual_system, touchwam  # noqa: F401
from touchwam.models.architectures.base import ActionState, BaseTouchWAMArchitecture
from touchwam.models.architectures.dual_system import DualSystemSelfAttnArchitecture
from touchwam.models.architectures.registry import (
    ARCHITECTURE_METADATA,
    ARCHITECTURE_REGISTRY,
    ARCHITECTURE_SUPPORT,
    CanonicalArchitectureSpec,
    build_architecture,
    get_architecture_support,
    list_supported_architectures,
    normalize_architecture_spec,
    register_architecture,
    resolve_architecture_config,
)

__all__ = [
    "ActionState",
    "BaseTouchWAMArchitecture",
    "ARCHITECTURE_METADATA",
    "ARCHITECTURE_REGISTRY",
    "ARCHITECTURE_SUPPORT",
    "CanonicalArchitectureSpec",
    "build_architecture",
    "get_architecture_support",
    "list_supported_architectures",
    "normalize_architecture_spec",
    "register_architecture",
    "resolve_architecture_config",
    "DualSystemSelfAttnArchitecture",
]
