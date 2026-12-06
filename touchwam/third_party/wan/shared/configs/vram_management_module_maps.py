# Adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio, Apache-2.0), which
# implements Wan2.2 (https://github.com/Wan-Video/Wan2.2, Copyright 2024-2025 The Alibaba Wan Team
# Authors, Apache-2.0). Modified by the TouchWAM contributors; see license/NOTICE.
WAN_WRAPPED_MODULE = "touchwam.third_party.wan.shared.core.vram.layers.AutoWrappedModule"
WAN_WRAPPED_LINEAR = "touchwam.third_party.wan.shared.core.vram.layers.AutoWrappedLinear"
WAN_WRAPPED_NON_RECURSE = "touchwam.third_party.wan.shared.core.vram.layers.AutoWrappedNonRecurseModule"

VRAM_MANAGEMENT_MODULE_MAPS = {
    "touchwam.third_party.wan.models.dit.WanModel": {
        "touchwam.third_party.wan.models.dit.MLP": WAN_WRAPPED_MODULE,
        "touchwam.third_party.wan.models.dit.DiTBlock": WAN_WRAPPED_NON_RECURSE,
        "touchwam.third_party.wan.models.dit.Head": WAN_WRAPPED_MODULE,
        "torch.nn.Linear": WAN_WRAPPED_LINEAR,
        "torch.nn.Conv3d": WAN_WRAPPED_MODULE,
        "torch.nn.LayerNorm": WAN_WRAPPED_MODULE,
        "touchwam.third_party.wan.models.dit.RMSNorm": WAN_WRAPPED_MODULE,
        "torch.nn.Conv2d": WAN_WRAPPED_MODULE,
    },
    "touchwam.third_party.wan.models.image_encoder.WanImageEncoder": {
        "touchwam.third_party.wan.models.image_encoder.VisionTransformer": WAN_WRAPPED_MODULE,
        "torch.nn.Linear": WAN_WRAPPED_LINEAR,
        "torch.nn.Conv2d": WAN_WRAPPED_MODULE,
        "torch.nn.LayerNorm": WAN_WRAPPED_MODULE,
    },
    "touchwam.third_party.wan.models.text_encoder.WanTextEncoder": {
        "torch.nn.Linear": WAN_WRAPPED_LINEAR,
        "torch.nn.Embedding": WAN_WRAPPED_MODULE,
        "touchwam.third_party.wan.models.text_encoder.T5RelativeEmbedding": WAN_WRAPPED_MODULE,
        "touchwam.third_party.wan.models.text_encoder.T5LayerNorm": WAN_WRAPPED_MODULE,
    },
    "touchwam.third_party.wan.models.vace.VaceWanModel": {
        "touchwam.third_party.wan.models.dit.DiTBlock": WAN_WRAPPED_MODULE,
        "torch.nn.Linear": WAN_WRAPPED_LINEAR,
        "torch.nn.Conv3d": WAN_WRAPPED_MODULE,
        "torch.nn.LayerNorm": WAN_WRAPPED_MODULE,
        "touchwam.third_party.wan.models.dit.RMSNorm": WAN_WRAPPED_MODULE,
    },
    "touchwam.third_party.wan.models.vae.WanVideoVAE": {
        "torch.nn.Linear": WAN_WRAPPED_LINEAR,
        "torch.nn.Conv2d": WAN_WRAPPED_MODULE,
        "touchwam.third_party.wan.models.vae.RMS_norm": WAN_WRAPPED_MODULE,
        "touchwam.third_party.wan.models.vae.CausalConv3d": WAN_WRAPPED_MODULE,
        "touchwam.third_party.wan.models.vae.Upsample": WAN_WRAPPED_MODULE,
        "torch.nn.SiLU": WAN_WRAPPED_MODULE,
        "torch.nn.Dropout": WAN_WRAPPED_MODULE,
    },
    "touchwam.third_party.wan.models.vae.WanVideoVAE38": {
        "torch.nn.Linear": WAN_WRAPPED_LINEAR,
        "torch.nn.Conv2d": WAN_WRAPPED_MODULE,
        "touchwam.third_party.wan.models.vae.RMS_norm": WAN_WRAPPED_MODULE,
        "touchwam.third_party.wan.models.vae.CausalConv3d": WAN_WRAPPED_MODULE,
        "touchwam.third_party.wan.models.vae.Upsample": WAN_WRAPPED_MODULE,
        "torch.nn.SiLU": WAN_WRAPPED_MODULE,
        "torch.nn.Dropout": WAN_WRAPPED_MODULE,
    },
}
