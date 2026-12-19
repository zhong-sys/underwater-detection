# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Ultralytics neural network modules.

This module provides access to various neural network components used in Ultralytics models, including convolution
blocks, attention mechanisms, transformer components, and detection/segmentation heads.

Examples:
    Visualize a module with Netron
    >>> from ultralytics.nn.modules import Conv
    >>> import torch
    >>> import subprocess
    >>> x = torch.ones(1, 128, 40, 40)
    >>> m = Conv(128, 128)
    >>> f = f"{m._get_name()}.onnx"
    >>> torch.onnx.export(m, x, f)
    >>> subprocess.run(f"onnxslim {f} {f} && open {f}", shell=True, check=True)  # pip install onnxslim
"""

from .unitmodule import UnitModule
from .uapc import UAPC
from .pdc_lr import PixelDegradationCorrection
from .block import (
    C1,
    C2,
    C2PSA,
    C3,
    C3TR,
    CIB,
    DFL,
    ELAN1,
    PSA,
    SPP,
    SPPELAN,
    SPPF,
    A2C2f,
    AConv,
    ADown,
    Attention,
    BNContrastiveHead,
    Bottleneck,
    BottleneckCSP,
    C2f,
    C2fAttn,
    C2fCIB,
    C2fPSA,
    C3Ghost,
    C3k2,
    C3x,
    CBFuse,
    CBLinear,
    ContrastiveHead,
    GhostBottleneck,
    HGBlock,
    HGStem,
    ImagePoolingAttn,
    MaxSigmoidAttnBlock,
    Proto,
    RepC3,
    RepNCSPELAN4,
    RepVGGDW,
    ResNetLayer,
    SCDown,
    TorchVision,
)
from .conv import (
    CBAM,
    ChannelAttention,
    Concat,
    Conv,
    Conv2,
    ConvTranspose,
    DWConv,
    DWConvTranspose2d,
    Focus,
    GhostConv,
    Index,
    LightConv,
    RepConv,
    SpatialAttention,
)
from .head import (
    OBB,
    OBB26,
    Classify,
    Detect,
    S1SharedRegDetect,
    SRCFContextDetect,
    SBRHDetect,
    LRPCHead,
    Pose,
    Pose26,
    RTDETRDecoder,
    Segment,
    Segment26,
    SemanticSegment,
    ResidualTaskAwarePooling,
    ResidualTaskAwarePoolingV2,
    TaskDecompDetect,
    TaskDecompDetectRWPool,
    TaskDecompDetectRWPoolV2,
    LocalTaskDecomposition,
    TaskFeatureBlock,
    TaskDecompDetectV2,
    TaskDecompDetectV21,
    TaskDecompDetectP3Cls,
    WorldDetect,
    YOLOEDetect,
    YOLOESegment,
    YOLOESegment26,
    v10Detect,
)
from .sabr import SABR
from .CRAConv import CARConv
from .c3k2_esfm import C3k2_ESFM
from .CGAFusion import CGAFusion
from .sabr_head import DetectSABR
from .dca_conv import DCAConv
from .uddca import (
    DualConv,
    ChannelAttention,
    DCAConv,
    CSP_DCAConv,
    UnderwaterDegradationGate,
    UDDCAConv,
    CSP_UDDCAConv,
)
from .uddcav2 import UDDCAConvV2, CSP_UDDCAConvV2
from .dca_conv_v2 import DCAConv_v2
from .dca_conv_v3 import DCAConv_v3
from .dca_conv_ca import DCAConv_CA
from .cgf_neck import CGFusion, MKConv
from .dcn import CAGDCN
from .ccfm import CCFM
from .cs_hfcm import CS_HFCM
from .msrf import MSRF
from .lcfe import LCFE
from .rgfpn import RGFPNFuse
from .sg_rgcf import SGRGCF
from .etdconv_trilite import ETDConvTriLite
from .dysample import DySample
from .pgsf import PGSF
from .dgqh import DGQH, Detect_DGQH
from .rccf import RCCF, RCCF_v2
from .dcf import DCF
from .ugff import UGFF
from .wfae import WFAE
from .feb import C3k2_FEB, FEBottleneck
from .nwdc import NWDCDown
from .sbcf_lite import SBCFLite
from .pdrf import PDRFLite
from .srcf import SCCF, SRCF
from .srcfv2 import SRCFv2
from .fcwf import FCWF, FixedLowPass
from .fsd import FSD
from .asff import ASFF, ASFFHead
from .transformer import (
    AIFI,
    MLP,
    DeformableTransformerDecoder,
    DeformableTransformerDecoderLayer,
    LayerNorm2d,
    MLPBlock,
    MSDeformAttn,
    TransformerBlock,
    TransformerEncoderLayer,
    TransformerLayer,
)

__all__ = (
    "UnitModule",
    "UAPC",
    "PixelDegradationCorrection",
    "AIFI",
    "C1",
    "C2",
    "C2PSA",
    "C3",
    "C3TR",
    "CBAM",
    "CIB",
    "DFL",
    "ELAN1",
    "MLP",
    "OBB",
    "OBB26",
    "PSA",
    "SPP",
    "SPPELAN",
    "SPPF",
    "A2C2f",
    "AConv",
    "ADown",
    "Attention",
    "BNContrastiveHead",
    "Bottleneck",
    "BottleneckCSP",
    "C2f",
    "C2fAttn",
    "C2fCIB",
    "C2fPSA",
    "C3Ghost",
    "C3k2",
    "C3x",
    "CBFuse",
    "CBLinear",
    "ChannelAttention",
    "Classify",
    "Concat",
    "ContrastiveHead",
    "Conv",
    "Conv2",
    "ConvTranspose",
    "DWConv",
    "DWConvTranspose2d",
    "DeformableTransformerDecoder",
    "DeformableTransformerDecoderLayer",
    "Detect",
    "S1SharedRegDetect",
    "SRCFContextDetect",
    "DetectSABR",
    "SBRHDetect",
    "Focus",
    "GhostBottleneck",
    "GhostConv",
    "HGBlock",
    "HGStem",
    "ImagePoolingAttn",
    "Index",
    "LRPCHead",
    "LayerNorm2d",
    "LightConv",
    "MLPBlock",
    "MSDeformAttn",
    "MaxSigmoidAttnBlock",
    "Pose",
    "Pose26",
    "Proto",
    "RTDETRDecoder",
    "RepC3",
    "RepConv",
    "RepNCSPELAN4",
    "RepVGGDW",
    "ResNetLayer",
    "SCDown",
    "Segment",
    "Segment26",
    "SemanticSegment",
    "ResidualTaskAwarePooling",
    "ResidualTaskAwarePoolingV2",
    "TaskDecompDetect",
    "TaskDecompDetectRWPool",
    "TaskDecompDetectRWPoolV2",
    "LocalTaskDecomposition",
    "TaskFeatureBlock",
    "TaskDecompDetectV2",
    "TaskDecompDetectV21",
    "TaskDecompDetectP3Cls",
    "SpatialAttention",
    "TorchVision",
    "TransformerBlock",
    "TransformerEncoderLayer",
    "TransformerLayer",
    "WorldDetect",
    "YOLOEDetect",
    "YOLOESegment",
    "YOLOESegment26",
    "v10Detect",
    "DCAConv",
    "DualConv",
    "CSP_DCAConv",
    "UnderwaterDegradationGate",
    "UDDCAConv",
    "CSP_UDDCAConv",
    "UDDCAConvV2",
    "CSP_UDDCAConvV2",
    "DCAConv_v2",
    "DCAConv_v3",
    "DCAConv_CA",
    "CGFusion",
    "MKConv",
    "CAGDCN",
    "CCFM",
    "CS_HFCM",
    "MSRF",
    "LCFE",
    "RGFPNFuse",
    "SGRGCF",
    "ETDConvTriLite",
    "DySample",
    "PGSF",
    "DGQH",
    "Detect_DGQH",
    "RCCF",
    "RCCF_v2",
    "UGFF",
    "DCF",
    "WFAE",
    "C3k2_FEB",
    "FEBottleneck",
    "NWDCDown",
    "SBCFLite",
    "PDRFLite",
    "SRCF",
    "SCCF",
    "SRCFv2",
    "FixedLowPass",
    "FCWF",
    "FSD",
    "ASFF",
    "ASFFHead",
    "SABR",
    "CARConv",
    "C3k2_ESFM",
    "CGAFusion",
)
