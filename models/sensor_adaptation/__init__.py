"""Contribution B: Cross-Modal Optical-SAR Sensor Adaptation modules."""

from models.sensor_adaptation.modality_alignment import (
    CrossModalSensorAlignment,
    OpticalSARContrastiveLoss,
)
from models.sensor_adaptation.optical_encoder import OpticalEncoder
from models.sensor_adaptation.sar_encoder import SAREncoder, preprocess_sar_tensor
from models.sensor_adaptation.sensor_fusion import TextConditionedSensorFusion

__all__ = [
    "CrossModalSensorAlignment",
    "OpticalEncoder",
    "OpticalSARContrastiveLoss",
    "SAREncoder",
    "TextConditionedSensorFusion",
    "preprocess_sar_tensor",
]
