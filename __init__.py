"""TextGeoSeg: Text-Guided Dense Pixel Segmentation for Satellite Imagery."""

import os

# Prevent transformers from importing TensorFlow/Keras by default (faster & PyTorch-pure).
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

__version__ = "0.1.0"
