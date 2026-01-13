"""
SfM 3D Reconstruction Package

A modular implementation of Structure from Motion for 3D reconstruction
from monocular images.
"""

from .feature_matcher import FeatureMatcher, SuperGlueFeatureMatcher
from .geometry import GeometryEstimator
from .triangulation import Triangulator
from .reconstruction import IncrementalSfM
from .bundle_adjustment import BundleAdjuster
from .metrics import ReconstructionMetrics

__version__ = "1.0.0"
__all__ = [
    "FeatureMatcher",
    "SuperGlueFeatureMatcher",
    "GeometryEstimator",
    "Triangulator",
    "IncrementalSfM",
    "BundleAdjuster",
    "ReconstructionMetrics",
]
