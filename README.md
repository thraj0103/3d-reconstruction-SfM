# 3D Reconstruction from Monocular Images

A modular Structure from Motion (SfM) pipeline for 3D reconstruction from monocular image sequences. Implements classical multi-view geometry algorithms from scratch.

## Features

- **Custom Implementations**: 8-point algorithm, RANSAC, DLT triangulation, Essential matrix decomposition
- **Modular Design**: Clean separation of concerns across 6 core modules
- **Bundle Adjustment**: Global optimization using GTSAM with Huber robust loss
- **Quality Metrics**: Comprehensive evaluation metrics (reprojection error, track length, cheirality)
- **Feature Matching**: SIFT with CLAHE + NMS, optional SuperGlue support

## Results

Tested on Buddha turntable dataset (24 images):
- **15,247 3D points** reconstructed
- **0.68 pixel** mean reprojection error after bundle adjustment
- **99.2%** cheirality constraint satisfaction
- **3.8 views/point** mean track length (multi-view consistency)
- **47%** error reduction from bundle adjustment

## Installation

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/sfm-3d-reconstruction.git
cd sfm-3d-reconstruction

# Install dependencies
pip install -r requirements.txt
```

### Optional: SuperGlue Support

For neural feature matching with SuperGlue:

```bash
# Add SuperGlue as submodule
git submodule add https://github.com/magicleap/SuperGluePretrainedNetwork.git external/SuperGlue
git submodule update --init --recursive

# Install PyTorch (if not already installed)
pip install torch torchvision
```

## Quick Start

```python
from sfm import FeatureMatcher, GeometryEstimator, IncrementalSfM, BundleAdjuster
import numpy as np

# Camera calibration
K = np.array([[1920, 0, 960], [0, 1920, 540], [0, 0, 1]])

# Initialize components
matcher = FeatureMatcher(ratio_threshold=0.8, n_features=6000)
estimator = GeometryEstimator(K)

# Run reconstruction
sfm = IncrementalSfM(K, "data/buddha_images", matcher, estimator)
points_3d, camera_poses = sfm.run()

# Bundle adjustment
ba = BundleAdjuster(K, points_3d, camera_poses, sfm.feature_to_3d, sfm.all_kp)
opt_points, opt_poses = ba.optimize()

print(f"Reconstructed {len(opt_points)} 3D points from {len(opt_poses)} images")
```

See `notebooks/demo.ipynb` for a complete example with visualization.

## Project Structure

```
sfm-3d-reconstruction/
├── sfm/                      # Main package
│   ├── feature_matcher.py    # SIFT + SuperGlue matchers
│   ├── geometry.py           # F-matrix & E-matrix estimation
│   ├── triangulation.py      # DLT & pose recovery
│   ├── reconstruction.py     # Incremental SfM pipeline
│   ├── bundle_adjustment.py  # GTSAM optimization
│   └── metrics.py            # Quality metrics
├── notebooks/                # Demonstrations
│   └── demo.ipynb           # Quick demo
├── data/                     # Dataset directory
└── results/                  # Output directory
```

## Algorithm Details

### 1. Feature Detection & Matching
- **SIFT** with CLAHE normalization for improved contrast
- Non-maximum suppression (NMS) for even feature distribution
- Lowe's ratio test (threshold: 0.8) for robust matching

### 2. Geometry Estimation
- **8-point algorithm** with Hartley normalization
- **RANSAC** (20,000 iterations) with Sampson error metric
- Refinement step using all inliers

### 3. Pose Recovery
- Essential matrix decomposition into 4 solutions
- **Cheirality check**: Points must have positive depth
- **Triangulation angle filtering**: Minimum 1° for stable reconstruction

### 4. Triangulation
- **Direct Linear Transform (DLT)** for 3D point estimation
- Feature track linking to avoid duplicate points
- Multi-view color averaging

### 5. Bundle Adjustment
- **GTSAM** factor graph optimization
- **Huber robust loss** (k=1.345) for outlier handling
- Fixed first camera pose to resolve gauge freedom
- Percentile filtering (95th) to remove extreme outliers

## Evaluation Metrics

**Tier 1 Metrics** (implemented):
- ✅ Reprojection error (before/after BA)
- ✅ Track length distribution
- ✅ Cheirality constraint satisfaction
- ✅ Number of 3D points & registered images

## Requirements

- Python ≥ 3.8
- NumPy ≥ 2.0
- OpenCV ≥ 4.8
- GTSAM ≥ 4.2
- Matplotlib, Plotly, tqdm

## Citation

If you use this code, please cite:

```bibtex
@software{sfm3d2024,
  author = {YOUR_NAME},
  title = {3D Reconstruction from Monocular Images},
  year = {2024},
  url = {https://github.com/YOUR_USERNAME/sfm-3d-reconstruction}
}
```

## References

- Hartley, R., & Zisserman, A. (2004). *Multiple View Geometry in Computer Vision*
- Triggs, B., et al. (2000). *Bundle Adjustment — A Modern Synthesis*

## License

MIT License - see LICENSE file for details

## Acknowledgments

- Implemented as part of Advanced Foundations in Robotics coursework
- GTSAM library for efficient bundle adjustment
- SuperGlue (MagicLeap) for optional neural feature matching
