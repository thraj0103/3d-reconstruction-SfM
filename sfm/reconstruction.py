"""
Incremental Structure from Motion reconstruction module.

Processes image pairs sequentially to build 3D reconstruction with
feature track linking and color extraction.
"""

import numpy as np
from tqdm import tqdm
from pathlib import Path
from .triangulation import Triangulator


class ImageLoader:
    """Manages image loading and dataset organization."""
    
    def __init__(self, image_dir):
        self.image_dir = Path(image_dir)
        self.image_paths = sorted(self.image_dir.glob("*.png")) + \
                          sorted(self.image_dir.glob("*.jpg"))
        
    def load_image(self, idx):
        """Load image by index (0-based)."""
        import cv2
        return cv2.imread(str(self.image_paths[idx]))
    
    def get_num_images(self):
        """Return total number of images."""
        return len(self.image_paths)


class IncrementalSfM:
    """Incremental Structure from Motion with color extraction."""
    
    def __init__(self, K, image_dir, matcher, estimator):
        """
        Args:
            K: Camera calibration matrix
            image_dir: Path to image directory
            matcher: Feature matcher (SIFT or SuperGlue)
            estimator: GeometryEstimator instance
        """
        self.K = K
        self.loader = ImageLoader(image_dir)
        self.matcher = matcher
        self.estimator = estimator
        self.triangulator = Triangulator(K)
        
        self.all_3d_points = []
        self.camera_poses = []
        self.feature_to_3d = {}
        self.all_kp = []
        self.all_des = []
        self.T_cumulative = np.eye(4)
        
        self.point_colors = []
        self.point_color_observations = []
        self.image_cache = {}
    
    def _detect_all_features(self):
        """Detect features in all images."""
        num_images = self.loader.get_num_images()
        all_kp, all_des = [], []
        
        print(f"Detecting features in {num_images} images...")
        for i in tqdm(range(num_images), desc="Feature detection"):
            img = self.loader.load_image(i)
            kp, des = self.matcher.detect_features(img)
            all_kp.append(kp)
            all_des.append(des)
        
        self.all_kp = all_kp
        self.all_des = all_des
        return all_kp, all_des
    
    def _get_point_color(self, img_idx, pixel):
        """Extract BGR color from image at pixel location."""
        if img_idx not in self.image_cache:
            self.image_cache[img_idx] = self.loader.load_image(img_idx)
        
        img = self.image_cache[img_idx]
        x, y = int(round(pixel[0])), int(round(pixel[1]))
        
        h, w = img.shape[:2]
        x = np.clip(x, 0, w-1)
        y = np.clip(y, 0, h-1)
        
        return img[y, x]
    
    def _process_first_pair(self, all_kp, all_des, idx1=0, idx2=1):
        """Initialize reconstruction from first image pair."""
        pts1, pts2, feat_idx1, feat_idx2 = self.matcher.match_features_with_indices(
            all_kp[idx1], all_des[idx1], all_kp[idx2], all_des[idx2]
        )
        
        # Estimate F and E matrices
        F, mask = self.estimator.estimate_F(pts1, pts2, ransac_threshold=1.5)
        E = self.estimator.compute_E_from_F(F)
        
        pts1, pts2 = pts1[mask], pts2[mask]
        feat_idx1, feat_idx2 = feat_idx1[mask], feat_idx2[mask]
        
        # Recover pose
        R_rel, t_rel, X_3d, valid_mask = self.triangulator.find_correct_pose(
            E, pts1, pts2, min_angle=1.0
        )
        
        pts1, pts2 = pts1[valid_mask], pts2[valid_mask]
        feat_idx1, feat_idx2 = feat_idx1[valid_mask], feat_idx2[valid_mask]
        
        # Store points and colors
        self.all_3d_points = list(X_3d)
        
        for point_idx, (f1, f2, pt1, pt2) in enumerate(zip(feat_idx1, feat_idx2, pts1, pts2)):
            self.feature_to_3d[(idx1, f1)] = point_idx
            self.feature_to_3d[(idx2, f2)] = point_idx
            
            color1 = self._get_point_color(idx1, pt1)
            color2 = self._get_point_color(idx2, pt2)
            
            avg_color = ((color1.astype(float) + color2.astype(float)) / 2).astype(np.uint8)
            self.point_colors.append(avg_color)
            self.point_color_observations.append([color1, color2])
        
        # Initialize camera poses
        self.camera_poses = [
            {'R': np.eye(3), 't': np.zeros(3)},
            {'R': R_rel, 't': t_rel.flatten()}
        ]
        
        self.T_cumulative[:3, :3] = R_rel
        self.T_cumulative[:3, 3] = t_rel.flatten()
        
        print(f"Initialized with {len(self.all_3d_points)} 3D points")
    
    def _process_pair(self, src_idx, dst_idx, all_kp, all_des):
        """Process sequential image pair."""
        pts_src, pts_dst, idx_src, idx_dst = self.matcher.match_features_with_indices(
            all_kp[src_idx], all_des[src_idx], all_kp[dst_idx], all_des[dst_idx]
        )
        
        # Estimate F and E matrices
        F, mask = self.estimator.estimate_F(pts_src, pts_dst, ransac_threshold=1.5)
        E = self.estimator.compute_E_from_F(F)
        
        pts_src, pts_dst = pts_src[mask], pts_dst[mask]
        idx_src, idx_dst = idx_src[mask], idx_dst[mask]
        
        # Recover pose
        R_rel, t_rel, _, valid_mask = self.triangulator.find_correct_pose(
            E, pts_src, pts_dst, min_angle=0.75
        )
        
        pts_src, pts_dst = pts_src[valid_mask], pts_dst[valid_mask]
        idx_src, idx_dst = idx_src[valid_mask], idx_dst[valid_mask]
        
        # Compose relative transformation
        T_rel = np.eye(4)
        T_rel[:3, :3] = R_rel
        T_rel[:3, 3] = t_rel.flatten()
        
        T_prev = self.T_cumulative.copy()
        self.T_cumulative = T_rel @ T_prev
        
        # Triangulate points
        P_src = self.K @ T_prev[:3]
        P_dst = self.K @ self.T_cumulative[:3]
        
        X_3d = self.triangulator.triangulate_points(pts_src, pts_dst, P_src, P_dst)
        
        # Update 3D points and colors
        current_3d_idx = len(self.all_3d_points)
        
        for f_src, f_dst, X, pt_src, pt_dst in zip(idx_src, idx_dst, X_3d, pts_src, pts_dst):
            point_idx = self.feature_to_3d.get((src_idx, f_src), -1)
            
            if point_idx == -1:
                # New point
                self.all_3d_points.append(X)
                self.feature_to_3d[(src_idx, f_src)] = current_3d_idx
                self.feature_to_3d[(dst_idx, f_dst)] = current_3d_idx
                
                color_src = self._get_point_color(src_idx, pt_src)
                color_dst = self._get_point_color(dst_idx, pt_dst)
                avg_color = ((color_src.astype(float) + color_dst.astype(float)) / 2).astype(np.uint8)
                
                self.point_colors.append(avg_color)
                self.point_color_observations.append([color_src, color_dst])
                
                current_3d_idx += 1
            else:
                # Update existing point
                old_X = self.all_3d_points[point_idx]
                self.all_3d_points[point_idx] = (old_X + X) / 2
                self.feature_to_3d[(dst_idx, f_dst)] = point_idx
                
                color_dst = self._get_point_color(dst_idx, pt_dst)
                self.point_color_observations[point_idx].append(color_dst)
                
                all_colors = np.array(self.point_color_observations[point_idx], dtype=float)
                avg_color = np.mean(all_colors, axis=0).astype(np.uint8)
                self.point_colors[point_idx] = avg_color
        
        # Store camera pose
        self.camera_poses.append({
            'R': self.T_cumulative[:3, :3].copy(),
            't': self.T_cumulative[:3, 3].copy()
        })
    
    def run(self):
        """
        Run incremental Structure from Motion pipeline.
        
        Returns:
            all_3d_points: List of 3D point coordinates
            camera_poses: List of camera poses as dicts {'R': ..., 't': ...}
        """
        all_kp, all_des = self._detect_all_features()
        self._process_first_pair(all_kp, all_des)
        
        num_images = self.loader.get_num_images()
        for i in tqdm(range(1, num_images-1), desc="Incremental SfM"):
            self._process_pair(i, i+1, all_kp, all_des)
        
        print(f"\nReconstruction complete:")
        print(f"  - {len(self.all_3d_points)} 3D points")
        print(f"  - {len(self.camera_poses)} camera poses")
        
        return self.all_3d_points, self.camera_poses
