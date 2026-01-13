"""
Bundle Adjustment module using GTSAM.

Global optimization to jointly refine camera poses and 3D points
by minimizing reprojection error with Huber robust loss.
"""

import numpy as np
import gtsam


class BundleAdjuster:
    """Global Bundle Adjustment using GTSAM with Huber robust loss."""
    
    def __init__(self, K, points_3d, camera_poses, feature_to_3d, all_kp, 
                 percentile_threshold=95):
        """
        Args:
            K: Camera calibration matrix
            points_3d: List of 3D points
            camera_poses: List of camera pose dicts {'R': ..., 't': ...}
            feature_to_3d: Dict mapping (img_idx, feat_idx) -> point_idx
            all_kp: List of keypoint lists for each image
            percentile_threshold: Pre-filter extreme outliers
        """
        self.K_matrix = K
        self.camera_poses = camera_poses
        self.feature_to_3d = feature_to_3d
        self.all_kp = all_kp
        
        # Filter outlier points
        points_array = np.array(points_3d)
        dists = np.linalg.norm(points_array, axis=1)
        threshold = np.percentile(dists, percentile_threshold)
        valid = dists < threshold
        
        self.points_3d = points_array[valid]
        self.old_to_new = {old: new for new, old in enumerate(np.where(valid)[0])}
        
        print(f"BA: Filtered {len(points_array) - len(self.points_3d)} outlier points")
        print(f"BA: Optimizing {len(self.points_3d)} points and {len(camera_poses)} cameras")
        
        # GTSAM calibration
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        self.K_gtsam = gtsam.Cal3_S2(fx, fy, 0.0, cx, cy)
        
        # Huber loss (k=1.345 for 95% Gaussian efficiency)
        base = gtsam.noiseModel.Isotropic.Sigma(2, 1.0)
        self.measurement_noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Huber(1.345), base
        )

    def _create_initial_values(self):
        """Create initial estimates for cameras and points."""
        initial = gtsam.Values()
        
        # Add camera poses (convert world-to-camera to camera-to-world for GTSAM)
        for i, pose in enumerate(self.camera_poses):
            R_w2c = pose['R']
            t_w2c = pose['t']
            
            R_c2w = R_w2c.T
            t_c2w = -R_w2c.T @ t_w2c
            
            pose3 = gtsam.Pose3(gtsam.Rot3(R_c2w), gtsam.Point3(t_c2w[0], t_c2w[1], t_c2w[2]))
            initial.insert(gtsam.symbol('x', i), pose3)
        
        # Add 3D points
        for new_idx in range(len(self.points_3d)):
            pt = self.points_3d[new_idx]
            initial.insert(gtsam.symbol('l', new_idx), gtsam.Point3(pt[0], pt[1], pt[2]))
        
        return initial
    
    def _create_factor_graph(self):
        """Build factor graph with priors and projection factors."""
        graph = gtsam.NonlinearFactorGraph()
        
        # Prior on first camera (fixes gauge freedom)
        pose0 = self.camera_poses[0]
        R_c2w = pose0['R'].T
        t_c2w = -pose0['R'].T @ pose0['t']
        first_pose = gtsam.Pose3(gtsam.Rot3(R_c2w), gtsam.Point3(t_c2w[0], t_c2w[1], t_c2w[2]))
        
        pose_prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.001] * 6))
        graph.add(gtsam.PriorFactorPose3(gtsam.symbol('x', 0), first_pose, pose_prior_noise))
        
        # Add projection factors
        for (img_idx, feat_idx), old_point_idx in self.feature_to_3d.items():
            if old_point_idx not in self.old_to_new:
                continue
            
            new_point_idx = self.old_to_new[old_point_idx]
            kp = self.all_kp[img_idx][feat_idx]
            measured = gtsam.Point2(kp.pt[0], kp.pt[1])
            
            factor = gtsam.GenericProjectionFactorCal3_S2(
                measured, self.measurement_noise,
                gtsam.symbol('x', img_idx), gtsam.symbol('l', new_point_idx),
                self.K_gtsam
            )
            graph.add(factor)
        
        return graph
    
    def optimize(self, max_iterations=100):
        """
        Run bundle adjustment optimization.
        
        Args:
            max_iterations: Maximum optimization iterations
        
        Returns:
            optimized_points: Optimized 3D points
            optimized_poses: Optimized camera poses
        """
        print("\nRunning Bundle Adjustment...")
        
        initial = self._create_initial_values()
        graph = self._create_factor_graph()
        
        print(f"  Graph has {graph.size()} factors")
        print(f"  Initial error: {graph.error(initial):.2f}")
        
        # Optimize
        params = gtsam.LevenbergMarquardtParams()
        params.setVerbosity("ERROR")
        params.setMaxIterations(max_iterations)
        
        optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial, params)
        result = optimizer.optimize()
        
        print(f"  Final error: {graph.error(result):.2f}")
        print(f"  Error reduction: {(1 - graph.error(result)/graph.error(initial))*100:.1f}%")
        
        # Extract optimized values
        opt_points = []
        for i in range(len(self.points_3d)):
            pt = result.atPoint3(gtsam.symbol('l', i))
            opt_points.append(np.array([pt[0], pt[1], pt[2]]))
        
        opt_poses = []
        for i in range(len(self.camera_poses)):
            pose = result.atPose3(gtsam.symbol('x', i))
            R_c2w = pose.rotation().matrix()
            t_c2w = pose.translation()
            
            # Convert back to world-to-camera
            R_w2c = R_c2w.T
            t_w2c = -R_c2w.T @ np.array([t_c2w[0], t_c2w[1], t_c2w[2]])
            
            opt_poses.append({'R': R_w2c, 't': t_w2c})
        
        return np.array(opt_points), opt_poses
