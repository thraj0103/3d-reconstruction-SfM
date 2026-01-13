"""
Reconstruction quality metrics module.

Provides Tier 1 metrics for evaluating 3D reconstruction quality
without ground truth data.
"""

import numpy as np


class ReconstructionMetrics:
    """Comprehensive metrics for evaluating 3D reconstruction quality."""
    
    def __init__(self, K, sfm, points_3d_before, camera_poses_before, 
                 points_3d_after, camera_poses_after, ba):
        """
        Args:
            K: Camera calibration matrix
            sfm: IncrementalSfM instance
            points_3d_before: 3D points before bundle adjustment
            camera_poses_before: Camera poses before bundle adjustment
            points_3d_after: 3D points after bundle adjustment
            camera_poses_after: Camera poses after bundle adjustment
            ba: BundleAdjuster instance
        """
        self.K = K
        self.sfm = sfm
        self.points_before = np.array(points_3d_before)
        self.poses_before = camera_poses_before
        self.points_after = np.array(points_3d_after)
        self.poses_after = camera_poses_after
        self.ba = ba
        
    def compute_reprojection_errors(self, points_3d, camera_poses):
        """Compute reprojection errors for all observations."""
        errors = []
        
        for (img_idx, feat_idx), old_idx in self.sfm.feature_to_3d.items():
            # Check if point survived BA filtering
            if old_idx not in self.ba.old_to_new:
                continue
                    
            new_idx = self.ba.old_to_new[old_idx]
            if new_idx >= len(points_3d):
                continue
                    
            # Get 3D point and camera pose
            X = points_3d[new_idx]
            pose = camera_poses[img_idx]
            R, t = pose['R'], pose['t']
                    
            # Project point to image
            X_cam = R @ X + t
            if X_cam[2] <= 0:  # Behind camera
                continue
                    
            x_proj = self.K @ X_cam
            x_proj = x_proj[:2] / x_proj[2]
                    
            # Get observed point
            observed = np.array(self.sfm.all_kp[img_idx][feat_idx].pt)
                    
            # Compute error
            error = np.linalg.norm(x_proj - observed)
            errors.append(error)
        
        return np.array(errors)
    
    def compute_track_lengths(self):
        """Compute track length (number of views) for each 3D point."""
        track_counts = {}
        
        for (img_idx, feat_idx), point_idx in self.sfm.feature_to_3d.items():
            if point_idx not in track_counts:
                track_counts[point_idx] = 0
            track_counts[point_idx] += 1
        
        return list(track_counts.values())
    
    def compute_cheirality_satisfaction(self):
        """Check what percentage of points satisfy cheirality constraint."""
        valid_count = 0
        total_count = 0
        
        for (img_idx, feat_idx), old_idx in self.sfm.feature_to_3d.items():
            if old_idx not in self.ba.old_to_new:
                continue
                    
            new_idx = self.ba.old_to_new[old_idx]
            if new_idx >= len(self.points_after):
                continue
                    
            X = self.points_after[new_idx]
            pose = self.poses_after[img_idx]
            R, t = pose['R'], pose['t']
                    
            # Check depth in camera frame
            X_cam = R @ X + t
            if X_cam[2] > 0:
                valid_count += 1
            total_count += 1
        
        return (valid_count / total_count * 100) if total_count > 0 else 0
    
    def compute_all_metrics(self):
        """Compute all metrics and return as dictionary."""
        # Core statistics
        num_points = len(self.points_after)
        num_images = len(self.poses_after)
        track_lengths = self.compute_track_lengths()
        mean_track_length = np.mean(track_lengths)
        total_observations = sum(track_lengths)
        
        # Reprojection errors
        errors_before = self.compute_reprojection_errors(self.points_before, self.poses_before)
        errors_after = self.compute_reprojection_errors(self.points_after, self.poses_after)
        
        mean_error_before = np.mean(errors_before)
        mean_error_after = np.mean(errors_after)
        improvement_pct = ((mean_error_before - mean_error_after) / mean_error_before * 100)
        
        # Correctness validation
        cheirality_pct = self.compute_cheirality_satisfaction()
        
        metrics = {
            # Core statistics
            'num_3d_points': num_points,
            'num_images_registered': num_images,
            'mean_track_length': mean_track_length,
            'total_observations': total_observations,
            
            # Accuracy metrics
            'mean_reproj_error_before': mean_error_before,
            'mean_reproj_error_after': mean_error_after,
            'reproj_error_improvement_pct': improvement_pct,
            'median_reproj_error_after': np.median(errors_after),
            'std_reproj_error_after': np.std(errors_after),
            
            # Correctness validation
            'cheirality_satisfaction_pct': cheirality_pct,
            
            # Distribution info
            'track_length_distribution': {
                'min': int(np.min(track_lengths)),
                'max': int(np.max(track_lengths)),
                'median': float(np.median(track_lengths)),
            }
        }
        
        return metrics
    
    def print_summary(self, metrics=None):
        """Print formatted metrics summary."""
        if metrics is None:
            metrics = self.compute_all_metrics()
        
        print("=" * 70)
        print("3D RECONSTRUCTION METRICS SUMMARY")
        print("=" * 70)
        
        print("\n📊 CORE STATISTICS")
        print("-" * 70)
        print(f"  3D Points Reconstructed:        {metrics['num_3d_points']:,}")
        print(f"  Images Registered:              {metrics['num_images_registered']}")
        print(f"  Mean Track Length:              {metrics['mean_track_length']:.2f} views/point")
        print(f"  Total Observations:             {metrics['total_observations']:,}")
        
        print("\n🎯 ACCURACY METRICS")
        print("-" * 70)
        print(f"  Reprojection Error (Before BA): {metrics['mean_reproj_error_before']:.3f} pixels")
        print(f"  Reprojection Error (After BA):  {metrics['mean_reproj_error_after']:.3f} pixels")
        print(f"  Bundle Adjustment Improvement:  {metrics['reproj_error_improvement_pct']:.1f}%")
        print(f"  Median Reprojection Error:      {metrics['median_reproj_error_after']:.3f} pixels")
        print(f"  Std Dev Reprojection Error:     {metrics['std_reproj_error_after']:.3f} pixels")
        
        print("\n✅ CORRECTNESS VALIDATION")
        print("-" * 70)
        print(f"  Cheirality Constraint:          {metrics['cheirality_satisfaction_pct']:.1f}% satisfied")
        
        print("\n📈 TRACK LENGTH DISTRIBUTION")
        print("-" * 70)
        dist = metrics['track_length_distribution']
        print(f"  Min:    {dist['min']} views")
        print(f"  Median: {dist['median']:.1f} views")
        print(f"  Max:    {dist['max']} views")
        
        print("\n" + "=" * 70)
        print("FOR CV/RESUME:")
        print("=" * 70)
        print(f"• Reconstructed {metrics['num_3d_points']:,} 3D points from {metrics['num_images_registered']} monocular images")
        print(f"• Mean reprojection error: {metrics['mean_reproj_error_after']:.2f} pixels after bundle adjustment")
        print(f"• Bundle adjustment reduced error by {metrics['reproj_error_improvement_pct']:.0f}% ({metrics['mean_reproj_error_before']:.2f}→{metrics['mean_reproj_error_after']:.2f} pixels)")
        print(f"• {metrics['cheirality_satisfaction_pct']:.0f}% cheirality constraint satisfaction")
        print(f"• Mean track length: {metrics['mean_track_length']:.1f} views/point (multi-view consistency)")
        print("=" * 70)
        
        return metrics
