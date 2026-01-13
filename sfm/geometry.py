"""
Geometry estimation module for Fundamental and Essential matrix computation.

Implements 8-point algorithm with Hartley normalization and RANSAC.
"""

import numpy as np


class GeometryEstimator:
    """Fundamental and Essential matrix estimation using 8-point algorithm with RANSAC."""
    
    def __init__(self, K):
        """
        Args:
            K: 3x3 camera calibration matrix
        """
        self.K = K
    
    def _normalize_points(self, pts):
        """Normalize points for numerical stability (Hartley normalization)."""
        centroid = np.mean(pts, axis=0)
        pts_shifted = pts - centroid
        avg_dist = np.mean(np.sqrt(np.sum(pts_shifted**2, axis=1)))
        scale = np.sqrt(2) / avg_dist
        pts_norm = scale * pts_shifted
        
        T = np.array([
            [scale, 0, -scale * centroid[0]],
            [0, scale, -scale * centroid[1]],
            [0, 0, 1]
        ])
        
        return pts_norm, T
    
    def _compute_F_normalized(self, pts1_norm, pts2_norm):
        """8-point algorithm on normalized coordinates."""
        x1, y1 = pts1_norm[:, 0], pts1_norm[:, 1]
        x2, y2 = pts2_norm[:, 0], pts2_norm[:, 1]
        
        A = np.column_stack([
            x2*x1, x2*y1, x2,
            y2*x1, y2*y1, y2,
            x1, y1, np.ones_like(x1)
        ])
        
        U, S, Vt = np.linalg.svd(A)
        F = Vt[-1].reshape(3, 3)
        
        # Enforce rank-2 constraint
        U_f, S_f, Vt_f = np.linalg.svd(F)
        S_f[2] = 0
        F = U_f @ np.diag(S_f) @ Vt_f
        
        return F
    
    def _compute_sampson_error(self, F, pts1, pts2):
        """Compute first-order geometric error (Sampson distance)."""
        pts1_h = np.column_stack([pts1, np.ones(len(pts1))])
        pts2_h = np.column_stack([pts2, np.ones(len(pts2))])
        
        Fx1 = (F @ pts1_h.T).T
        Ftx2 = (F.T @ pts2_h.T).T
        
        x2tFx1 = np.sum(pts2_h * Fx1, axis=1)
        
        numerator = x2tFx1 ** 2
        denominator = Fx1[:, 0]**2 + Fx1[:, 1]**2 + Ftx2[:, 0]**2 + Ftx2[:, 1]**2 + 1e-10
        
        return numerator / denominator
    
    def estimate_F(self, pts1, pts2, ransac_iters=20000, ransac_threshold=1.0):
        """
        Estimate fundamental matrix using RANSAC with refinement.
        
        Args:
            pts1, pts2: Corresponding 2D points
            ransac_iters: Number of RANSAC iterations
            ransac_threshold: Inlier threshold for Sampson error
            
        Returns:
            F: 3x3 fundamental matrix
            mask: Boolean inlier mask
        """
        pts1_norm, T1 = self._normalize_points(pts1)
        pts2_norm, T2 = self._normalize_points(pts2)
        
        n = len(pts1)
        best_F, best_inliers, best_mask = None, 0, None
        thresh_sq = ransac_threshold ** 2
        
        # RANSAC loop
        for _ in range(ransac_iters):
            indices = np.random.choice(n, 8, replace=False)
            F_norm = self._compute_F_normalized(pts1_norm[indices], pts2_norm[indices])
            F_candidate = T2.T @ F_norm @ T1
            
            errors = self._compute_sampson_error(F_candidate, pts1, pts2)
            mask = errors < thresh_sq
            num_inliers = np.sum(mask)
            
            if num_inliers > best_inliers:
                best_inliers, best_mask, best_F = num_inliers, mask, F_candidate
                
                if num_inliers > 0.95 * n:
                    break
        
        # Refinement: Recompute F using all inliers
        if best_inliers >= 8:
            pts1_inliers = pts1[best_mask]
            pts2_inliers = pts2[best_mask]
            
            pts1_norm_in, T1_in = self._normalize_points(pts1_inliers)
            pts2_norm_in, T2_in = self._normalize_points(pts2_inliers)
            
            F_norm_refined = self._compute_F_normalized(pts1_norm_in, pts2_norm_in)
            F_refined = T2_in.T @ F_norm_refined @ T1_in
            
            errors_refined = self._compute_sampson_error(F_refined, pts1, pts2)
            mask_refined = errors_refined < thresh_sq
            
            if np.sum(mask_refined) >= best_inliers * 0.95:
                best_F = F_refined
                best_mask = mask_refined
        
        return best_F, best_mask
    
    def compute_E_from_F(self, F):
        """
        Compute Essential matrix from Fundamental matrix.
        Enforces rank-2 constraint with singular values [1, 1, 0].
        """
        E = self.K.T @ F @ self.K
        U, S, Vt = np.linalg.svd(E)
        E = U @ np.diag([1, 1, 0]) @ Vt
        return E
