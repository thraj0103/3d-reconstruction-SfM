"""
Triangulation and pose recovery module.

Implements DLT triangulation and Essential matrix decomposition with
cheirality and triangulation angle filtering.
"""

import numpy as np


class Triangulator:
    """3D point triangulation and pose recovery from Essential matrix."""
    
    def __init__(self, K):
        """
        Args:
            K: 3x3 camera calibration matrix
        """
        self.K = K
    
    def decompose_E(self, E):
        """
        Decompose Essential matrix into 4 possible [R|t] solutions.
        Returns list of (R, t) tuples.
        """
        U, S, Vt = np.linalg.svd(E)
        W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        
        R1, R2 = U @ W @ Vt, U @ W.T @ Vt
        if np.linalg.det(R1) < 0: R1 = -R1
        if np.linalg.det(R2) < 0: R2 = -R2
        
        t = U[:, 2]
        
        return [(R1, t), (R1, -t), (R2, t), (R2, -t)]
    
    def triangulate_points(self, pts1, pts2, P1, P2):
        """
        Triangulate 3D points using DLT (Direct Linear Transform).
        
        Args:
            pts1, pts2: Corresponding 2D points (N, 2)
            P1, P2: 3x4 projection matrices
            
        Returns:
            X_3d: Triangulated 3D points (N, 3)
        """
        X_3d = []
        
        for i in range(len(pts1)):
            u1, v1 = pts1[i]
            u2, v2 = pts2[i]
            
            A = np.array([
                u1 * P1[2] - P1[0],
                v1 * P1[2] - P1[1],
                u2 * P2[2] - P2[0],
                v2 * P2[2] - P2[1]
            ])
            
            U, S, Vt = np.linalg.svd(A)
            X_h = Vt[-1]
            X_3d.append(X_h[:3] / X_h[3])
        
        return np.array(X_3d)
    
    def check_cheirality(self, X, R, t):
        """
        Check if points have positive depth in both cameras.
        
        Args:
            X: 3D points (N, 3)
            R, t: Camera pose (world-to-camera)
            
        Returns:
            Boolean mask of valid points
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Depth in camera 1 (at origin)
        depth_cam1 = X[:, 2]
        
        # Depth in camera 2
        X_cam2 = (R @ X.T).T + t.reshape(1, 3)
        depth_cam2 = X_cam2[:, 2]
        
        return (depth_cam1 > 0) & (depth_cam2 > 0)
    
    def _compute_triangulation_angle(self, X, R1, t1, R2, t2):
        """
        Compute angle between camera rays.
        """
        C1 = -R1.T @ t1
        C2 = -R2.T @ t2
        
        ray1 = X - C1.flatten()
        ray2 = X - C2.flatten()
        
        ray1 = ray1 / (np.linalg.norm(ray1) + 1e-10)
        ray2 = ray2 / (np.linalg.norm(ray2) + 1e-10)
        
        cos_angle = np.clip(np.dot(ray1, ray2), -1.0, 1.0)
        return np.degrees(np.arccos(cos_angle))
    
    def find_correct_pose(self, E, pts1, pts2, min_angle=1.0):
        """
        Recover camera pose from Essential matrix using cheirality and angle constraints.
        
        Args:
            E: Essential matrix
            pts1, pts2: Corresponding inlier points
            min_angle: Minimum triangulation angle in degrees
            
        Returns:
            R: Rotation matrix
            t: Translation vector (unit norm)
            X_3d: Valid triangulated points
            valid_mask: Boolean mask of valid points
        """
        solutions = self.decompose_E(E)
        P1 = self.K @ np.hstack([np.eye(3), np.zeros((3, 1))])
        
        best_R, best_t, best_X, best_valid = None, None, None, None
        max_valid = 0
        
        for R, t in solutions:
            P2 = self.K @ np.hstack([R, t.reshape(3, 1)])
            X = self.triangulate_points(pts1, pts2, P1, P2)
            
            # Cheirality check
            valid = self.check_cheirality(X, R, t)
            
            # Triangulation angle check
            for i in range(len(X)):
                if not valid[i]:
                    continue
                
                angle = self._compute_triangulation_angle(
                    X[i], np.eye(3), np.zeros(3), R, t
                )
                
                if angle < min_angle:
                    valid[i] = False
            
            num_valid = np.sum(valid)
            
            if num_valid > max_valid:
                max_valid = num_valid
                best_R, best_t, best_X, best_valid = R, t, X, valid
        
        return best_R, best_t, best_X[best_valid], best_valid
