"""
Feature detection and matching module.

Provides two matcher implementations:
- FeatureMatcher: SIFT with CLAHE normalization and NMS
- SuperGlueFeatureMatcher: SuperPoint + SuperGlue neural matching
"""

import numpy as np
import cv2
import torch
import sys
from pathlib import Path


class FeatureMatcher:
    """SIFT feature detection and matching with CLAHE and NMS."""
    
    def __init__(self, ratio_threshold=0.8, n_features=6000, nms_radius=5):
        """
        Args:
            ratio_threshold: Lowe's ratio test threshold
            n_features: Maximum features to detect
            nms_radius: Non-maximum suppression radius
        """
        self.ratio_threshold = ratio_threshold
        self.nms_radius = nms_radius
        self.sift = cv2.SIFT_create(nfeatures=n_features)
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        self.bf_matcher = cv2.BFMatcher()
    
    def _normalize_image(self, img):
        """Apply CLAHE normalization to grayscale image."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return self.clahe.apply(gray)
    
    def _non_max_suppression(self, keypoints, img_shape):
        """
        Apply NMS to distribute features evenly across image.
        """
        h, w = img_shape
        binary_image = np.zeros((h, w), dtype=np.uint8)
        
        response_list = np.array([kp.response for kp in keypoints])
        sorted_indices = np.flip(np.argsort(response_list))
        point_list = np.rint([keypoints[i].pt for i in sorted_indices]).astype(int)
        
        nms_mask = []
        for point, index in zip(point_list, sorted_indices):
            if binary_image[point[1], point[0]] == 0:
                nms_mask.append(index)
                cv2.circle(binary_image, (point[0], point[1]), self.nms_radius, 255, -1)
        
        return nms_mask
    
    def detect_features(self, img):
        """Detect and describe SIFT features."""
        normalized = self._normalize_image(img)
        keypoints, descriptors = self.sift.detectAndCompute(normalized, None)
        
        nms_mask = self._non_max_suppression(keypoints, normalized.shape)
        keypoints = [keypoints[i] for i in nms_mask]
        descriptors = descriptors[nms_mask]
        
        return keypoints, descriptors
    
    def match_features_with_indices(self, kp1, des1, kp2, des2):
        """Match features using Lowe's ratio test."""
        matches = self.bf_matcher.knnMatch(des1, des2, k=2)
        
        pts1, pts2, idx1, idx2 = [], [], [], []
        
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.ratio_threshold * n.distance:
                    pts1.append(kp1[m.queryIdx].pt)
                    pts2.append(kp2[m.trainIdx].pt)
                    idx1.append(m.queryIdx)
                    idx2.append(m.trainIdx)
        
        return (np.array(pts1), np.array(pts2), 
                np.array(idx1), np.array(idx2))


class SuperGlueFeatureMatcher:
    """SuperGlue-based feature detection and matching."""
    
    def __init__(self, weights='outdoor', max_keypoints=2048, 
                 keypoint_threshold=0.005, nms_radius=4, match_threshold=0.2,
                 superglue_path=None):
        """
        Args:
            weights: 'indoor' or 'outdoor' pretrained weights
            max_keypoints: Maximum keypoints per image
            keypoint_threshold: SuperPoint detection confidence
            nms_radius: NMS radius for SuperPoint
            match_threshold: SuperGlue matching confidence
            superglue_path: Path to SuperGluePretrainedNetwork directory
        """
        # Add SuperGlue to path if provided
        if superglue_path:
            sys.path.append(str(superglue_path))
        
        try:
            from models.matching import Matching
            from models.utils import frame2tensor
            self.frame2tensor = frame2tensor
        except ImportError:
            raise ImportError(
                "SuperGlue not found. Please clone SuperGluePretrainedNetwork "
                "and provide the path via superglue_path parameter."
            )
        
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f'SuperGlue device: {self.device}')
        
        config = {
            'superpoint': {
                'nms_radius': nms_radius,
                'keypoint_threshold': keypoint_threshold,
                'max_keypoints': max_keypoints
            },
            'superglue': {
                'weights': weights,
                'sinkhorn_iterations': 20,
                'match_threshold': match_threshold,
            }
        }
        
        self.matching = Matching(config).eval().to(self.device)
        self.img_cache = []
    
    def detect_features(self, img):
        """Detect SuperPoint features and cache image."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        
        img_idx = len(self.img_cache)
        self.img_cache.append(gray)
        
        tensor = self.frame2tensor(gray, self.device)
        
        with torch.no_grad():
            pred = self.matching.superpoint({'image': tensor})
        
        kp_coords = pred['keypoints'][0].cpu().numpy()
        descriptors = pred['descriptors'][0].cpu().numpy().T
        scores = pred['scores'][0].cpu().numpy()
        
        keypoints = []
        for kp, score in zip(kp_coords, scores):
            k = cv2.KeyPoint(x=float(kp[0]), y=float(kp[1]), size=1.0, response=float(score))
            k.octave = img_idx
            keypoints.append(k)
        
        return keypoints, descriptors
    
    def match_features_with_indices(self, kp1, des1, kp2, des2):
        """Match features using SuperGlue."""
        if len(kp1) == 0 or len(kp2) == 0:
            return np.array([]), np.array([]), np.array([]), np.array([])
        
        img_idx1 = kp1[0].octave
        img_idx2 = kp2[0].octave
        
        gray1 = self.img_cache[img_idx1]
        gray2 = self.img_cache[img_idx2]
        
        tensor1 = self.frame2tensor(gray1, self.device)
        tensor2 = self.frame2tensor(gray2, self.device)
        
        inp = {'image0': tensor1, 'image1': tensor2}
        
        with torch.no_grad():
            pred = self.matching(inp)
        
        kp0 = pred['keypoints0'][0].cpu().numpy()
        kp1_matched = pred['keypoints1'][0].cpu().numpy()
        matches = pred['matches0'][0].cpu().numpy()
        
        valid = matches > -1
        idx1 = np.where(valid)[0]
        idx2 = matches[valid].astype(np.int32)
        
        pts1 = kp0[idx1]
        pts2 = kp1_matched[idx2]
        
        return pts1, pts2, idx1, idx2
