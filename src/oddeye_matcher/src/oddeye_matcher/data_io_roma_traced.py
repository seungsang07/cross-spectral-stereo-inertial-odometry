"""
Wrapper around a traced (TorchScript) RoMa model.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class TracedRoMaWrapper:
    """
    Runs a traced RoMa model on a pair of BGR images and samples correspondences.
    """
    
    def __init__(self, traced_path: str, device: str = "cuda", resolution: int = 280):
        """
        Args:
            traced_path: Path to the traced .pt model file
            device: Device to run inference on
            resolution: The resolution the model was traced with (must match)
        """
        self.device = torch.device(device)
        self.resolution = resolution
        self.sample_thresh = 0.05
        
        # Load traced model
        print(f"Loading traced model from {traced_path}...")
        self.model = torch.jit.load(traced_path, map_location=self.device)
        self.model.eval()
        print(f"Traced model loaded successfully!")
    
    def preprocess_image(self, img, target_size):
        """
        Preprocess image for the traced model.
        
        Args:
            img: BGR image from cv2.imread
            target_size: Target resolution (model was traced with this size)
            
        Returns:
            tensor: Normalized image tensor [1, 3, H, W]
            scale: Scale factors [scale_x, scale_y] to convert back to original coordinates
        """
        h, w = img.shape[:2]
        
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize to target size
        img_resized = cv2.resize(img_rgb, (target_size, target_size))
        
        # Convert to tensor and normalize (ImageNet normalization)
        img_tensor = torch.from_numpy(img_resized).float().permute(2, 0, 1) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std
        
        # Add batch dimension
        img_tensor = img_tensor.unsqueeze(0).to(self.device)
        
        # Calculate scale factors
        scale = np.array([w / target_size, h / target_size], dtype=np.float64)
        
        return img_tensor, scale
    
    def sample(self, flow, certainty, num=10000):
        """
        Sample matches from flow and certainty maps.
        
        Args:
            flow: Flow tensor [H, W, 2] in normalized coordinates [-1, 1]
            certainty: Certainty tensor [H, W]
            num: Number of matches to sample
            
        Returns:
            matches: Sampled matches [N, 4] (x0, y0, x1, y1) in normalized coords
            certainty: Confidence scores [N]
        """
        H, W = flow.shape[:2]
        
        # Create grid of source coordinates
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1 + 1/H, 1 - 1/H, H, device=self.device),
            torch.linspace(-1 + 1/W, 1 - 1/W, W, device=self.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=-1)  # [H, W, 2]
        
        # Combine source and target coordinates
        matches = torch.cat([grid, flow], dim=-1)  # [H, W, 4]
        
        # Flatten
        matches_flat = matches.reshape(-1, 4)
        certainty_flat = certainty.reshape(-1)
        
        # Apply threshold
        certainty_for_sampling = certainty_flat.clone()
        certainty_for_sampling[certainty_for_sampling > self.sample_thresh] = 1.0
        
        # Sample based on certainty
        num_samples = min(num * 4, len(certainty_flat))
        if num_samples > 0:
            indices = torch.multinomial(certainty_for_sampling, num_samples, replacement=False)
            sampled_matches = matches_flat[indices]
            sampled_certainty = certainty_flat[indices]
            
            # Random subsampling down to num matches
            if len(sampled_matches) > num:
                final_indices = torch.randperm(len(sampled_matches))[:num]
                sampled_matches = sampled_matches[final_indices]
                sampled_certainty = sampled_certainty[final_indices]
        else:
            sampled_matches = matches_flat[:num]
            sampled_certainty = certainty_flat[:num]
        
        return sampled_matches, sampled_certainty
    
    def to_pixel_coordinates(self, matches, H_A, W_A, H_B, W_B):
        """
        Convert normalized coordinates to pixel coordinates.
        
        Args:
            matches: [N, 4] in normalized [-1, 1] coordinates
            H_A, W_A: Source image dimensions
            H_B, W_B: Target image dimensions
            
        Returns:
            kpts_A: [N, 2] pixel coordinates in source image
            kpts_B: [N, 2] pixel coordinates in target image
        """
        kpts_A = torch.stack([
            W_A / 2 * (matches[:, 0] + 1),
            H_A / 2 * (matches[:, 1] + 1)
        ], dim=-1)
        
        kpts_B = torch.stack([
            W_B / 2 * (matches[:, 2] + 1),
            H_B / 2 * (matches[:, 3] + 1)
        ], dim=-1)
        
        return kpts_A, kpts_B
    
    def from_cv_imgs(self, img0, img1, K0=None, K1=None, dist0=None, dist1=None, 
                     img0_pth=None, img1_pth=None, points=None):
        """
        Match two images.
        
        Args:
            img0: First image (BGR from cv2)
            img1: Second image (BGR from cv2)
            K0, K1: Camera intrinsics (optional)
            dist0, dist1: Distortion coefficients (optional)
            
        Returns:
            dict with matches, keypoints and confidence
        """
        h0, w0 = img0.shape[:2]
        h1, w1 = img1.shape[:2]
        
        # Handle undistortion if camera parameters provided
        new_K0, new_K1 = None, None
        img0_undistorted, img1_undistorted = None, None
        
        if K0 is not None and dist0 is not None:
            new_K0, _ = cv2.getOptimalNewCameraMatrix(K0, dist0, (w0, h0), 0, (w0, h0))
            img0 = cv2.undistort(img0, K0, dist0, None, new_K0)
            img0_undistorted = img0.copy()
            
        if K1 is not None and dist1 is not None:
            new_K1, _ = cv2.getOptimalNewCameraMatrix(K1, dist1, (w1, h1), 0, (w1, h1))
            img1 = cv2.undistort(img1, K1, dist1, None, new_K1)
            img1_undistorted = img1.copy()
        
        # Preprocess images
        img0_tensor, scale0 = self.preprocess_image(img0, self.resolution)
        img1_tensor, scale1 = self.preprocess_image(img1, self.resolution)
        
        # Run inference
        with torch.no_grad():
            flow, certainty = self.model(img0_tensor, img1_tensor)
        
        # Process outputs
        # flow: [1, 2, H, W] -> [H, W, 2]
        flow = flow[0].permute(1, 2, 0)
        # certainty: [1, 1, H, W] -> [H, W]
        certainty = certainty[0, 0].sigmoid()
        
        H_out, W_out = flow.shape[:2]
        
        # Sample matches
        matches, mconf = self.sample(flow, certainty)
        
        # Convert to pixel coordinates
        mkpts0, mkpts1 = self.to_pixel_coordinates(matches, H_out, W_out, H_out, W_out)
        
        # Move to CPU and convert to numpy
        mkpts0 = mkpts0.cpu().numpy()
        mkpts1 = mkpts1.cpu().numpy()
        mconf = mconf.cpu().numpy()
        
        # Scale to original image coordinates
        mkpts0 = mkpts0 * scale0
        mkpts1 = mkpts1 * scale1
        
        # Build output
        matches_out = np.concatenate([mkpts0, mkpts1], axis=1)
        
        data = {
            'matches': matches_out,
            'mkpts0': mkpts0,
            'mkpts1': mkpts1,
            'mconf': mconf,
            'img0': img0,
            'img1': img1,
        }
        
        if K0 is not None and dist0 is not None:
            data.update({'new_K0': new_K0, 'img0_undistorted': img0_undistorted})
        if K1 is not None and dist1 is not None:
            data.update({'new_K1': new_K1, 'img1_undistorted': img1_undistorted})
        
        return data

