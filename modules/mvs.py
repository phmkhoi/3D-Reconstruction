import cv2
import torch
import numpy as np
import torch.nn.functional as F

def rectify_pair(img1, img2, K, R_rel, t_rel, img_size):
    """
    Rectify a stereo pair so epipolar lines are horizontal.
    Returns Q (4,4) disparity-to-depth matrix for reprojectImageTo3D.
    """
    dist = np.zeros(4)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K, dist, K, dist, img_size,
        R_rel, t_rel,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )
    map1x, map1y = cv2.initUndistortRectifyMap(K, dist, R1, P1, img_size, cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(K, dist, R2, P2, img_size, cv2.CV_32FC1)
 
    return (cv2.remap(img1, map1x, map1y, cv2.INTER_LINEAR),
            cv2.remap(img2, map2x, map2y, cv2.INTER_LINEAR),
            Q)
    
def gpu_dense_depth(img1_np, img2_np, max_disp=64, window=5):
    """
    Vectorised SSD block-matching on GPU.
    Returns RAW DISPARITY (pixels) — depth is computed via Q outside.
 
    Inputs must already be stereo-rectified.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[MVS] Block-matching on {device}  (max_disp={max_disp})")
 
    pad = window // 2
 
    def to_tensor(arr):
        return (torch.from_numpy(arr.astype(np.float32) / 255.0)
                .unsqueeze(0).unsqueeze(0).to(device))
 
    t1 = to_tensor(img1_np)
    t2 = to_tensor(img2_np)
    _, _, H, W = t1.shape
 
    kernel   = torch.ones((1, 1, window, window), device=device)
    cost_vol = torch.full((max_disp, H, W), fill_value=1e9, device=device)
 
    for d in range(1, max_disp):
        t2_shifted = torch.roll(t2, shifts=-d, dims=3)
        t2_shifted[:, :, :, W - d:] = 0.0          # zero wrapped edge
        diff_sq = (t1 - t2_shifted) ** 2
        ssd = F.conv2d(diff_sq, kernel, padding=pad) # padding keeps (H,W)
        cost_vol[d] = ssd.squeeze()
 
    best_disp = torch.argmin(cost_vol, dim=0).float() + 1.0  # >= 1
    return best_disp.cpu().numpy().astype(np.float32)

def fuse_depth_maps(depth_maps, method='median'):
    """Robust fusion of N depth maps via median (default) or mean."""
    stack = np.stack(depth_maps, axis=0)
    fused = np.median(stack, axis=0) if method == 'median' else np.mean(stack, axis=0)
    print(f"[Fusion] Fused {len(depth_maps)} depth maps via {method}.")
    return fused.astype(np.float32)