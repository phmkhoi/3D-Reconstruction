import numpy as np
import glob
import cv2
import matplotlib.pyplot as plt
from meshio import read

from modules.features import get_features, match_features
from modules.sfm import IncrementalSfM
from modules.mvs import rectify_pair, gpu_dense_depth, fuse_depth_maps
from modules.meshing import mesh_from_dense_points


if __name__ == "__main__":
 
    # ------------------------------------------------------------------ #
    # Config                                                               #
    # ------------------------------------------------------------------ #
    IMG_GLOB   = "D:/Personal/HCMUS/Semester8/3D-Reconstruction/data/*.jpg"
    # IMG_SIZE   = (640, 480)      # (width, height)
    IMG_SIZE   = (480, 640)   
    MAX_IMAGES = 10
    OUTPUT_PLY = "vehicle_reconstruction.ply"
 
    # Camera intrinsics — replace with your calibration values
    fx, fy = 500.0, 500.0
    cx, cy = IMG_SIZE[0] / 2.0, IMG_SIZE[1] / 2.0
    K = np.array([[fx,  0, cx],
                  [ 0, fy, cy],
                  [ 0,  0,  1]], dtype=np.float64)
    # -------------------------------------------------------------`----- #
 
    image_paths = sorted(glob.glob(IMG_GLOB))[:MAX_IMAGES]
    if len(image_paths) < 2:
        raise RuntimeError("Need >= 2 images — check IMG_GLOB.")
 
    print(f"[Main] {len(image_paths)} images found.")
 
    images = [cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), IMG_SIZE)
              for p in image_paths]
 
    print("[Main] Extracting SIFT features...")
    all_kp, all_des = zip(*[get_features(img) for img in images])
 
    # ------------------------------------------------------------------ #
    # Incremental SfM over all N images                                   #
    # ------------------------------------------------------------------ #
    sfm      = IncrementalSfM(K)
    kp_to_3d = None
 
    for i in range(1, len(images)):
        matches = match_features(all_des[i - 1], all_des[i])
        print(f"[Main] Pair {i-1}<->{i}: {len(matches)} matches")
 
        if i == 1:
            kp_to_3d = sfm.initialize(all_kp[0], all_kp[1], matches)
        else:
            kp_to_3d = sfm.add_next_view(
                i, all_kp[i - 1], all_kp[i], matches, kp_to_3d
            )
 
    print(f"\n[SfM] Sparse cloud: {len(sfm.points_3d)} points | "
          f"Cameras: {len(sfm.poses)}\n")
 
    # ------------------------------------------------------------------ #
    # Dense MVS — all consecutive pairs, depth via Q matrix              #
    # ------------------------------------------------------------------ #
    depth_maps = []
 
    for i in range(1, len(images)):
        if (i - 1) not in sfm.poses or i not in sfm.poses:
            print(f"[MVS] Pair {i-1}<->{i}: missing pose — skipping.")
            continue
 
        R0, t0 = sfm.poses[i - 1]
        R1, t1 = sfm.poses[i]
        R_rel  = R1 @ R0.T
        t_rel  = t1 - R_rel @ t0
 
        baseline = float(np.linalg.norm(t_rel))
        if baseline < 1e-6:
            print(f"[MVS] Pair {i-1}<->{i}: near-zero baseline — skipping.")
            continue
 
        img_a_rect, img_b_rect, Q = rectify_pair(
            images[i - 1], images[i], K, R_rel, t_rel, IMG_SIZE
        )
 
        disp = gpu_dense_depth(img_a_rect, img_b_rect)
 
        # SUGGESTION 2: Q matrix reprojection (geometrically correct)
        pts3d_rect = cv2.reprojectImageTo3D(disp, Q)    # (H,W,3)
        depth_q    = pts3d_rect[:, :, 2].astype(np.float32)
        depth_q    = np.clip(depth_q, 0.0, 200.0)
 
        depth_maps.append(depth_q)
        print(f"[MVS] Pair {i-1}<->{i}: depth via Q  (baseline={baseline:.4f})")
 
    if not depth_maps:
        raise RuntimeError("No depth maps produced — check SfM output.")
 
    fused_depth = fuse_depth_maps(depth_maps, method='median')
 
    # ------------------------------------------------------------------ #
    # Mesh                                                                 #
    # ------------------------------------------------------------------ #
    mesh_from_dense_points(fused_depth, K, output_path=OUTPUT_PLY)
 
    print("\nPipeline complete.")