import numpy as np
import cv2
from scipy.optimize import least_squares

class IncrementalSfM:
    def __init__(self, K):
        """
        K : (3,3) camera intrinsic matrix
        """
        self.K  = K
        self.Kf = K.astype(np.float64)
        self.poses     = {}      # {img_idx: (R [3x3], t [3x1])}
        self.points_3d = None    # (N,3) float64, grows incrementally
 
    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _proj(self, img_idx):
        R, t = self.poses[img_idx]
        return self.Kf @ np.hstack((R, t))          # (3,4)
 
    def _triangulate(self, P1, P2, pts1, pts2):
        """
        pts1, pts2 : (N,2) float32
        Returns (M,3) float64 keeping only points with positive depth.
        """
        pts4D = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)  # (4,N)
        w     = pts4D[3, :]
        valid = np.abs(w) > 1e-7
        pts3D = (pts4D[:3, valid] / w[valid]).T                 # (M,3)
        return pts3D[pts3D[:, 2] > 0]
 
    # ------------------------------------------------------------------
    # SUGGESTION 1 — Scale normalisation
    # We lock the first baseline to exactly 1.0 unit.
    # All subsequent translations are expressed in the same unit, so the
    # baseline we later pass to gpu_dense_depth is metrically consistent
    # (up to an unknown global scale — fixable only with a known reference).
    # ------------------------------------------------------------------
    def _normalize_scale(self, R, t):
        """
        Normalise t so that ||t|| = 1.0.
        Call this ONLY when initialising the first pair so that every
        subsequent pose is expressed in the same unit as the initial baseline.
        """
        scale = np.linalg.norm(t)
        if scale < 1e-9:
            raise ValueError("Near-zero translation — degenerate image pair.")
        return R, t / scale
 
    # ------------------------------------------------------------------
    # Initialize with the first image pair
    # ------------------------------------------------------------------
    def initialize(self, kp1, kp2, matches):
        """
        Establishes camera poses for images 0 (world origin) and 1.
        Normalises baseline to unit length.
 
        Returns
        -------
        kp2_to_3d : dict  {kp2_keypoint_index -> global_3d_point_index}
        """
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
 
        E, mask = cv2.findEssentialMat(
            pts1, pts2, self.Kf,
            method=cv2.RANSAC, prob=0.999, threshold=1.0
        )
        mask = mask.ravel().astype(bool)
        pts1_in    = pts1[mask];  pts2_in = pts2[mask]
        matches_in = [m for m, ok in zip(matches, mask) if ok]
 
        _, R, t, pose_mask = cv2.recoverPose(E, pts1_in, pts2_in, self.Kf)
        pose_mask  = pose_mask.ravel().astype(bool)
        pts1_in    = pts1_in[pose_mask];  pts2_in = pts2_in[pose_mask]
        matches_in = [m for m, ok in zip(matches_in, pose_mask) if ok]
 
        # Normalise baseline to 1.0 unit
        R, t = self._normalize_scale(R, t)
 
        self.poses[0] = (np.eye(3), np.zeros((3, 1)))
        self.poses[1] = (R, t)
 
        pts3D = self._triangulate(self._proj(0), self._proj(1), pts1_in, pts2_in)
        self.points_3d = pts3D
 
        kp2_to_3d = {m.trainIdx: i for i, m in enumerate(matches_in[:len(pts3D)])}
 
        print(f"[SfM] Initialized: {len(pts3D)} 3-D points  "
              f"(baseline normalised to 1.0 unit)")
        return kp2_to_3d
 
    # ------------------------------------------------------------------
    # Register a new view via PnP -> local BA -> triangulate new points
    # ------------------------------------------------------------------
    def add_next_view(self, img_idx, kp_prev, kp_new, matches, prev_kp_to_3d):
        """
        Returns updated kp_to_3d dict for the newly registered image.
        """
        obj_pts, img_pts, match_subset = [], [], []
        for m in matches:
            if m.queryIdx in prev_kp_to_3d:
                obj_pts.append(self.points_3d[prev_kp_to_3d[m.queryIdx]])
                img_pts.append(kp_new[m.trainIdx].pt)
                match_subset.append(m)
 
        if len(obj_pts) < 6:
            print(f"[SfM] Image {img_idx}: {len(obj_pts)} correspondences "
                  f"(need >= 6) — skipping.")
            return prev_kp_to_3d
 
        obj_pts = np.float32(obj_pts)
        img_pts = np.float32(img_pts)
 
        success, rvec, t, inliers = cv2.solvePnPRansac(
            obj_pts, img_pts, self.Kf, None,
            reprojectionError=8.0, confidence=0.999,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success or inliers is None:
            print(f"[SfM] Image {img_idx}: PnP failed.")
            return prev_kp_to_3d
 
        # SUGGESTION 3: local single-camera pose refinement (LM, inliers only)
        rvec, t = self._refine_pose(rvec, t,
                                    obj_pts[inliers.ravel()],
                                    img_pts[inliers.ravel()])
 
        R, _ = cv2.Rodrigues(rvec)
        self.poses[img_idx] = (R, t)
        print(f"[SfM] Image {img_idx} registered  "
              f"(PnP inliers: {len(inliers)}/{len(obj_pts)})")
 
        # Carry forward inlier PnP correspondences
        new_kp_to_3d = {}
        inlier_set   = set(inliers.ravel())
        for rank, m in enumerate(match_subset):
            if rank in inlier_set:
                new_kp_to_3d[m.trainIdx] = prev_kp_to_3d[m.queryIdx]
 
        # Triangulate genuinely new points
        prev_idx = img_idx - 1
        if prev_idx in self.poses:
            P_prev = self._proj(prev_idx)
            P_new  = self._proj(img_idx)
 
            unseen = [m for m in matches if m.queryIdx not in prev_kp_to_3d]
            if len(unseen) >= 8:
                p_prev = np.float32([kp_prev[m.queryIdx].pt for m in unseen])
                p_new  = np.float32([kp_new[m.trainIdx].pt  for m in unseen])
                new3D  = self._triangulate(P_prev, P_new, p_prev, p_new)
 
                if len(new3D) > 0:
                    base = len(self.points_3d)
                    self.points_3d = np.vstack([self.points_3d, new3D])
                    for local_i, m in enumerate(unseen[:len(new3D)]):
                        new_kp_to_3d[m.trainIdx] = base + local_i
                    print(f"[SfM] +{len(new3D)} new points  "
                          f"(total: {len(self.points_3d)})")
 
        return new_kp_to_3d
 
    # ------------------------------------------------------------------
    # SUGGESTION 3 — Local pose refinement via reprojection minimisation
    #
    # We do NOT run full bundle adjustment (BA) after every frame:
    #   - Full BA is O(N^2) and stalls on 10+ images
    #   - scipy.least_squares is CPU-only, not suited for large-scale BA
    #   - For production BA, use g2o or pyceres
    #
    # Instead: cheap single-camera Levenberg-Marquardt refinement on
    # the inlier set only (~ms per frame). This is Suggestion 3, applied
    # correctly and at the right scope.
    # ------------------------------------------------------------------
    def _refine_pose(self, rvec, t, obj_pts_3d, img_pts_2d):
        x0 = np.concatenate([rvec.ravel(), t.ravel()])
 
        def residuals(x):
            rv = x[:3].reshape(3, 1)
            tv = x[3:].reshape(3, 1)
            proj, _ = cv2.projectPoints(
                obj_pts_3d.reshape(-1, 1, 3), rv, tv, self.Kf, None
            )
            return (proj.reshape(-1, 2) - img_pts_2d).ravel()
 
        res = least_squares(residuals, x0, method='lm',
                            ftol=1e-4, xtol=1e-4, max_nfev=50)
        return res.x[:3].reshape(3, 1), res.x[3:].reshape(3, 1)