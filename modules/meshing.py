import numpy as np
import trimesh
import trimesh.smoothing
from sklearn.neighbors import NearestNeighbors

def remove_statistical_outliers(points, nb_neighbors=20, std_ratio=2.0):
    """
    Pure numpy/sklearn replacement for Open3D's remove_statistical_outlier.
 
    Algorithm (identical logic to Open3D):
      1. For each point find its nb_neighbors nearest neighbours.
      2. Compute each point's mean distance to those neighbours.
      3. Compute global mean (mu) and std (sigma) of those mean distances.
      4. Remove points whose mean distance > mu + std_ratio * sigma.
 
    Parameters
    ----------
    points       : (N,3) float32/64 array
    nb_neighbors : neighbourhood size  (Open3D default: 20)
    std_ratio    : removal threshold   (Open3D default: 2.0)
 
    Returns
    -------
    clean_points : (M,3) array with outliers removed
    """
    nbrs = NearestNeighbors(n_neighbors=nb_neighbors + 1,
                            algorithm='kd_tree').fit(points)
    distances, _ = nbrs.kneighbors(points)         # (N, nb_neighbors+1)
    mean_dists   = distances[:, 1:].mean(axis=1)   # exclude self (col 0)
 
    mu    = mean_dists.mean()
    sigma = mean_dists.std()
    inlier_mask = mean_dists < (mu + std_ratio * sigma)
 
    n_removed = np.sum(~inlier_mask)
    print(f"[Mesh] Outlier removal: {n_removed} floaters removed  "
          f"({inlier_mask.sum()} points remain)")
    return points[inlier_mask]
 
 
def estimate_normals_pca(points, nb_neighbors=30):
    """
    Estimate per-point normals via PCA on local neighbourhoods.
    Replacement for Open3D's estimate_normals.
 
    Returns
    -------
    normals : (N,3) float64 unit normals
    """
    nbrs = NearestNeighbors(n_neighbors=nb_neighbors,
                            algorithm='kd_tree').fit(points)
    _, indices = nbrs.kneighbors(points)            # (N, nb_neighbors)
 
    normals = np.zeros_like(points)
    for i, idx in enumerate(indices):
        neighbours = points[idx]
        cov = np.cov((neighbours - neighbours.mean(axis=0)).T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        # Normal = eigenvector corresponding to the smallest eigenvalue
        normals[i] = eigenvectors[:, 0]
 
    # Consistently orient normals toward the centroid (rough heuristic)
    centroid  = points.mean(axis=0)
    to_center = centroid - points
    flip      = (normals * to_center).sum(axis=1) < 0
    normals[flip] *= -1
 
    return normals
 
 
def mesh_from_dense_points(depth_map, K,
                            depth_min=0.05, depth_max=100.0,
                            output_path="vehicle_reconstruction.ply"):
    """
    Back-project depth -> point cloud -> outlier removal (sklearn)
    -> Poisson meshing -> PLY export (trimesh).
 
    All Open3D calls have been replaced for Python 3.13 compatibility.
 
    Parameters
    ----------
    depth_map     : (H,W) float32 metric depth (from Q reprojection)
    K             : (3,3) intrinsic matrix for back-projection
    depth_min/max : valid depth clip range
    output_path   : output .ply path
    """
    print("[Mesh] Back-projecting depth map...")
    h, w   = depth_map.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
 
    u, v = np.meshgrid(np.arange(w, dtype=np.float32),
                       np.arange(h, dtype=np.float32))
    Z = depth_map
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
 
    points = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    mask   = (points[:, 2] > depth_min) & (points[:, 2] < depth_max)
    points = points[mask].astype(np.float64)
 
    if len(points) < 100:
        print("[Mesh] Too few valid points — check depth_min/max or K.")
        return
 
    # --- SUGGESTION 4: statistical outlier removal (sklearn, no Open3D) ---
    points = remove_statistical_outliers(points, nb_neighbors=20, std_ratio=2.0)
 
    # --- Voxel downsample via numpy to keep density uniform ---
    voxel_size = 0.05
    voxel_indices = np.floor(points / voxel_size).astype(int)
    _, unique_idx = np.unique(voxel_indices, axis=0, return_index=True)
    points = points[unique_idx]
    print(f"[Mesh] After voxel downsample: {len(points)} points")
 
    # --- Estimate normals via PCA (sklearn, no Open3D) ---
    print("[Mesh] Estimating normals via PCA...")
    normals = estimate_normals_pca(points, nb_neighbors=30)
 
    # --- Surface reconstruction ---
    # Strategy:
    #   Primary   : trimesh.creation.voxel -> marching cubes (watertight)
    #   Secondary : scipy Delaunay 2.5D triangulation + Laplacian smoothing
    #               (works for objects captured from a consistent viewpoint)
    print("[Mesh] Running surface reconstruction...")
 
    mesh = None
 
    # Primary: voxelise the point cloud then extract an isosurface
    try:
        vox  = trimesh.voxel.ops.points_to_marching_cubes(
            points, pitch=voxel_size * 2
        )
        mesh = vox
        print("[Mesh] Surface via marching cubes (voxel path).")
    except Exception as e:
        print(f"[Mesh] Marching cubes failed ({e}) — falling back to Delaunay.")
 
    # Secondary fallback: 2.5D Delaunay triangulation + Laplacian smoothing
    if mesh is None:
        try:
            from scipy.spatial import Delaunay
            tri   = Delaunay(points[:, :2])       # triangulate in XY
            faces = tri.simplices                 # each row = 3 vertex indices
            mesh  = trimesh.Trimesh(vertices=points, faces=faces,
                                    vertex_normals=normals, process=True)
            # Laplacian smoothing to remove staircase artefacts
            trimesh.smoothing.filter_laplacian(mesh, lamb=0.5, iterations=5)
            print("[Mesh] Surface via 2.5D Delaunay + Laplacian smoothing.")
        except Exception as e:
            print(f"[Mesh] Delaunay also failed: {e}")
            return
 
    mesh.export(output_path)
    print(f"[Mesh] Saved -> {output_path}  "
          f"({len(mesh.vertices)} vertices, {len(mesh.faces)} faces)")