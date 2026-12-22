import numpy as np
from .rotations import quat_to_dcm_unsqueeze
from scipy import linalg as la
from jax.scipy import linalg as jla
from jax import numpy as jnp
from jax import lax, vmap
import cv2 as cv


def project_points(p, q, coords, K, R, t, dist = None):
    """
    Projects a set of 3D points defined in the body reference frame of a tracked object
    into 2D pixel coordinates in a camera image, given the object's pose and the camera
    parameters. Supports radial and tangential distortion and computes the Jacobian of
    the projection function with respect to the input pose.

    The object pose is specified by translation vectors `p` and unit quaternions `q`.
    The 3D points `coords` are defined in the object’s body frame. These are first rotated
    and translated into the world frame, then transformed into the camera frame using the
    extrinsics `[R, t]`. The resulting points are projected onto the image plane using a
    pinhole camera model with distortion and camera intrinsics.

    Args:
        p: np.ndarray
            Array of shape (N, 3) giving object positions in world frame for N time steps.
        
        q: np.ndarray
            Array of shape (N, 4) of unit quaternions (w, x, y, z) giving object orientation.
        
        coords: np.ndarray
            Array of shape (P, 3) of 3D points defined in the object’s body reference frame.
        
        R: np.ndarray
            Camera rotation matrix of shape (3, 3), transforming world coordinates into the camera frame.
        
        t: np.ndarray
            Camera translation vector of shape (3, 1), representing the camera position in world coordinates.
        
        dist: np.ndarray
            Distortion coefficients of shape (5,), ordered as [k1, k2, p1, p2, k3] for radial and tangential distortion.
        
        K: np.ndarray
            Camera intrinsic matrix of shape (3, 3), where K[0,0] and K[1,1] are focal lengths (fx, fy),
            and K[0,2], K[1,2] are the principal point (cx, cy).

    Returns:
        obs: np.ndarray
            Array of shape (N, 2 * P) containing the 2D pixel coordinates of the projected points,
            flattened per frame in (x1, y1, x2, y2, ..., xP, yP) order.

        jacs: np.ndarray
            Array of shape (N, 2 * P, 7) containing the Jacobians of the pixel coordinates
            with respect to the input pose parameters [p (3), q (4)] at each time step.
    """

    C, dC_dx = body_to_camera(p, q, coords, R, t, squeeze = False)
    obs, jacs = camera_to_image(C, dC_dx, K, dist=dist)
    return obs, jacs


def body_to_camera(p, q, coords, R, t, squeeze = False):
    """
    Transforms 3D body-frame points into the camera frame using world-to-camera extrinsics and
    object pose, and computes the Jacobians with respect to the pose.

    Args:
        p: np.ndarray
            (N, 3) object positions in world frame.
        q: np.ndarray
            (N, 4) object orientations as quaternions (w, x, y, z).
        coords: np.ndarray
            (P, 3) 3D points in the object’s body frame.
        R: np.ndarray
            (3, 3) rotation matrix from world to camera frame.
        t: np.ndarray
            (3, 1) translation vector of the camera in world frame.
        squeeze: bool
            Whether to remove singleton dimensions from the output.

    Returns:
        C: np.ndarray
            (N, 3, P) array of point coordinates in the camera frame.
        dC_dx: np.ndarray
            (N, 3 * P, 7) Jacobians of camera-frame coordinates w.r.t. pose [p, q].
    """

    n_pts = coords.shape[0]
    p = p.reshape(-1,3)
    q = q.reshape(-1,4)
    n_inputs = p.shape[0]
    assert q.shape[0] == n_inputs

    D, dD_dq = quat_to_dcm_unsqueeze(q)
    W = jnp.einsum('nij,jk->nik', D, coords.T) + p[:,:,None] # n_inputs x 3 x n_pts

    # project the tracked coordinates into the camera reference frame
    C = jnp.einsum('ij,njk->nik',R, W) + t[None,:,:] # n_inputs x 3 x n_pts

    # compose jacobians with the chain ruls
    dC_dq = jnp.einsum('ij,njkl,km->nmil', R, dD_dq, coords.T).reshape((n_inputs,n_pts,3,4))  # n_inputs x n_pts x n_dim_out[3] x quat_dim[4]
    dC_dp = jnp.tile(R, (n_inputs, n_pts,1,1)) # n_inputs x n_pts x n_dim_out[3] x n_dim_in[3]
    dC_dx = jnp.concatenate((dC_dp, dC_dq), axis = -1)  # n_inputs x n_pts x n_dim_out[3] x n_dim_in[7]

    if squeeze:
        C = C.squeeze()
        dC_dx = dC_dx.squeeze()

    return C, dC_dx


def camera_to_image(C, dC_dx, K, dist = np.zeros(5)):
    """
    Projects 3D camera-frame coordinates into 2D pixel coordinates using a pinhole camera model
    with optional distortion, and computes Jacobians with respect to an arbitrary pose parametrization.

    Args:
        C: np.ndarray
            (N, 3, P) array of 3D points in the camera frame.
            N is the number of input poses (or observations),
            P is the number of points per pose.
            Each of the N inputs corresponds to a separate pose
            observation of the same P points.
        dC_dx: np.ndarray
            (N, P, 3, M) Jacobians of C with respect to pose parameters.
            M is the number of parameters in the pose representation.
            (e.g., 7 [position + quaternion] or 6 [position + Euler angles]).
        K: np.ndarray
            (3, 3) camera intrinsics matrix with focal lengths and principal point.
        dist: np.ndarray, optional
            (5,) distortion coefficients [k1, k2, p1, p2, k3]. Defaults to zero (no distortion).

    Returns:
        obs: np.ndarray
            (N, 2 * P) array of pixel coordinates, flattened per frame.
        jacs: np.ndarray
            (N, 2 * P, M) Jacobians of pixel coordinates with respect to the pose parameters.
            The Jacobian is composed via the chain rule from dC_dx, distortion derivatives, and camera intrinsics.
    """

    n_pts = C.shape[-1]
    C = C.reshape(-1,3,C.shape[-1])
    n_inputs = C.shape[0]
    dC_dx = dC_dx.reshape(n_inputs,3 * n_pts, dC_dx.shape[-1])

    fx, fy = K[0,0], K[1,1]
    cx, cy = K[:2,2]

    xc, yc, zc = C[:,0,:], C[:,1,:], C[:,2,:] # n_inputs x n_pts

    # normalize homogenous coordinates
    xcc = xc/zc
    ycc = yc/zc 
    r2 = xcc**2 + ycc**2 # squared radius from principal axis

    # compute the jacobians of the vectors [xcc, ycc, r2] w.r.t [xc, yc, zc]
    zero = jnp.zeros_like(zc)
    dCc_dC = jnp.array([
        [1/zc, zero, -xc/(zc**2)],
        [zero, 1/zc, -yc/(zc**2)],
        [2*xc/(zc**2), 2*yc/(zc**2), -2*r2/zc] 
    ]).transpose((2,3,0,1)) # n_inputs x n_pts x n_dim_out[3] x n_dim_in[3]

    xcc, ycc, df_dCc = apply_distortion(xcc, ycc, r2, dist)
    
    # use the intrinsics to map the distorted points into the image plane
    px = jnp.array([fx * xcc + cx, 
                   fy * ycc + cy]).transpose((1,2,0)) # [n_inputs * n_pts] x 2
    
    # store the observation
    obs = px.reshape((n_inputs, n_pts * 2)) 
    
    # use the chain rule to compose all jacobians
    batch_blk_diag = vmap(lambda x: jla.block_diag(*x))
    dCc_dx = jnp.einsum('ijk,ikl->ijl', batch_blk_diag(dCc_dC),dC_dx)
    df_dx = jnp.einsum('ijk,ikl->ijl', batch_blk_diag(df_dCc),dCc_dx) # n_inputs x n_dim_out[2]*n_pts  x n_dim_in[7]
    K_big = jnp.tile(jla.block_diag(*([jnp.diag(jnp.array([fx, fy]))] * n_pts)), (n_inputs, 1,1))   # n_inputs x n_dim_out[2]*n_pts x n_dim_out[3]*n_pts 
    jacs = jnp.einsum('ijk,ikl->ijl', K_big, df_dx)

    return obs, jacs
    


def apply_distortion(xcc, ycc, r2, dist):
    """
    Applies radial and tangential distortion to normalized image coordinates and computes
    the Jacobian with respect to the normalized input.

    Args:
        xcc: np.ndarray
            (N, P) normalized x-coordinates (xc / zc).
        ycc: np.ndarray
            (N, P) normalized y-coordinates (yc / zc).
        r2: np.ndarray
            (N, P) squared radius from the optical axis: r^2 = xcc^2 + ycc^2.
        dist: np.ndarray
            (5,) distortion coefficients [k1, k2, p1, p2, k3].

    Returns:
        xd: np.ndarray
            (N, P) distorted x-coordinates.
        yd: np.ndarray
            (N, P) distorted y-coordinates.
        df_dCc: np.ndarray
            (N, P, 2, 3) Jacobians of [xd, yd] with respect to [xcc, ycc, r2].
    """
    
    k1,k2,p1,p2,k3 = dist
    # apply camera distortion to points
    # radial distortion
    rd = 1 + k1*r2 + k2*r2**2 + k3*r2**3
    xr = xcc*rd
    yr = ycc*rd

    # tangential distortion
    xt = 2*p1*xcc*ycc + p2*(r2 + 2*xcc**2)
    yt = p1*(r2 + 2*ycc**2) + 2*p2*xcc*ycc

    # total distortion
    xd = xr + xt
    yd = yr + yt

    # compute the jacobian of the camera distortion w.r.t. tje[xcc,ycc,r2]
    df_dxc = jnp.array([
        rd + 2*p1*ycc + 4*p2*xcc,
        2*p2*ycc,
    ]).transpose((1,2,0)) # n_inputs x n_pts x n_dim_out[2]

    df_dyc = jnp.array([
        2*p1*xcc,
        rd + 4*p1*ycc + 2*p2*xcc,
    ]).transpose((1,2,0)) # n_inputs x n_pts x n_dim_out[2]

    drd_dr2 = k1 + 2*k2*r2 + 3*k3*r2**2
    df_dr2 = (drd_dr2[None,:,:] * jnp.array([xcc, ycc]) + jnp.array([p2, p1])[:,None,None]).transpose((1,2,0))
    df_dCc = jnp.array([df_dxc, df_dyc, df_dr2]).transpose((1,2,3,0)) # n_inputs x n_pts x n_dim_out[2] x n_dim_in[3]
    return xd, yd, df_dCc


def triangulate(pts, Ks, Ps, dists):
    """
    triangulate 3d points from N>=2 camera views via direct linear
    transform (DLT). supports partial visibility: pass np.nan for any
    point not detected in a given camera view. points require at
    least 2 valid (non-nan) views to be triangulated; points with
    fewer than 2 valid views are returned as nan.

    Args:
        pts: np.ndarray
            (n_cams, n_pts, 2) array of (possibly distorted) image
            points. missing detections should be np.nan.
        Ks: np.ndarray
            (n_cams, 3, 3) camera intrinsic matrices
        Ps: np.ndarray
            (n_cams, 3, 4) camera projection matrices (K @ [R|t])
        dists: np.ndarray
            (n_cams, 5) distortion coefficients
    Returns:
        out: np.ndarray
            (n_pts, 3) triangulated 3d world points
    """
    pts = np.array([cv.undistortImagePoints(i, k, d).reshape(-1, 2)
                    for i, k, d in zip(pts, Ks, dists)])
    n_pts = pts.shape[1]
    out = np.full((n_pts, 3), np.nan)
    n_views = (~np.isnan(pts).any(axis=2)).sum(axis=0)
    all_good = n_views == pts.shape[0]

    # points visible in every camera: fully vectorized DLT
    if all_good.any():
        u = pts[:, all_good, 0].T[:, :, None] # (n_points, n_cams, None)
        v = pts[:, all_good, 1].T[:, :, None] # (n_points, n_cams, None)
        P0 = Ps[:, 0, :][None, :, :]  # (None ,n_cams, n_hom_dims[4])
        P1 = Ps[:, 1, :][None, :, :]  # (None ,n_cams, n_hom_dims[4])
        P2 = Ps[:, 2, :][None, :, :]  # (None ,n_cams, n_hom_dims[4])

        # Construct A with 3 DLT constraints per camera
        A = np.array([
            v * P2 - P1,
            P0 - u * P2,
        ]).swapaxes(0, 1).reshape(all_good.sum(), -1, 4)

        # Solve A X = 0 via SVD
        _, _, vh = np.linalg.svd(A, full_matrices=False)
        out[all_good] = vh[:, -1, :3] / vh[:, -1, -1][:, None]

    # points visible in some (>=2) but not all cameras: solve individually
    update_mask = (~all_good) & (n_views >= 2)
    for i in np.where(update_mask)[0]:
        bad = np.isnan(pts[:, i]).any(axis=-1)
        u, v = pts[~bad, i].T[:, :, None]
        P = Ps[~bad]

        A = np.array([
            v * P[:, 2] - P[:, 1],
            P[:, 0] - u * P[:, 2],
        ]).reshape(-1, 4)

        # Solve A X = 0 via SVD
        vh = np.linalg.svd(A, full_matrices=False)[-1][-1]
        out[i] = vh[:3] / vh[-1]

    return out