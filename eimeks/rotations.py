import numpy as np
from jax import numpy as jnp
from jax import vmap, lax
import typing
from scipy.spatial.transform import Rotation

ArrayLike = typing.Union[np.ndarray, jnp.ndarray]


def quat_conj(q: ArrayLike) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute the quaternion conjugate q* and its Jacobian.
 
    The Hamiltonian convention is used:
        q = [qw, qx, qy, qz],   q* = [qw, -qx, -qy, -qz]
 
    Parameters
    ----------
    q : np.ndarray or jax.numpy.ndarray
        Either a (4,) array representing a single quaternion, or an (N, 4) array
        representing N quaternions.
 
    Returns
    -------
    qc : jax.numpy.ndarray
        The conjugate quaternion(s).
        - Shape (4,) for a single quaternion.
        - Shape (N, 4) for N quaternions.
 
    dqc_dq : jax.numpy.ndarray
        The Jacobian(s) of the conjugate with respect to `q`: diag(1, -1, -1, -1).
        - Shape (4, 4) for a single quaternion.
        - Shape (N, 4, 4) for N quaternions.
    """
    assert q.ndim < 3
    q = jnp.atleast_2d(q)  # ensures shape [N,4]
    sign = jnp.array([1., -1., -1., -1.], dtype=q.dtype)
    qc = q * sign
    dqc_dq = jnp.broadcast_to(jnp.diag(sign), (q.shape[0], 4, 4))
    return qc.squeeze(), dqc_dq.squeeze()
 
 
def quat_to_rvec(q: ArrayLike, tol=1e-6) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Convert quaternion(s) to rotation vector(s) and compute their Jacobians.
 
    This is the inverse of `rvec_to_quat`. For q = [cos(θ/2), sin(θ/2) * û],
    the rotation vector is
 
        rvec = θ * û,   θ = 2 * atan2(||q_xyz||, q_w)
 
    q and -q represent the same rotation; q is first flipped to q_w ≥ 0 so that
    the shortest rotation (θ ≤ π) is returned.
 
    For small angles (||q_xyz|| < tol), a first-order approximation is used:
        rvec ≈ 2 * q_xyz
 
    The analytical Jacobian ∂rvec/∂q is returned for each input. With v = q_xyz,
    n = ||v||, θ = 2 atan2(n, q_w), s = θ / n and m = q_w² + n²:
 
        ∂rvec/∂q_w = -2 v / m
        ∂rvec/∂v   = s I + (2 q_w / m - s) v vᵀ / n²
 
    (small angles: ∂rvec/∂q ≈ [0, 2I]). The sign flip is included: for q_w < 0
    the Jacobian is that of -q, negated.
 
    Parameters
    ----------
    q : np.ndarray or jax.numpy.ndarray
        Unit quaternion(s), either of shape:
        - `(4,)` for a single quaternion, or
        - `(N, 4)` for an array of N quaternions.
    tol : float, optional
        Threshold below which the small-angle approximation is applied.
        Default is 1e-6.
 
    Returns
    -------
    rvec : jax.numpy.ndarray
        Rotation vector(s) corresponding to the input quaternion(s).
        - Shape `(3,)` for a single quaternion.
        - Shape `(N, 3)` for N quaternions.
 
    dr_dq : jax.numpy.ndarray
        Jacobian(s) of the rotation vector with respect to the quaternion(s).
        - Shape `(3, 4)` for a single quaternion.
        - Shape `(N, 3, 4)` for N quaternions.
    """
 
    def _quat_to_rvec_single(q, tol=1e-6):
        sgn = jnp.where(q[0] < 0, -1.0, 1.0)  # shortest rotation: use q or -q
        q = sgn * q
        w, v = q[0], q[1:]
        n2 = jnp.dot(v, v)
        small = n2 < tol**2
 
        safe_n2 = jnp.where(small, 1.0, n2)
        n = jnp.sqrt(safe_n2)  # safe: never divides by ~0
        m = w**2 + n2
        s = 2 * jnp.arctan2(n, w) / n
 
        rvec = jnp.where(small, 2.0 * v, s * v)
 
        dr_dw = jnp.where(small, jnp.zeros(3), -2 * v / m)
        dr_dv_regular = s * jnp.eye(3) + jnp.outer(v, v) * (2 * w / m - s) / safe_n2
        dr_dv = jnp.where(small, 2.0 * jnp.eye(3), dr_dv_regular)
        dr_dq = sgn * jnp.hstack([dr_dw[:, None], dr_dv])
 
        return rvec, dr_dq
 
    assert q.ndim < 3
    q = jnp.atleast_2d(q)  # ensures shape [N,4]
    rvec, dr_dq = vmap(_quat_to_rvec_single, in_axes=(0, None))(q, tol)
    return rvec.squeeze(), dr_dq.squeeze()
 
def get_quat_elements(q:ArrayLike)->tuple[jnp.ndarray,jnp.ndarray,jnp.ndarray,jnp.ndarray]:
    """
    Extract the individual components of one or more quaternions.

    This is a convenience method for working with quaternions stored as 
    `[qw, qx, qy, qz]` vectors using the **Hamiltonian convention**.

    Parameters
    ----------
    q : np.ndarray or jax.numpy.ndarray
        Quaternion array, either of shape:
        - `(4,)` for a single quaternion, or
        - `(N, 4)` for an array of N quaternions.

    Returns
    -------
    qw : jax.numpy.ndarray
        Scalar (real) component(s) of the quaternion(s).
    qx : jax.numpy.ndarray
        x-component(s) of the vector part.
    qy : jax.numpy.ndarray
        y-component(s) of the vector part.
    qz : jax.numpy.ndarray
        z-component(s) of the vector part.

    Notes
    -----
    - Output arrays are squeezed, so for a single quaternion the return 
      values are scalars.
    """
    assert q.ndim<3
    qw, qx, qy, qz = jnp.atleast_2d(q).T
    return qw.squeeze(), qx.squeeze(), qy.squeeze(), qz.squeeze()

def left_quat_matrix(q:ArrayLike)->jnp.ndarray:
    """
    Construct the left quaternion multiplication matrix L(q).

    For each quaternion `q_i`, this function builds a `4x4` matrix `L(q_i)` such that 
    quaternion multiplication can be represented as a matrix product:

        vec(q_i ⊗ q*) = L(q_i) @ vec(q*)

    where `⊗` denotes quaternion multiplication, and `vec(q)` maps the quaternion 
    `[qw, qx, qy, qz]` to a 4D vector in R⁴.

    Hamiltonian convention is used: `q = [qw, qx, qy, qz]`.

    Parameters
    ----------
    q : np.ndarray or jax.numpy.ndarray
        Quaternion array, either of shape:
        - `(4,)` for a single quaternion, or
        - `(N, 4)` for an array of N quaternions.

    Returns
    -------
    L : jax.numpy.ndarray
        - If `q` has shape `(4,)`, returns a `(4, 4)` matrix.
        - If `q` has shape `(N, 4)`, returns a `(N, 4, 4)` array where each slice `L[i]`
          corresponds to the left multiplication matrix for `q[i]`.
    """
    qw, qx, qy, qz = get_quat_elements(q)
    L =  jnp.array([
        [ qw, -qx, -qy, -qz],
        [ qx,  qw, -qz,  qy],
        [ qy,  qz,  qw, -qx],
        [ qz, -qy,  qx,  qw]
    ]).reshape(4,4,-1).transpose((2,0,1))
    return L.squeeze()


def right_quat_matrix(q:ArrayLike)->jnp.ndarray:
    """
    Construct the right quaternion multiplication matrix R(q).

    For each quaternion `q_i`, this function builds a `4x4` matrix `R(q_i)` such that
    quaternion multiplication can be represented as a matrix product:

        vec(q* ⊗ q_i) = R(q_i) @ vec(q*)

    where `⊗` denotes quaternion multiplication, and `vec(q)` maps the quaternion 
    `[qw, qx, qy, qz]` to a 4D vector in R⁴.

    Hamiltonian convention is used: `q = [qw, qx, qy, qz]`.

    Parameters
    ----------
    q : np.ndarray or jax.numpy.ndarray
        Quaternion array, either of shape:
        - `(4,)` for a single quaternion, or
        - `(N, 4)` for an array of N quaternions.

    Returns
    -------
    R : jax.numpy.ndarray
        - If `q` has shape `(4,)`, returns a `(4, 4)` matrix.
        - If `q` has shape `(N, 4)`, returns a `(N, 4, 4)` array where each slice `R[i]`
          corresponds to the right multiplication matrix for `q[i]`.
    """

    qw, qx, qy, qz = get_quat_elements(q)
    R = jnp.array([
        [qw, -qx, -qy, -qz],
        [qx,  qw,  qz, -qy],
        [qy, -qz,  qw,  qx],
        [qz,  qy, -qx,  qw]
    ]).reshape(4,4,-1).transpose((2,0,1))
    return R.squeeze()

def quat_mult(q1:ArrayLike, q2:ArrayLike)->tuple[jnp.ndarray,jnp.ndarray,jnp.ndarray]:
    """
    Compute the quaternion product qₙ = q₁ ⊗ q₂ and its Jacobians.

    This function computes the Hamiltonian quaternion product between one or more 
    pairs of quaternions and returns both the resulting quaternion(s) and the 
    Jacobians of the product with respect to each input.

    The Hamiltonian convention is used:
        q = [qw, qx, qy, qz]

    Parameters
    ----------
    q1 : np.ndarray or jax.numpy.ndarray
        Either a (4,) array representing a single quaternion, or an (N, 4) array 
        representing N quaternions to multiply `q2` on the left.
        Must have the same shape as `q2`.

    q2 : np.ndarray or jax.numpy.ndarray
        Either a (4,) array representing a single quaternion, or an (N, 4) array 
        representing N quaternions to multiply on the right of `q1`.
        Must have the same shape as `q1`.

    Returns
    -------
    qn : jax.numpy.ndarray
        The quaternion product `q1 ⊗ q2`.
        - Shape (4,) if both inputs are shape (4,)
        - Shape (N, 4) if both inputs are shape (N, 4)

    Jq1 : jax.numpy.ndarray
        The Jacobian(s) of the quaternion product with respect to `q1`.
        - Shape (4, 4) if a single pair of quaternions
        - Shape (N, 4, 4) for N pairs

    Jq2 : jax.numpy.ndarray
        The Jacobian(s) of the quaternion product with respect to `q2`.
        - Shape (4, 4) if a single pair of quaternions
        - Shape (N, 4, 4) for N pairs
    """
    Jq2 = left_quat_matrix(q1).reshape(-1,4,4)
    Jq1 = right_quat_matrix(q2).reshape(-1,4,4)
    assert Jq2.shape == Jq1.shape
    qn = jnp.einsum('ijk,ki->ij', Jq2, q2.reshape(-1,4).T)
    return qn.squeeze(), Jq1.squeeze(), Jq2.squeeze()

def rvec_to_quat(rvec:ArrayLike, tol=1e-6)->tuple[jnp.ndarray,jnp.ndarray]:
    """
    Convert rotation vector(s) to quaternion(s) and compute their Jacobians.

    The rotation vector parameterizes a rotation by a 3D axis–angle vector:
        rvec = θ * û
    where θ = ||rvec|| is the rotation angle (in radians) and û is the unit axis
    of rotation. The corresponding quaternion is:

        q = [cos(θ/2), sin(θ/2) * û]

    For small angles (‖rvec‖ < tol), a first-order approximation is used:
        q ≈ [1, 0.5 * rvec]

    The Jacobian ∂q/∂rvec is returned for each input.

    Parameters
    ----------
    rvec : np.ndarray or jax.numpy.ndarray
        Rotation vector(s), either of shape:
        - `(3,)` for a single rotation vector, or
        - `(N, 3)` for an array of N rotation vectors.
    tol : float, optional
        Threshold below which the small-angle approximation is applied.
        Default is 1e-12.

    Returns
    -------
    q : jax.numpy.ndarray
        Quaternion(s) corresponding to the input rotation vector(s).
        - Shape `(4,)` for a single rotation vector.
        - Shape `(N, 4)` for N rotation vectors.

    dq_dr : jax.numpy.ndarray
        Jacobian(s) of the quaternion with respect to the rotation vector(s).
        - Shape `(4, 3)` for a single rotation vector.
        - Shape `(N, 4, 3)` for N rotation vectors.
    """

    def _rvec_to_quat_single(rvec, tol=1e-6):
        phi2 = jnp.dot(rvec, rvec)  # squared norm — grad is 2*rvec, finite at zero
        phi = jnp.sqrt(phi2 + 1e-24)  # never exactly zero, grad always finite
        small = phi2 < tol**2

        safe_phi = jnp.where(small, 1.0, phi)

        c = jnp.cos(safe_phi / 2)
        s = jnp.sin(safe_phi / 2)
        axis = rvec / safe_phi  # safe because safe_phi >= 1e-12

        q_regular = jnp.concatenate([jnp.array([c]), s * axis])
        q_small   = jnp.concatenate([jnp.array([1.0]), 0.5 * rvec])
        q = jnp.where(small, q_small, q_regular)

        dqxyz_dr_regular = (s / safe_phi) * jnp.eye(3) + \
                        jnp.outer(rvec, rvec) * (safe_phi * c - 2 * s) / (2 * safe_phi**3)
        dq_dr_regular = jnp.vstack([-0.5 * s * axis, dqxyz_dr_regular])
        dq_dr_small   = jnp.vstack([jnp.zeros((1, 3)), 0.5 * jnp.eye(3)])
        dq_dr = jnp.where(small, dq_dr_small, dq_dr_regular)

        return q, dq_dr
    
    assert rvec.ndim<3
    rvec = jnp.atleast_2d(rvec)  # ensures shape [N,3]
    q, dq_dr = vmap(_rvec_to_quat_single, in_axes=(0, None))(rvec, tol)
    return q.squeeze(), dq_dr.squeeze()

def skew_matrix(x:ArrayLike,y:ArrayLike,z:ArrayLike)->jnp.ndarray:
    """
    Construct skew-symmetric matrix (cross-product matrix) for 3D vector(s).

    Given a 3D vector v = [x, y, z], this function returns the corresponding
    skew-symmetric matrix [v×] such that for any vector w:

        [v×] @ w = v × w

    Parameters
    ----------
    x, y, z : np.ndarray or jax.numpy.ndarray
        Components of one or more 3D vectors. Each may be:
        - A scalar, producing a single 3×3 matrix, or
        - An array of shape (N,), producing an array of N skew-symmetric matrices.

    Returns
    -------
    S : jax.numpy.ndarray
        Skew-symmetric matrix (or matrices):
        - Shape (3, 3) if x, y, z are scalars.
        - Shape (N, 3, 3) if x, y, z are arrays of length N.

    Notes
    -----
    The skew-symmetric matrix [v×] is defined as:

        [v×] = [[  0, -z,  y],
                [  z,  0, -x],
                [ -y,  x,  0]]
    """
    zero = jnp.zeros_like(x)
    return jnp.array([
        [zero, -z, y],
        [z,  zero,-x],
        [-y, x, zero]
    ]).reshape(3,3,-1).transpose(2,0,1).squeeze()

def quat_to_dcm(q:ArrayLike)->tuple[jnp.ndarray,jnp.ndarray]:
    """
    Convert quaternions to direction cosine matrices (DCMs) and compute the Jacobian.

    Computes the 3×3 direction cosine matrix (rotation matrix) corresponding to each
    input quaternion and its derivative with respect to the quaternion elements.

    Parameters
    ----------
    q : np.ndarray or jax.numpy.ndarray
        Either a (N, 4) array of N quaternions or a (4,) array corresponding to a single
        quaternion. Each quaternion is assumed to be ordered as [qw, qx, qy, qz] and
        normalized.

    Returns
    -------
    D : jax.numpy.ndarray
        The direction cosine matrix (DCM) representation of `q`.
        Shape is (N, 3, 3) for multiple quaternions or (3, 3) for a single quaternion.

    dD_dq : jax.numpy.ndarray
        The Jacobian of `D` with respect to `q`.
        Shape is (N, 3, 3, 4) for multiple quaternions or (3, 3, 4) for a single quaternion.
    """
    qw, qx, qy, qz = get_quat_elements(q)
    # get the direct cosine matrix representation of q
    D = jnp.array([
        [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx**2 + qy**2)],
    ]).reshape(3,3,-1).transpose((2,0,1)) # n_inputs x 3 x 3

    # get the jacobian of D w.r.t. the normalized quaternion
    zero = jnp.zeros_like(qw)
    dD_dqw = jnp.array([
        [zero, -2*qz, 2*qy],
        [2*qz, zero, -2*qx],
        [-2*qy, 2*qx, zero]
    ])
    dD_dqx = jnp.array([
        [zero, 2*qy, 2*qz],
        [2*qy, -4*qx, -2*qw],
        [2*qz, 2*qw, -4*qx]
    ])
    dD_dqy = jnp.array([
        [-4*qy, 2*qx, 2*qw],
        [2*qx, zero, 2*qz],
        [-2*qw, 2*qz, -4*qy]
    ])
    dD_dqz = jnp.array([
        [-4*qz, -2*qw, 2*qx],
        [2*qw, -4*qz, 2*qy],
        [2*qx, 2*qy, zero]
    ])
    dD_dq = jnp.array([dD_dqw, dD_dqx, dD_dqy, dD_dqz])
    dD_dq = dD_dq.reshape(4,3,3,-1).swapaxes(0,-1)

    return D.squeeze(), dD_dq.squeeze()

def quat_to_dcm_unsqueeze(q:ArrayLike)->tuple[jnp.ndarray,jnp.ndarray]:
    """
    Convert quaternions to direction cosine matrices (DCMs) with explicit batch dimensions.

    A wrapper around :func:`quat_to_dcm` that ensures the outputs always include a batch
    dimension, even when the input corresponds to a single quaternion.

    Parameters
    ----------
    q : np.ndarray or jax.numpy.ndarray
        Either a (N, 4) array of N quaternions or a (4,) array corresponding to a single
        quaternion. Each quaternion is assumed to be ordered as [qw, qx, qy, qz] and
        normalized.

    Returns
    -------
    D : jax.numpy.ndarray
        The direction cosine matrices of the input quaternions.
        Shape is always (N, 3, 3), where N=1 if a single quaternion was provided.

    dD_dq : jax.numpy.ndarray
        The Jacobians of `D` with respect to `q`.
        Shape is always (N, 3, 3, 4), where N=1 if a single quaternion was provided.
    """
    D, dD_dq = quat_to_dcm(q)
    D = D.reshape(-1,3,3)
    dD_dq = dD_dq.reshape(-1,3,3,4)
    return D, dD_dq

def atan2_jac(y:ArrayLike, x:ArrayLike)->tuple[jnp.ndarray,jnp.ndarray,jnp.ndarray]:
    """
    Compute atan2(y, x) and its partial derivatives.

    Returns both the value of atan2(y, x) and its analytical derivatives
    with respect to y and x. Supports elementwise broadcasting over arrays.

    Parameters
    ----------
    y :  np.ndarray or jax.numpy.ndarray
        Numerator input array.
    x :  np.ndarray or jax.numpy.ndarray
        Denominator input array. Must be broadcast-compatible with `y`.

    Returns
    -------
    f : jax.numpy.ndarray
        The elementwise angle atan2(y, x) in radians.
    ddy : jax.numpy.ndarray
        Partial derivative of f with respect to y.
    ddx : jax.numpy.ndarray
        Partial derivative of f with respect to x.
    """
    f = jnp.arctan2(y, x)
    ddy = x/(x**2 + y**2)
    ddx = -y/(x**2 + y**2)
    return f, ddy, ddx


def quat_to_euler(q:ArrayLike)->tuple[jnp.ndarray,jnp.ndarray]:
    """
    Convert quaternions to ZYX Euler angles (yaw, pitch, roll) and compute the Jacobian.

    Computes the Euler angles corresponding to each input quaternion using the
    intrinsic ZYX rotation convention, along with the analytical Jacobian of the
    Euler angles with respect to the quaternion elements.

    Parameters
    ----------
    q : np.ndarray or jax.numpy.ndarray
        Either a (N, 4) array of N quaternions or a (4,) array corresponding to a single
        quaternion. Each quaternion is assumed to be ordered as [qw, qx, qy, qz] and
        normalized.

    Returns
    -------
    eul : jax.numpy.ndarray
        The Euler angles [yaw, pitch, roll] in radians.
        Shape is (N, 3) for multiple quaternions or (3,) for a single quaternion.

    deul_dq : jax.numpy.ndarray
        The Jacobian of the Euler angles with respect to the quaternion elements.
        Shape is (N, 3, 4) for multiple quaternions or (3, 4) for a single quaternion.

    Notes
    -----
    The conversion follows the intrinsic ZYX rotation sequence, i.e.,
    R = Rz(yaw) * Ry(pitch) * Rx(roll).
    """
    D, dD_dq = quat_to_dcm_unsqueeze(q)
    yaw, ddy, ddx = atan2_jac(D[:,1,0], D[:,0,0])
    dyaw_dq = ddy[:,None] * dD_dq[:,1,0] + ddx[:,None] * dD_dq[:,0,0]

    x = jnp.linalg.norm(D[:,2,1:], axis=-1)
    dx_dD = D[:,2,1:]/x[:,None]
    pitch, ddy, ddx = atan2_jac(-D[:,2,0], x)
    dpitch_dq = -ddy[:,None] * dD_dq[:,2,0] + np.einsum('ij,ijk->ik',ddx[:,None] * dx_dD,dD_dq[:,2,1:])
    roll, ddy, ddx = atan2_jac(D[:,2,1], D[:,2,2])
    droll_dq = ddy[:,None] * dD_dq[:,2,1] + ddx[:,None] * dD_dq[:,2,2]

    eul = jnp.array([yaw, pitch, roll]).T
    deul_dq = jnp.array([dyaw_dq, dpitch_dq, droll_dq]).transpose(1,0,2)
    return eul.squeeze(), deul_dq.squeeze()


def solve_pose_procrustes(
    observed_points:np.ndarray, model_points:np.ndarray, 
    ret_type:str='euler'
)->tuple[np.ndarray,np.ndarray]:
    """
    Solve for the rigid-body pose (rotation and translation) that best aligns 
    a set of 3D model points to observed 3D points using the Procrustes/SVD method.

    This function implements a batch version that can handle multiple sets of 
    observed points at once. It solves the "absolute orientation" problem via SVD.

    Parameters
    ----------
    observed_points : array_like, shape (n_obs, n_points, 3) or (n_points, 3)
        The observed 3D points in world coordinates. Can contain NaNs; rows 
        containing NaNs are ignored.

    model_points : array_like, shape (n_points, 3)
        The corresponding 3D points in the model (object) frame.

    ret_type : {'euler', 'quat'}, default='euler'
        Output format for rotations.
        - 'euler': returns ZYX Euler angles in radians
        - 'quat': returns quaternions in Hamiltonian convention (w,x,y,z)

    Returns
    -------
    tr : ndarray, shape (n_obs, 3) or (3,)
        Estimated translation vector(s) mapping model_points to observed_points.

    rot : ndarray, shape (n_obs, 3) or (n_obs, 4)
        Estimated rotation(s) aligning model_points to observed_points, in 
        the format specified by `ret_type`. Rows corresponding to invalid 
        observations (containing NaNs) are filled with NaNs.

    Notes
    -----
    - The function computes centroids of the model and observed points and 
      subtracts them to isolate rotation.
    - Rotation is estimated using SVD of the cross-covariance matrix.
    - Ensures that resulting rotation matrices are proper (determinant = 1), 
      correcting for reflections if necessary.
    - Translation is computed after rotation as the offset between rotated 
      model centroid and observed centroid.
    - Can handle multiple observations at once; observations containing NaNs 
      are ignored.
    """
    model_points = np.atleast_2d(model_points)
    npt = model_points.shape[0]
    observed_points = observed_points.reshape(-1,npt,3)
    nobs = observed_points.shape[0]

    valid_obs = np.all(~np.isnan(observed_points),axis=(1,2))
    valid_n = valid_obs.sum()
    obs = observed_points[valid_obs].reshape(valid_n,npt,3)

    # estimate centroids
    mu_model = model_points.mean(0)
    mu_obs = obs.mean(1)

    # subtract centroids
    X = (model_points - mu_model[None,:])[None]
    Y = obs - mu_obs[:,None,:]

    # use SVD to solve prosctutes problen
    U, _, Vt = np.linalg.svd(Y.transpose(0,2,1) @ X)
    R = U @ Vt

    # make sure all R are valid rotations (i.e. not reflections)
    for i in range(valid_n):
        if np.linalg.det(R[i]) < 0:
            U[i,:,-1] *= -1
            R[i] = U[i] @ Vt[i]
    
    # get the translation
    tr = np.full((nobs,3),np.nan)
    tr[valid_obs] = mu_obs - (R @ mu_model[None,:,None]).reshape(-1,3)

    #format rotation output
    if ret_type =='euler':
        rot = np.full((nobs,3),np.nan)
        rot[valid_obs] = Rotation.from_matrix(R).as_euler('ZYX')
    elif ret_type=='matrix':
        rot = np.full((nobs,3,3),np.nan)
        rot[valid_obs] = R
    elif ret_type=='rvec':
        rot = np.full((nobs,3),np.nan)
        rot[valid_obs] = Rotation.from_matrix(R).as_rotvec()
    else:
        rot = np.full((nobs,4),np.nan)
        rot[valid_obs] = Rotation.from_matrix(R).as_quat(scalar_first=True)
    return tr.squeeze(), rot.squeeze()