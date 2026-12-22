import numpy as np
from .rotations import (quat_mult, rvec_to_quat, skew_matrix, quat_to_dcm, 
                        quat_to_dcm_unsqueeze, quat_to_euler, solve_pose_procrustes,
                        left_quat_matrix, quat_conj, quat_to_rvec)
from .cam import  project_points, triangulate
from .esEKF import esEKF
from .utils import align_nearest, mahalanobis, concat_params
from jax import numpy as jnp
import jax
from scipy import signal
from scipy import stats
from flax import struct
from typing import Union
import pandas as pd
from abc import abstractmethod

@struct.dataclass(kw_only=True)
class PoseEstimator(esEKF):
    coords: jnp.ndarray
    Ks: jnp.ndarray
    Rs: jnp.ndarray
    ts: jnp.ndarray
    dists: jnp.ndarray

    @classmethod
    @abstractmethod
    def create(cls, coords:np.ndarray, cam_params: list[dict[str,np.ndarray]]):
        """
        """
        pass

    @abstractmethod
    def format_output(
        self, x_hat:np.ndarray, 
        x_nominal:np.ndarray, P_hat:np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        """
        pass


@struct.dataclass(kw_only=True)
class iMEKS(PoseEstimator):
    """
    this class implements an MEKF that operates solely on 
    pixel coordinate observations.

    for a given state vector array, sv, the entries are as follows:

    sv[:3] = p = [x,y,z]            # position
    sv[3:6] = δΘ = [δθx,δθy,δθz]    # attitude error represented as a rotation vector
    sv[6:9] = v = [vx,vy,vz]        # linear velocity
    sv[9:12] = δω = [δωx,δωy,δωz]   # angular velocity error
                       
    the corresponding nominal state array, nom, is as follows:
                       
    nom[:4] = q                     # attitude represented by a unit quaternion
    nom[4:7] = ω                    # angular velocity
    """
    dlc_mahal_thresh: float
    k: float = 0.
    z_t: float = 0.
    v_k: float = 0.3
    w_k: float = 24.

    @property
    def ncams(self):
        return self.Ks.shape[0]
    
    @property
    def n_pts(self):
        return self.coords.shape[0]

    @classmethod
    def create(cls, coords, cam_params, alpha: float = .001, bonferroni: bool = True, **kwargs):
        """
        """
        ncams = len(cam_params)
        Ks, Rs, ts, dists = concat_params(cam_params)
        n_pts = coords.shape[0]
        alpha = alpha/(n_pts*ncams) if bonferroni else alpha
        mahal_thresh = stats.chi2.ppf(1 - alpha, df=2)
        return cls(n_states=12, 
                   n_nominal_states=7,
                   n_obs=n_pts * 2 * ncams,
                   coords= coords,
                   Ks=jnp.array(Ks),
                   Rs=jnp.array(Rs),
                   ts =jnp.array(ts),
                   dists=jnp.array(dists),
                   dlc_mahal_thresh = mahal_thresh,
                   **kwargs)

    def initialize(self, y, u):
        """
        initialize x by minimizing reprojection error to solve explicitly for the 
        state vector in the first frame where all obj points are visible
        """
        all_good = np.all(~np.isnan(y), axis=1)
        if all_good.any():
            first_good = np.where(all_good)[0][0] # identify the first good frame
        else:
            isf = np.isfinite(y.reshape(y.shape[0], -1, len(self.coords),2))[:,:,:,0]
            first_good = np.where((isf.sum(axis=1)>=2).sum(axis=-1)>=3)[0][0]
        # triangulate keypoints on the head in the first good frame
        # and use procrustes superimposition to solve for the initial pose
        Ps = np.array(self.Ks @ jnp.block([self.Rs,self.ts]))
        triang_pts = triangulate(y[first_good].reshape(self.ncams,-1,2),
                    np.array(self.Ks),
                    Ps,np.array(self.dists))
        x, q = solve_pose_procrustes(triang_pts,np.array(self.coords), ret_type = 'quat')
        nom_init = np.array([*q, 0., 0., 0.])
        x_init = np.array([*x] + 9 * [0.])
        P_init = 1e3 * np.eye(self.n_states)

        return x_init, nom_init, P_init

    def reset_errors(self, x, nom, P):
        """
        absorbs error state values into the nominal state vector
        and updates the posterior estimate and covariance accordingly
        """

        # update nominals
        dq, ddq_dr = rvec_to_quat(x[3:6])
        qn,_,_ = quat_mult(nom[:4], dq)
        nom2 = jnp.concatenate((qn, nom[4:] + x[9:12]))

        # reset the error quaternion estimate and get the jacobian
        dq_inv = jnp.array([1,-1,-1,-1]) * dq
        qqn, _, dqn_ddq = quat_mult(dq_inv, dq)
        x2 = x.at[3:6].set(2 * qqn[1:])
        x2 = x2.at[9:12].set(0)

        G = jnp.eye(self.n_states)
        G = G.at[3:6,3:6].set(2 * dqn_ddq[1:] @ ddq_dr)

        P2 = G @ P @ G.T
        return x2, nom2, P2

    def predict(self, sv, nom, P, w, dt = None, u = None, wu = None):
        """
        implements the process model of the filter
        """

        J = jnp.eye(self.n_states)
        J = J.at[2, 2].set(1 - self.k * dt)
        J = J.at[:3, 6:9].set(dt * jnp.eye(3))
        J = J.at[6:9, 6:9].set(jnp.diag(jnp.full(3, 1 - self.v_k * dt)))

        # rotation update
        rvec = nom[4:] * dt
        J = J.at[3:6, 3:6].add(-skew_matrix(*rvec))
        J = J.at[3:6, 9:12].set(jnp.eye(3) * dt)
        J = J.at[9:12, 9:12].set(jnp.diag(jnp.full(3, 1 - self.w_k * dt)))

        svn = J @ sv
        svn = svn.at[2].add(self.z_t * self.k * dt)

        # propagate nominal state
        dq, _ = rvec_to_quat(rvec)
        nom_quat, _, _ = quat_mult(nom[:4], dq)
        nom2 = jnp.concatenate([nom_quat, (1 - self.w_k * dt) * nom[4:]])

        Pn = J@P@J.T + w * dt**2
        return svn, nom2, Pn, J

    def prior_offset(self, x_iter, nom_iter, x_prior, nom_prior):
        """The prior expressed in the current iterate's error coordinates (see the base class).
 
        Both states are reset (δΘ = δω = 0): the iterate by reset_errors, the prior because
        the predicted error mean is zero. So each is a point (p, v from sv; q, ω from nom),
        and with right perturbations q ⊗ exp(d) (He et al. 2021, arXiv 2102.03804):
 
            θ_δΘ = log(q_prior* ⊗ q_iter),   θ_δω = ω_iter - ω_prior,   θ_p, θ_v = differences
 
        J is the identity except for the attitude block, by the chain rule through the
        helpers' Jacobians:
 
            J_δΘ = dlog/dq|_{q_prior*⊗q_iter} · L(q_prior*) · L(q_iter) · dexp/dd|_0
                 = J_r(θ_δΘ)^{-1}   (inverse right Jacobian of SO(3))
 
        so only that 3x3 block is inverted.
        """
        theta = x_iter - x_prior                               # p, v (δΘ, δω entries are 0 - 0)
 
        q_iter = nom_iter[:4]
        q_rel, _, dqrel_dqi = quat_mult(quat_conj(nom_prior[:4])[0], q_iter)   # L(q_prior*)
        rvec, dr_dq = quat_to_rvec(q_rel)
        theta = theta.at[3:6].set(rvec)
        theta = theta.at[9:12].set(nom_iter[4:7] - nom_prior[4:7])
 
        dqi_dd = left_quat_matrix(q_iter) @ rvec_to_quat(jnp.zeros(3, dtype=q_iter.dtype))[1]
        J_att = dr_dq @ dqrel_dqi @ dqi_dd
 
        Jinv = jnp.eye(self.n_states).at[3:6, 3:6].set(jnp.linalg.inv(J_att))
        return -Jinv @ theta, Jinv

    def _batch_observe_dlc(self, sv, nom):
        n_inputs = sv.shape[0]
        p = sv[:,:3]
        dq, ddq_dr = rvec_to_quat(sv[:,3:6])
        q, _, dq_ddq = quat_mult(nom[:,:4], dq) # applying dq in body reference frame
        dx_dx = jnp.zeros((n_inputs, 7,6))
        dx_dx = dx_dx.at[:,:3,:3].set(jnp.tile(np.eye(3), (n_inputs, 1, 1)))
        dq_dr = jnp.einsum('ijk,ikl->ijl', dq_ddq.reshape(-1,4,4), ddq_dr.reshape(-1,4,3))
        dx_dx = dx_dx.at[:,3:,3:].set(dq_dr)

        def _project(K,R,t,dist):
            _obs, _jacs = project_points(p,q, self.coords,K,R,t,dist)
            _jacs = jnp.einsum('ijk,ikl->ijl', _jacs, dx_dx)
            return _obs, _jacs
        
        obs, jacs = jax.vmap(_project, in_axes=0,out_axes=1)(self.Ks,self.Rs, self.ts, self.dists)
        return obs, jacs, q, dq_dr


    def batch_observe(self, sv, nom):
        """
        implements the observation model of the filter.
        the expected measurement vecor may be constructed by
        taking an len(self.cam_params) x self.n_pts x 2 
        array of pixel coordinates and flattening using 
        row major convention.
        
        the camera dimension should be ordered according to the order of
        cameras in self.cam_params. the order of points in the second dimension
        should mirror the order in self.coords.
        """
        n_inputs = sv.shape[0]
        _obs, _jacs, q, dq_dr = self._batch_observe_dlc(sv, nom)
        obs = _obs.reshape(n_inputs,-1)
        jacs = jnp.zeros((n_inputs, self.n_obs, self.n_states))
        jacs = jacs.at[:,:,:6].set(_jacs.reshape(n_inputs, -1, 6))
        return obs, jacs

    def find_outliers(self, inov_resid, inov_cov, mask):
        """
        Compute Mahalanobis-based outlier mask for DLC xy measurements.

        Parameters
        ----------
        inov_resid : (2*n_pts,) array
            Residuals (measurement - prior mean)
        Sigma : (2*n_pts, 2*n_pts) array
            Prior covariance
        mask : (2*n_pts,) array of bool
            Initial good measurement mask
        chi2_thresh : float
            Chi-squared threshold for rejection
        """
        def extract_block(cov, i):
            return jax.lax.dynamic_slice(cov, (i*2, i*2), (2,2))
            
        sigmas = jax.vmap(lambda i: extract_block(inov_cov, i))(jnp.arange(self.n_pts * self.ncams))
        d2 = jax.vmap(mahalanobis)(inov_resid.reshape(-1,2), sigmas)
        d2 = jnp.where(jnp.isfinite(d2), d2, jnp.inf)
        return mask & jnp.repeat(d2 < self.dlc_mahal_thresh,2)
    
    def format_output(self, x, nom, P):
        """
        reformat the filter output in terms of 
        ZYX euler angles and corresponding covariances 

        Args:
            x: np.ndarray
                [n_inputs x 15] posterior state estimates
            nom: np.ndarray
                [n_inputs x 7] corresponding nominal states
            P: np.ndarray
                [n_inputs x 15 x 15] posterior estimate covariances
        Returns:
            p: np.ndarray
                [n_inputs x 3] position of the rigid body
            Pr: np.ndarray
                [n_inputs x 3 x 3] covariance of the position estimate
            quat: np.ndarray
                [n_inputs x 4] orientation of the body expressed as a quaternion
            Prot: np.ndarray
                [n_inputs x 4 x 4] covariance of the quaternion
        """
        x2, nom2, P2 = jax.vmap(self.reset_errors)(x,nom,P)
        p, Pr = x2[:,:3], P2[:,:3,:3]
        quats, Prot = nom2[:,:4], P2[:,3:6,3:6]
        Pr = (Pr + Pr.transpose(0,2,1))/2
        Prot = (Prot + Prot.transpose(0,2,1))/2
        return p, Pr, quats, Prot
    
    @staticmethod
    def format_input(
        y: np.ndarray,
        t: np.ndarray,
        dlc_vars: Union[list[float], float] = 4.,
        var_mult: float = 0.,
        medfilt_window: int = 5, 
        outlier_thresh: float = 25, 
        score_thresh: float = 0.5,
        min_pt: int = 1,
        weigh_confidence: bool = True)->tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        """
        ncam, n, nbp,_ = y.shape
        assert t.size == n
        yn = y[:,:,:,:2].copy()
        l = y[:,:,:,-1].copy()
        med = signal.medfilt(yn, (1,medfilt_window,1,1))
        yn[np.abs(yn - med)>outlier_thresh] = np.nan
        yn[l<score_thresh] = np.nan
        yn[np.isnan(yn[:,:,:,0])] = np.nan
        yn[np.isnan(yn[:,:,:,1])] = np.nan
        yn[(~np.isnan(yn[:,:,:,0])).sum(axis=2)<min_pt] = np.nan
        yn = yn.swapaxes(0,1).reshape(n,-1)
        if not isinstance(dlc_vars,(list,tuple)):
            assert isinstance(dlc_vars, (float, int))
            dlc_vars = (dlc_vars,)*nbp
        if len(dlc_vars)!=ncam*nbp:
            dlc_vars = dlc_vars * ncam
        dlc_vars = np.array(dlc_vars).repeat(2)
        R = np.tile(np.diag(dlc_vars), (n,1,1))
        if weigh_confidence:
            l = np.repeat(l,2,axis=-1).swapaxes(0,1).reshape(n,-1,1)
            R = np.nan_to_num(R/l)
        R = R + var_mult * (np.isnan(yn).sum(axis=-1)/2)[:,None,None] * np.eye(R.shape[1])
        return yn, t, R
    
    @staticmethod
    def format_ensemble_input(
        y: np.ndarray, t: np.ndarray, 
        R_min: Union[np.ndarray, float] = 4.,  
        weigh_confidence: bool = False, 
        agg_method: str = 'median',
        drop_low_lik: bool = True,
        medfilt_window: int = 5, 
        outlier_thresh: float = 25, 
        score_thresh: float = 0.5,
        min_pt: int = 1)-> tuple[np.ndarray,np.ndarray,np.ndarray]:
        """
        
        """
        _,ncam,n,nbp,_ = y.shape
        obs_dim = np.prod([ncam,nbp,2])
        assert t.size == n
        xys = y[:,:,:,:,:2].copy()
        ls = y[:,:,:,:,-1].copy()
        mean_lik = np.nanmean(ls, axis=0)
        ens_var = np.nanvar(xys, axis=0)
        if weigh_confidence:
            ens_var = ens_var/np.expand_dims(mean_lik,-1)
        if isinstance(R_min, (float,int)):
            R_min = R_min * np.eye(obs_dim)
        R = np.nan_to_num(R_min.reshape(1,obs_dim,obs_dim) + np.stack([np.diag(i) for i in ens_var.swapaxes(0,1).reshape(n,-1)]))
        if agg_method=='median':
            yn = np.nanmedian(xys,axis=0)
        elif agg_method=='mean':
            yn = np.nanmean(xys,axis=0)
        else:
            raise ValueError(f'Unrecognized agg_method: "{agg_method}"')
        med = signal.medfilt(yn, (1,medfilt_window,1,1))
        yn[np.abs(yn - med)>outlier_thresh] = np.nan
        if drop_low_lik:
            yn[mean_lik<score_thresh] = np.nan
        yn[np.isnan(yn[:,:,:,0])] = np.nan
        yn[np.isnan(yn[:,:,:,1])] = np.nan
        yn[(~np.isnan(yn[:,:,:,0])).sum(axis=2)<min_pt] = np.nan
        yn = yn.swapaxes(0,1).reshape(n,-1)
        return yn,t,R

    @staticmethod
    def approx_head_model(y, cam_params,score_thresh=.5):
        from scipy.spatial.transform import Rotation
        #unpack camera params
        Ks, Rs, ts, dists = concat_params(cam_params)
        Ps = Ks @ np.block([Rs, ts])
        ncams = len(cam_params)

        #unpack dlc estimates and mask lowlikelihood events
        y2d = y[:,:,:,:2].copy()
        y2d[y[:,:,:,-1]<score_thresh] = np.nan
        n = y.shape[1]

        # triangulate 
        y3d = triangulate(y2d.reshape(ncams,-1,2), Ks, Ps, dists).reshape(n,-1,3)
        y3d = y3d[np.isfinite(y3d).all(axis=(1,2))] # subset on valid estimates
        y3d_cent = y3d - y3d.mean(axis=1)[:,None] # center 3d points

        # find a representative frame where the pairwise distances between
        # key points is closest to the median
        pairwise_dist = np.linalg.norm(y3d[:,:,None] - y3d[:,None],axis=-1)
        ref_idx = np.argmin(np.linalg.norm(pairwise_dist - np.median(pairwise_dist,axis=0)[None],axis=(1,2),ord='fro'))

        # solve for pose relative to reference frame
        _,R=solve_pose_procrustes(y3d_cent,y3d_cent[ref_idx], ret_type='matrix')

        # get the median pitch pose w.r.t. the reference frame and correct the reference by this
        eul=Rotation.from_matrix(R).as_euler('ZYX')
        R_corr = Rotation.from_euler('ZYX',np.median(eul,axis=0)).as_matrix()
        ref = (R_corr@y3d_cent[ref_idx].T).T
        return ref


@struct.dataclass(kw_only=True)
class iMEKSAcc(iMEKS):
    """
    This class implements an MEKF that integrates
    pixel coordinate observations wih accelerometer measurements
    from an IMU rigidly mounted to the tracked body. Accerlerometer
    readings are low pass filtered in `format_input` and used
    during the update step as bias corrupted measurements of the gravitational
    acceleration vector in the body frame. The accelerometer bias is estimated
    in the filter as well.

    for a given state vector array, sv, the entries are as follows:

    sv[:3] = p = [x,y,z]                    # position
    sv[3:6] = δΘ = [δθx,δθy,δθz]            # attitude error represented as a rotation vector
    sv[6:9] = v = [vx,vy,vz]                # linear velocity
    sv[9:12] = δω = [δωx,δωy,δωz]           # angular velocity error
    sv[12:15] = b_a = [b_ax, b_ay, b_az]    # accelerometer bias
                       
    the corresponding nominal state array, nom, is as follows:
                       
    nom[:4] = q                     # attitude represented by a unit quaternion
    nom[4:7] = ω                    # angular velocity
    """
    acc_mahal_thresh: float
    true_pos: jnp.ndarray

    @property
    def n_obs_cam(self):
        return self.ncams * self.n_pts * 2

    @classmethod
    def create(cls, coords, cam_params, alpha: float = .001, bonferroni: bool = True, true_pos = jnp.zeros(3), **kwargs):
        ncams = len(cam_params)
        Ks, Rs, ts, dists = concat_params(cam_params)
        n_pts = coords.shape[0]
        alpha = alpha/(n_pts*ncams + 1) if bonferroni else alpha
        dlc_mahal_thresh = stats.chi2.ppf(1 - alpha, df=2)
        acc_mahal_thresh = stats.chi2.ppf(1 - alpha, df=3)
        return cls(n_states=15, 
                   n_nominal_states=7,
                   n_obs=n_pts * 2 * ncams + 3,
                   coords=coords,
                   Ks=jnp.array(Ks),
                   Rs=jnp.array(Rs),
                   ts =jnp.array(ts),
                   dists=jnp.array(dists),
                   dlc_mahal_thresh = dlc_mahal_thresh,
                   acc_mahal_thresh = acc_mahal_thresh,
                   true_pos = jnp.array(true_pos),
                   **kwargs)


    def initialize(self, y, u):
        """
        initialize x by minimizing reprojection error to solve explicitly for the 
        state vector in the first frame where all obj points are visible
        """
        all_good = np.all(~np.isnan(y[:,:-3]), axis=1)
        ngood = all_good.sum()         
        # triangulate keypoints in frames where all points are visible
        # and solve for pose
        Ps = np.array(self.Ks @ jnp.block([self.Rs,self.ts]))
        yg = y[all_good,:-3].reshape(ngood,self.ncams,-1,2).swapaxes(0,1).reshape(self.ncams,-1,2)
        triang_pts = triangulate(yg,
                    np.array(self.Ks),
                    Ps,np.array(self.dists)).reshape(ngood,-1,3)
        x, q = solve_pose_procrustes(triang_pts,np.array(self.coords), ret_type = 'quat')

        # initialize x and q with the first such pose
        x_init = x[0]
        q_init = q[0]

        # approximate mean accelerometer bias using these poses
        D,_ = quat_to_dcm_unsqueeze(q)
        ba_init = np.nanmean(y[all_good,-3:] + D[:,-1],axis=0)

        nom_init = np.array([*q_init, 0., 0., 0.])
        x_init = np.array([*x_init] + 9 * [0.] + [*ba_init])
        P_init = 1e3 * np.eye(self.n_states)

        return x_init, nom_init, P_init


    def batch_observe(self, sv, nom):
        """
        implements the observation model of the filter.
        the expected measurement vecor may be constructed by
        taking an len(self.cam_params) x self.n_pts x 2 
        array of pixel coordinates and flattening using 
        row major convention then appending the accelerometer
        readings [ax,ay,az] to the end.
        
        the camera dimension should be ordered according to the order of
        cameras in self.cam_params. the order of points in the second dimension
        should mirror the order in self.coords.
        """

        n_inputs = sv.shape[0]
        _obs, _jacs, q, dq_dr = self._batch_observe_dlc(sv, nom)
        obs = jnp.zeros((n_inputs, self.n_obs))
        obs = obs.at[:,:self.n_obs_cam].set(_obs.reshape(n_inputs,-1))
        jacs = jnp.zeros((n_inputs, self.n_obs, self.n_states))
        jacs = jacs.at[:,:self.n_obs_cam,:6].set(_jacs.reshape(n_inputs, -1, 6))

        D, dD_dq = quat_to_dcm_unsqueeze(q)
        obs = obs.at[:,self.n_obs_cam:].set(sv[:,12:15] - D[:,2])
        jacs = jacs.at[:,self.n_obs_cam:,3:6].set(jnp.einsum('ijk,ikl->ijl',-dD_dq[:,2],dq_dr))
        jacs = jacs.at[:,self.n_obs_cam:,12:15].set(jnp.eye(3))
        return obs, jacs

    def find_outliers(self, inov_resid, inov_cov, mask):
        """
        Compute Mahalanobis-based outlier mask for DLC xy measurements.
        """
        # handle accelerometer measurements
        d2_acc = mahalanobis(inov_resid[-3:], inov_cov[-3:,-3:])
        acc_valid = jnp.where(jnp.isfinite(d2_acc), d2_acc, jnp.inf) < self.acc_mahal_thresh
        acc_mask = jnp.full(3, acc_valid)
        dlc_mask = super().find_outliers(inov_resid[:self.n_obs_cam], 
                                         inov_cov[:self.n_obs_cam,:self.n_obs_cam], 
                                         mask[:self.n_obs_cam])

        return mask & jnp.concatenate([dlc_mask, acc_mask])

    @staticmethod
    def format_acc_data(
        y_dlc: np.ndarray, 
        t_dlc:np.ndarray, 
        R_dlc:np.ndarray,
        acc: np.ndarray, 
        acc_ts: np.ndarray,
        acc_var_floor:float = .1,
        acc_var_scale:float = .1,
        acc_var_win:float = 2.,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        """
        # subset imu data on relevant timepoints
        fs_acc = 1/np.median(np.diff(acc_ts))
        mask = (acc_ts >= t_dlc[0]) & (acc_ts <= t_dlc[-1])
        acc = acc[mask]
        acc_ts = acc_ts[mask]

        # align vid data to imu timestamps
        t_dlc2 = align_nearest(acc_ts, t_dlc)
        t = np.union1d(acc_ts, t_dlc2)

        # construct measure and control arrays
        n = t.size
        nobs_dlc = y_dlc.shape[1]
        nobs = nobs_dlc+3
        y = np.full((n,nobs), np.nan)
        R = np.zeros((n,nobs,nobs))

        # fill dlc data
        dlc_mask = np.isin(t,t_dlc2)
        y[dlc_mask,:nobs_dlc] = y_dlc
        R[dlc_mask,:nobs_dlc, :nobs_dlc] = R_dlc
        
        # fill with imu data
        # low pass filter accelerometer
        b, a = signal.butter(2, 2, btype='lowpass', fs = fs_acc)
        acc_filled = np.stack([pd.Series(i).ffill().bfill().values for i in acc.T]).T
        acc_filt = signal.filtfilt(b, a, acc_filled, axis=0)
        acc_var = np.array([
            pd.Series(i).rolling(window=int(fs_acc*acc_var_win)).var().ffill().bfill().values
        for i in acc_filt.T]).T

        acc_mask = np.isin(t,acc_ts)
        y[acc_mask,-3:] = acc_filt
        R[acc_mask,-3:,-3:] = np.stack([np.diag(i) + acc_var_floor * np.eye(3) 
                                        for i in acc_var_scale * acc_var])
        y = y[dlc_mask]
        t = t[dlc_mask]
        R = R[dlc_mask]
        return y, t, R


    @staticmethod
    def format_input(
        y:np.ndarray, 
        t:np.ndarray, 
        acc:np.ndarray,
        acc_ts:np.ndarray,
        acc_var_floor:float = .1,
        acc_var_scale = .1,
        acc_var_win = 2.,
        **kwargs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        """
        # format dlc data
        y_dlc, t_dlc, R_dlc = iMEKS.format_input(y, t, **kwargs)
        return iMEKSAcc.format_acc_data(
            y_dlc, t_dlc, R_dlc, acc, acc_ts,
            acc_var_floor = acc_var_floor,
            acc_var_scale = acc_var_scale,
            acc_var_win = acc_var_win
        )

    @staticmethod
    def format_ensemble_input(
        y: np.ndarray, t: np.ndarray, 
        acc:np.ndarray,
        acc_ts:np.ndarray,
        acc_var_floor:float = .1,
        acc_var_scale:float = .1,
        acc_var_win:float = 2.,
        **kwargs)-> tuple[np.ndarray,np.ndarray,np.ndarray]:
        """
        """
        y_dlc, t_dlc, R_dlc = iMEKS.format_ensemble_input(y, t, **kwargs)
        return iMEKSAcc.format_acc_data(
            y_dlc, t_dlc, R_dlc, acc, acc_ts,
            acc_var_floor = acc_var_floor,
            acc_var_scale = acc_var_scale,
            acc_var_win = acc_var_win
        )

    
    def format_output(self, x, nom, P):
        """
        reformat the filter output in terms of 
        ZYX euler angles and corresponding covariances 

        Args:
            x: np.ndarray
                [n_inputs x 15] posterior state estimates
            nom: np.ndarray
                [n_inputs x 7] corresponding nominal states
            P: np.ndarray
                [n_inputs x 15 x 15] posterior estimate covariances
            true_pos: np.ndarray
                [3] position of the body of interest w.r.t the 
                origin of the IMU reference frame
        Returns:
            p: np.ndarray
                [n_inputs x 3] position of the rigid body
            Pr: np.ndarray
                [n_inputs x 3 x 3] covariance of the position estimate
            quats: np.ndarray
                [n_inputs x 4] orientation of the body expressed in unit quaternions (hamiltonian convention)
            Prot: np.ndarray
                [n_inputs x 3 x 3] covariance of ...
        """

        from .rotations import left_quat_matrix
        x2, nom2, P2 = jax.vmap(self.reset_errors)(x,nom,P)
        quats, Prot = nom2[:,:4], P2[:,3:6,3:6]
        dq_dr = 0.5 * left_quat_matrix(quats).reshape(-1,4,4)[:,:,1:]
        
        D, dD_dq = quat_to_dcm_unsqueeze(quats)
        p = x2[:,:3]
        p = jnp.einsum('ijk,k->ij', D, self.true_pos) + p
        dh_dq = jnp.einsum('ijkl,k->ijl', dD_dq, self.true_pos)
        dh_dr = jnp.einsum('ijk,ikl->ijl', dh_dq, dq_dr)
        dh_dp = jnp.tile(np.eye(3), (dh_dr.shape[0],1,1))
        dh_dx = jnp.concatenate((dh_dp, dh_dr), axis=-1)
        Pr = jnp.einsum('ijk,ikl,iml->ijm',dh_dx, P2[:,:6,:6], dh_dx)

        Pr = (Pr + Pr.transpose(0,2,1))/2
        Prot = (Prot + Prot.transpose(0,2,1))/2
        return p, Pr, quats, Prot