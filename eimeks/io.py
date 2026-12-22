from .utils import fuzzy_concat
import os
import pandas as pd
import numpy as np
import toml
import cv2 as cv
from dataclasses import dataclass, field, fields, replace
from functools import cached_property


def load_calibrations(
    source: dict|str|os.PathLike,
    cams: list[str] | tuple[str] | None = None
)->tuple[list[dict[str, np.ndarray]], list[str]]:
    """
    Load camera calibration parameters from an Anipose style 
    calibration.toml file.

    The TOML file is expected to contain one entry per camera, each with:
        - 'name'        : camera identifier (string)
        - 'matrix'      : (3, 3) intrinsic matrix
        - 'distortions' : distortion coefficients (length 4 or 5)
        - 'rotation'    : Rodrigues rotation vector (length 3)
        - 'translation' : translation vector (length 3)

    The Rodrigues rotation vector is converted to a (3, 3) rotation matrix
    using `cv.Rodrigues`. The translation vector is reshaped to (3, 1).

    Parameters
    ----------
    fpath : os.PathLike
        Path to the TOML calibration file.

    cams : list of str, optional
        Subset of camera names to return, in desired order. If None,
        all cameras found in the file are returned in file order.

    Returns
    -------
    list of dict[str, np.ndarray]
        A list of camera parameter dictionaries, one per camera, each with:
            - 'K'   : (3, 3) intrinsic matrix
            - 'dist': (D,) distortion coefficients
            - 'R'   : (3, 3) rotation matrix (world → camera)
            - 't'   : (3, 1) translation vector (world → camera)
        The order matches `cams` if provided. Otherwise, the
        order of cameras in the calibration file is used.
    """
    if isinstance(source, (str, os.PathLike)):
        src_file = source
        with open(src_file, 'r') as f:
            source = toml.load(f)
    cal = {
        v['name']: {
            'K': np.array(v['matrix']),
            'dist': np.array(v['distortions']),
            'R': cv.Rodrigues(np.array(v['rotation']))[0],
            't': np.array(v['translation']).reshape((3,1))
        } for v in source.values()
    }
    if cams is None:
        cams = list(cal.keys())
    return [cal[c] for c in cams], list(cams)


def load_dlc_files(
    files: dict[str, os.PathLike],
    timestamps: dict[str, np.ndarray|os.PathLike],
    cams: list[str] | tuple[str] | None = None
)-> tuple[np.ndarray,np.ndarray]:
    """
    Load DeepLabCut (DLC) prediction files and attach timestamps.

    Each DLC file is read from an HDF5 file and assumed to have a
    multi-level column index. The top scorer level is dropped.
    Timestamps are assigned to the DataFrame index either from a NumPy
    array or loaded from disk.

    Rows with null timestamps are removed.

    Parameters
    ----------
    files : dict[str, os.PathLike]
        Mapping from camera name to DLC .h5 file path.

    timestamps : dict[str, np.ndarray or os.PathLike]
        Mapping from camera name to timestamps. Each value is either:
            - a NumPy array of shape (T,)
            - a file path to a .npy file containing timestamps

    cams : list of str, optional
        Subset of camera names to load, in desired order.
        If None, cameras are loaded in sorted order of `files.keys()`.

    Returns
    -------
    list of pandas.DataFrame
        List of DLC DataFrames, one per camera, ordered according to `cams`.
        Each DataFrame:
            - has timestamps as its index
            - has scorer level removed from columns
            - excludes rows with null timestamps
    """
    if cams is None:
        cams = sorted(list(files.keys()))
    dfs = []
    for cam in cams:
        df = pd.read_hdf(files[cam]).droplevel(0,axis=1)
        if isinstance(timestamps[cam], (str, os.PathLike)):
            df.index = np.load(timestamps[cam])
        elif isinstance(timestamps[cam], np.ndarray):
            df.index = timestamps[cam]
        else:
            raise ValueError
        df = df.loc[~df.index.isnull()]
        dfs.append(df)
    return dfs
    

def load_dlc(
    *, bodyparts: list[str] | tuple[str],
    files: dict[str, os.PathLike] | None = None,
    timestamps: dict[str, np.ndarray|os.PathLike] | None = None,
    dfs: dict[str, pd.DataFrame] | None = None,
    tolerance: float | None = None,
    cams: list[str] | tuple[str] | None = None
)-> tuple[np.ndarray,np.ndarray]:
    """
    Load and temporally align DeepLabCut predictions across cameras.

    Data can be provided either as file paths (`files` + `timestamps`)
    or as preloaded DataFrames (`dfs`). Per-camera DataFrames are
    concatenated using `fuzzy_concat`, allowing approximate timestamp
    matching within a specified tolerance.

    The output is a 4D array containing (x, y, likelihood) values
    for each camera, timepoint, and bodypart.

    Parameters
    ----------
    bodyparts : list of str
        List of bodypart names to extract.

    files : dict[str, os.PathLike], optional
        Mapping from camera name to DLC .h5 file path.
        Must be provided if `dfs` is None.

    timestamps : dict[str, np.ndarray or os.PathLike], optional
        Mapping from camera name to timestamps.
        Required if `files` is provided.

    dfs : dict[str, pandas.DataFrame], optional
        Preloaded DLC DataFrames keyed by camera name.
        Used instead of `files`/`timestamps` if provided.

    tolerance : float, optional
        Maximum time difference (in same units as timestamps) allowed
        when aligning frames across cameras via `fuzzy_concat`.

    cams : list of str, optional
        Subset and ordering of cameras to use. If None, cameras are
        inferred from `files` or `dfs`.

    Returns
    -------
    y : np.ndarray, shape (N_cam, N_time, N_bodyparts, 3)
        Stacked DLC predictions:
            y[..., 0] = x coordinate
            y[..., 1] = y coordinate
            y[..., 2] = likelihood

    t : np.ndarray, shape (N_time,)
        Common aligned timestamps.
    """

    assert (files is not None) or (dfs is not None)
    if files is not None:
        all_dfs = load_dlc_files(files, timestamps, cams=cams)
    else:
        if cams is None:
            cams = sorted(list(dfs.keys()))
        all_dfs = [] 
        for cam in cams:
            df = dfs[cam].copy()
            all_dfs.append(df)

    ncam = len(all_dfs)
    cams = list(range(ncam))
    df = fuzzy_concat({i:v for i,v in enumerate(all_dfs)}, tolerance=tolerance).sort_index()
    
    nbp = len(bodyparts)
    t = df.index.to_numpy()
    n = t.size

    y = np.empty((ncam,n,nbp,3))
    y[:,:,:,:2] = df.loc[:,(cams, bodyparts,['x','y'])].values.reshape(n,ncam,-1,2).transpose(1,0,2,3)
    y[:,:,:,-1] =  df.loc[:,(cams, bodyparts,'likelihood')].values.reshape(n,ncam,-1).transpose(1,0,2)

    return y, t

def load_dlc_ensemble(
    *, bodyparts: list[str] | tuple[str],
    files: list[dict[str, os.PathLike]] | None = None,
    timestamps: list[dict[str, np.ndarray|os.PathLike]] | None = None,
    dfs: list[dict[str, pd.DataFrame]] | None = None,
    tolerance: float | None = None,
    cams: list[str] | tuple[str] | None = None
)-> tuple[np.ndarray,np.ndarray]:
    """
    Load and stack multiple DeepLabCut ensembles.

    This function calls `load_dlc` multiple times (e.g., for different
    trained networks or bootstrap ensembles) and stacks the resulting
    predictions along a new leading axis.

    All ensembles must produce identical aligned timestamps.

    Parameters
    ----------
    bodyparts : list of str
        List of bodypart names to extract.

    files : list of dict[str, os.PathLike], optional
        List of per-ensemble file dictionaries, each mapping camera
        name to DLC .h5 file path.

    timestamps : list of dict[str, np.ndarray], optional
        List of per-ensemble timestamp dictionaries.

    dfs : list of dict[str, pandas.DataFrame], optional
        List of per-ensemble preloaded DataFrame dictionaries.
        Used instead of `files`/`timestamps` if provided.

    tolerance : float, optional
        Maximum timestamp mismatch allowed during alignment.

    cams : list of str, optional
        Subset and ordering of cameras to use.

    Returns
    -------
    ys : np.ndarray, shape (N_ensemble, N_cam, N_time, N_bodyparts, 3)
        Stacked ensemble predictions.

    t : np.ndarray, shape (N_time,)
        Common aligned timestamps shared across ensembles.

    Raises
    ------
    AssertionError
        If ensembles do not produce identical aligned timestamps.
    """
    ys = []
    ts = []
    assert (files is not None) or (dfs is not None)
    if files is not None:
        dfs = [None] * len(files)
    else:
        files = [None] * len(dfs)
        timestamps = [None] * len(dfs)

    for i,j,k in zip(files, timestamps, dfs):
        y, t = load_dlc(files = i, timestamps=j,dfs = k,
                        bodyparts=bodyparts,
                        tolerance=tolerance,
                        cams=cams)
        ys.append(y)
        ts.append(t)

    ys = np.stack(ys)
    ts = np.stack(ts)
    assert (ts[1:] == ts[0][None,:]).all()
    t = ts[0]
    return ys, t


@dataclass(frozen=True, kw_only=True)
class ConfidenceSettings:
    pos_thresh: float = 10
    rot_thresh: float = np.radians(15)
    m: float = 12
    chunk: float = 5_000
    break_ties: bool = False

def _safe_eigvalsh(cov):
    """Eigenvalues of each covariance in a (T, d, d) stack; NaN rows where they can't be computed."""
    cov = np.asarray(cov, dtype=float)
    lam = np.full(cov.shape[:2], np.nan)
    ok = np.isfinite(cov).all(axis=(1, 2))
    if not ok.any():
        return lam
    c = cov[ok]
    c = 0.5 * (c + c.swapaxes(1, 2))                    # remove numerical asymmetry
    try:
        lam[ok] = np.linalg.eigvalsh(c)
    except np.linalg.LinAlgError:                       # rare: fall back frame by frame
        idx = np.flatnonzero(ok)
        for i, ci in zip(idx, c):
            try:
                lam[i] = np.linalg.eigvalsh(ci)
            except np.linalg.LinAlgError:
                pass                                    # leave this frame as NaN
    return lam

def tolerance_prob(cov, tol, m=12, chunk=5_000, break_ties=False):
    """P(||x|| < tol) for x ~ N(0, cov), cov (T, d, d), via 2**m scrambled Sobol samples.

    Frames with non-finite covariances, or whose eigenvalues can't be computed, return NaN.
    With break_ties=True, frames where every sample falls inside the tolerance (score 1) are
    placed in (1 - 1/N, 1), ordered by their largest eigenvalue relative to tol**2, so that
    rankings (e.g. for ROC curves) are not tied. This depends only on each frame's own covariance.
    """
    from scipy.stats import norm, qmc
    cov = np.asarray(cov, dtype=float)
    z2 = norm.ppf(qmc.Sobol(cov.shape[1], scramble=True, seed=0).random_base2(m)) ** 2   # (N, d)
    lam = np.clip(_safe_eigvalsh(cov), 0, None)        # ascending; NaN rows stay NaN
    out = np.full(len(cov), np.nan)
    valid = np.flatnonzero(np.isfinite(lam).all(axis=1))
    for s in range(0, valid.size, chunk):
        j = valid[s:s + chunk]
        out[j] = ((lam[j] @ z2.T) < tol ** 2).mean(1)

    if break_ties:
        sat = out == 1                                   # NaN frames are excluded automatically
        x = lam[sat, -1] / tol ** 2                      # largest eigenvalue relative to tolerance
        out[sat] = 1 - (x / (1 + x)) / z2.shape[0]       # within (1 - 1/N, 1), increasing spread -> lower
    return out

@dataclass(frozen=True, kw_only=True)
class iMEKSResult:
    pos: np.ndarray
    quat: np.ndarray
    t: np.ndarray
    coords: np.ndarray
    bodyparts: list
    P_pos: np.ndarray
    P_rot: np.ndarray
    conf_settings: ConfidenceSettings = field(default_factory=ConfidenceSettings)

    def __post_init__(self):
        if self.pos.ndim != 2:
            raise ValueError("pos must be a 2D array")
        if self.pos.shape[0] != self.t.size:
            raise ValueError("pos and t must have the same number of timepoints")
        if self.pos.shape[1] != 3:
            raise ValueError("pos must have shape (n,3)")
        if self.quat.ndim != 2:
            raise ValueError("quat must be a 2D array")
        if self.quat.shape[1] != 4:
            raise ValueError("quat must have shape (n,4)")
        if self.quat.shape[0] != self.t.size:
            raise ValueError("quat and t must have the same number of timepoints")
        if self.P_pos.ndim != 3:
            raise ValueError("P_pos must be a 3D array")
        if self.P_pos.shape[1:] != (3,3):
            raise ValueError("P_pos must have shape (n,3,3)")
        if self.P_pos.shape[0] != self.t.size:
            raise ValueError("P_pos and t must have the same number of timepoints")
        if self.P_rot.ndim != 3:
            raise ValueError("P_rot must be a 3D array")
        if self.P_rot.shape[1:] != (3,3):
            raise ValueError("P_rot must have shape (n,3,3)")
        if self.P_rot.shape[0] != self.t.size:
            raise ValueError("P_rot and t must have the same number of timepoints")
        for f in ("pos", "quat", "t", "coords", "P_pos", "P_rot"):
            getattr(self, f).setflags(write=False)
    
    @classmethod
    def load(cls, data: dict[str,np.ndarray]|str|os.PathLike, 
             config: dict|str|os.PathLike,
             pos_thresh: float = 10, rot_thresh: float = np.radians(15),
             m: float = 12, chunk: float=5_000, break_ties=False):
        """
        
        load the results of pose estimation from a file or dictionary, along with the configuration used to run iMEKS.
        Parameters:
        ----------- 
        data: dict or str or os.PathLike
            either a dictionary containing the keys 'pos', 'quat', 't', 'P_pos', and 'P_rot', or a path to a .npz file containing these arrays.
        config: dict or str or os.PathLike
            either a dictionary containing the configuration used to run iMEKS, or a path to a
            configuration file in the same format as the one used to run iMEKS. This is used to 
            extract the coordinates and bodyparts for the results, which are needed for downstream analysis and visualization.
        pos_entropy_range: tuple of (float, float), optional
            if provided, these ranges will be used to compute the confidence values for the position estimates. 
            If not provided, the confidence values will be computed using the 5th and 95th percentiles of the entropy values across timepoints.
        rot_entropy_range: tuple of (float, float), optional
            if provided, these ranges will be used to compute the confidence values for the orientation estimates. 
            If not provided, the confidence values will be computed using the 5th and 95th percentiles of the entropy values across timepoints.

        """
        from .config import runConfig
        cfg = runConfig.read_config(config)
        obs = cfg['obs']
        coords = obs.coords

        if isinstance(data, (str, os.PathLike)):
            data: dict[str,np.ndarray] = np.load(data)

        return cls(
            pos=data['pos'],
            quat=data['quat'],
            t=data['t'],
            coords = coords,
            bodyparts = obs.bodyparts,
            P_pos=data['P_pos'],
            P_rot=data['P_rot'],
            conf_settings = ConfidenceSettings(
                pos_thresh=pos_thresh,
                rot_thresh=rot_thresh,
                m=m, chunk=chunk, break_ties=break_ties
            )
        )
    
    def __len__(self):
        return self.t.size
    
    @property
    def size(self):
        return len(self)
    
    def __getitem__(self, key):
        data = {}
        for i in fields(self):
            val = getattr(self, i.name)
            if isinstance(val, np.ndarray) and val.shape[0] == self.size:
                data[i.name] = val[key]
            else:
                data[i.name] = val
        return self.__class__(**data)

    def with_confidence_settings(self, **kw):
        return replace(self, conf_settings=replace(self.conf_settings, **kw))


    def subset_time(self, start_time:float, end_time:float):
        """
        return a new iMEKSResult object containing only the timepoints between start_time and end_time (inclusive).
        """
        mask = (self.t >= start_time) & (self.t <= end_time)
        return self[mask]
    
    @cached_property
    def eul(self):
        from .rotations import quat_to_euler
        eul, _ = quat_to_euler(self.quat)
        return np.array(eul).reshape(self.size, 3)

    @cached_property
    def P_eul(self):
        from .rotations import quat_to_euler, left_quat_matrix
        dq_dr = 0.5 * left_quat_matrix(self.quat).reshape(-1,4,4)[:,:,1:]
        _, deul_dq = quat_to_euler(self.quat)
        deul_dr = np.einsum('ijk,ikl->ijl',deul_dq.reshape(-1,3,4), dq_dr)
        P_eul = np.einsum('ijk,ikl,iml->ijm',deul_dr, self.P_rot, deul_dr)
        P_eul = (P_eul + P_eul.transpose(0,2,1))/2
        return P_eul

    @cached_property
    def R(self):
        from scipy.spatial.transform import Rotation
        mask = np.isfinite(self.eul).all(axis=1)
        R = np.zeros((len(self),3,3))
        R[mask] = Rotation.from_euler('ZYX', self.eul[mask]).as_matrix()
        return R

    @cached_property
    def pt3d(self):
        return (self.R @ self.coords.T[None]).swapaxes(1,2) + self.pos[:,None]
    
    
    @staticmethod
    def posterior_diff_entropy(P):
        """
        computes the differential entropy of a set of posterior
        distributions specified by their covariances
        """
        d = P.shape[-1]
        sign, logdet = np.linalg.slogdet(P)
        logdet[sign <= 0] = np.nan
        return 0.5 * (logdet + d * (1 + np.log(2*np.pi)))
    
    @cached_property
    def pos_entropy(self):
        return iMEKSResult.posterior_diff_entropy(self.P_pos)
    
    @cached_property
    def rot_entropy(self):
        return iMEKSResult.posterior_diff_entropy(self.P_rot)
    

    @cached_property
    def pos_confidence(self):
        return tolerance_prob(self.P_pos, self.conf_settings.pos_thresh, 
                              m=self.conf_settings.m, chunk=self.conf_settings.chunk,
                              break_ties=self.conf_settings.break_ties)

    @cached_property
    def rot_confidence(self):
        return tolerance_prob(self.P_rot, self.conf_settings.rot_thresh, 
                              m=self.conf_settings.m, chunk=self.conf_settings.chunk,
                              break_ties=self.conf_settings.break_ties)
    
    @cached_property
    def confidence(self):
        return np.minimum(self.pos_confidence, self.rot_confidence)

    def get_credible_interval(self, alpha=0.05):
        """
        compute the (1-alpha) credible interval for the position and orientation estimates at each timepoint, assuming a Gaussian posterior distribution.
        
        Parameters:
        -----------
        alpha: float, optional
            the desired significance level for the credible interval. For example, alpha=0.05 will
            compute the 95% credible interval.

        Returns:
        --------
        pos_ci: np.ndarray
            an array of shape (n, 2, 3) containing the lower and upper bounds of the credible interval for the position estimates at each timepoint.
            The second dimension corresponds to the lower and upper bounds, and the third dimension corresponds to the x, y, and z coordinates.
        eul_ci: np.ndarray
            an array of shape (n, 2, 3) containing the lower and upper bounds of the credible interval for the orientation estimates (in ZYX euler angles)
            at each timepoint. The second dimension corresponds to the lower and upper bounds, and the third dimension corresponds to the Z, Y, and X angles, respectively.
        
        """
        from scipy import stats
        pos_ci = np.array([[
            stats.norm.ppf(j, loc=self.pos[:,i], 
                            scale=np.sqrt(self.P_pos[:,i,i]))
            for i in range(3)]
            for j in [alpha/2, 1-alpha/2] 
        ]).swapaxes(1,2)
        eul_ci = np.array([[
            stats.norm.ppf(j, loc=self.eul[:,i], 
                            scale=np.sqrt(self.P_eul[:,i,i]))
            for i in range(3)]
            for j in [alpha/2, 1-alpha/2]
        ]).swapaxes(1,2)
        return pos_ci, eul_ci
    
    def project(self, cam_params: dict|str|os.PathLike, cams:list[str] | tuple[str]=None):
        """
        project the 3D posterior means into 2D for each camera, using the 
        camera parameters provided in an Anipose style calibration.toml file. 
        This is intended for visualization purposes and does not account for 
        uncertainty in the projection.

        Parameters:
        -----------
        cam_params: dict or str or os.PathLike
            either a dictionary of camera parameters or a path to a TOML file containing
            camera parameters in the Anipose format. If a dictionary is provided, it should 
            have the same structure as the output of `load_calibrations`, i.e. a mapping from
            camera name to a dictionary with keys 'K', 'dist', 'R', and 't' for the intrinsic 
            matrix, distortion coefficients, rotation matrix, and translation vector, respectively.
        cams: list of str, optional
            list of camera names to project into. If None, all cameras in the calibration file 
            will be used.
        Returns:
        --------
        pos_proj: np.ndarray
            array of projected 2D positions for each camera for each timepoint, with shape 
            (n_cam, n_time, n_bodyparts, 2)
        """
        from .utils import concat_params
        from .io import load_calibrations
        
        cam_params, _ = load_calibrations(cam_params, cams=cams)
        Ks, Rs, ts, dists = concat_params(cam_params)
        return np.stack([
            cv.projectPoints(self.pt3d.reshape(-1,3),cv.Rodrigues(R)[0], 
                            t,K,dist)[0].squeeze()
            for K,R,t,dist in zip(Ks, Rs, ts, dists)
        ]).reshape(len(Ks), self.size, -1,2)

    def project_origin(self, cam_params: dict|str|os.PathLike, cams:list[str] | tuple[str]=None):
            """
            project the 3D posterior means into 2D for each camera, using the 
            camera parameters provided in an Anipose style calibration.toml file. 
            This is intended for visualization purposes and does not account for 
            uncertainty in the projection.
    
            Parameters:
            -----------
            cam_params: dict or str or os.PathLike
                either a dictionary of camera parameters or a path to a TOML file containing
                camera parameters in the Anipose format. If a dictionary is provided, it should 
                have the same structure as the output of `load_calibrations`, i.e. a mapping from
                camera name to a dictionary with keys 'K', 'dist', 'R', and 't' for the intrinsic 
                matrix, distortion coefficients, rotation matrix, and translation vector, respectively.
            cams: list of str, optional
                list of camera names to project into. If None, all cameras in the calibration file 
                will be used.
            Returns:
            --------
            pos_proj: np.ndarray
                array of projected 2D positions for each camera for each timepoint, with shape 
                (n_cam, n_time, n_bodyparts, 2)
            """
            from .utils import concat_params
            from .io import load_calibrations
            
            cam_params, _ = load_calibrations(cam_params, cams=cams)
            Ks, Rs, ts, dists = concat_params(cam_params)
            return np.stack([
                cv.projectPoints(self.pos.reshape(-1,3),cv.Rodrigues(R)[0], 
                                t,K,dist)[0].squeeze()
                for K,R,t,dist in zip(Ks, Rs, ts, dists)
            ]).reshape(len(Ks), self.size, -1,2)
    
    def write(self, out_file: str|os.PathLike):
        """
        write the results of pose estimation
    
        Parameters:
        -----------
        out_file: str or os.PathLike
            path to the output file
        """
        np.savez(out_file, pos=self.pos, P_pos=self.P_pos, quat=self.quat, P_rot=self.P_rot, t=self.t)
