import numpy as np
import yaml
from dataclasses import dataclass, field, asdict, fields
from typing import Union
import os
from .filters import PoseEstimator,iMEKS, iMEKSAcc
import copy
from .io import load_calibrations


@dataclass
class EKFConfig:
    """
    Configuration parameters controlling the core Extended Kalman Filter
    (EKF / MEKF) update behavior.

    Parameters
    ----------
    causal : bool, default=False
        If True, run the filter in strictly causal (forward-only) mode.
        If False, the estimator may perform smoothing or backward passes
        when supported by the filter implementation.

    approx_obs_jac : bool, default=False
        If True, approximate the observation Jacobian numerically
        (e.g., finite differences or automatic differentiation).
        If False, use an analytic Jacobian when available.
        Useful for debugging or validating analytic derivatives.

    reject_outliers : bool, default=True
        If True, apply Mahalanobis-distance-based outlier rejection
        during the measurement update step. Observations exceeding
        the statistical threshold are ignored.

    max_update_iters : int, default=100
        Maximum number of iterative refinement steps in the nonlinear
        measurement update (e.g., Gauss–Newton style relinearization).

    iter_tol : float, default=1e-6
        Convergence tolerance for iterative measurement updates.
        Iteration stops when the state increment norm falls below this value.
    """
    causal: bool = False
    approx_obs_jac: bool = False
    reject_outliers: bool = True
    max_update_iters: int = 100
    iter_tol: float = 1e-6

@dataclass
class iMEKSConfig:
    """
    Additional parameters for the iterated multiplicative EKF (iMEKS)
    process and statistical gating behavior.

    Parameters
    ----------
    k : float, default=0.0
        Decay constant enforcing a restoring prior on the z-position.
        Acts as a linear drift term pulling the estimate toward `z_t`.

    z_t : float, default=0.0
        Target z-position toward which the restoring decay acts.

    v_k : float, default=5.
        Linear velocity damping constant. Larger values enforce stronger
        exponential decay toward zero velocity.

    w_k : float, default=24.0
        Angular velocity damping constant. Controls decay of angular
        velocity magnitude in the process model.

    alpha : float, default=0.001
        Significance level for Mahalanobis-based outlier rejection.
        Smaller values result in stricter gating.

    bonferroni : bool, default=True
        If True, apply Bonferroni correction when performing multiple
        statistical tests (e.g., per-sub-observation innovation tests).
        Helps control family-wise error rate in multi-observation updates.
    """
    k: float = 0.0
    z_t: float = 0.0
    v_k: float = 5.
    w_k: float = 24.0
    alpha: float = 0.001
    bonferroni: bool = True

@dataclass
class ProcNoiseConfig:
    """
    Process noise configuration.

    Parameters
    ----------
    proc_noise : float, default=0.01
        Standard deviation of the process noise per unit time for position
        and the attitude error state.

    acc_max : float or tuple of 3 floats, default=(3000., 3000., 2000.)
        Maximum expected linear acceleration of the body per axis (mm/s^2),
        used as the process-noise standard deviation for linear velocity.

    wacc_max : float or tuple of 3 floats, default=(50., 50., 100.)
        Maximum expected angular acceleration per axis (rad/s^2), used as the
        process-noise standard deviation for angular velocity.
    """
    proc_noise: float = 0.01
    acc_max: float | tuple[float, float, float] = (3000., 3000., 2000.)
    wacc_max: float | tuple[float, float, float] = (50., 50., 100.)

@dataclass
class AccConfig:
    """
    Process noise and IMU-related configuration parameters.

    Parameters
    ----------
    true_pos : tuple of 3 floats, default=(0., 0., 0.)
        Position of the accelerometer in the body frame (mm), whose axes the
        sensor's axes are assumed to be aligned with. The accelerometer
        estimator works in a frame centred on the sensor and converts its
        output back to the body origin.

    b_a_drift_vel : float or tuple of 3 floats, default=(0.01, 0.01, 0.01)
        Maximum expected drift rate of the accelerometer bias (g/s), used as
        its process-noise standard deviation.

    acc_var_floor : float, default=0.01
        Minimum variance of the accelerometer measurement noise (g^2).

    acc_var_scale : float, default=0.1
        Factor applied to the rolling variance of the filtered accelerometer
        signal before it is added to the floor.

    acc_var_win : float, default=2.0
        Length (s) of the rolling window used to compute that variance.
    """
    true_pos: tuple[float,float,float] = (0.,0.,0.)
    b_a_drift_vel: float | tuple[float, float, float] = (0.01, 0.01, 0.01)
    acc_var_floor: float = 0.01
    acc_var_scale: float = 0.1
    acc_var_win: float = 2.0

@dataclass
class ObservationConfig:
    """
    Configuration of vision-based observations (e.g., DeepLabCut keypoints).

    Parameters
    ----------
    bodyparts : tuple of str
        Names of tracked bodyparts used in the observation model.

    coords : ndarray, shape (N_bodyparts, 3)
        3D coordinates of bodyparts in the object reference frame.
        Defines the geometric template used for pose estimation.

    noise_vars : float or tuple of floats or dict of tuples of floats, default=4.0
        Observation noise variance(s). May be:
            - a scalar applied to all bodyparts for all cameras,
            - a tuple specifying variance per bodypart for all cameras, or
            - a dict mapping cameras to tuples of per-bodypart variances

    var_mult : float, default=0.0
        Variance (px^2) added to every 2-D detection in a frame for each
        keypoint detection missing from that frame, i.e. the measurement
        noise variance is increased by ``var_mult * n_missing``. This
        inflates the uncertainty of frames in which few keypoints are
        visible. 0 disables it.
    """
    bodyparts: tuple[str]
    coords: np.ndarray
    noise_vars: float | tuple[float,] | dict[str,tuple[float]] = 4.
    var_mult: float = 0.0

    @staticmethod
    def standardize(coords, bodyparts, noise_vars=4., cams=None):
        """
        Validate the observation geometry and put ``noise_vars`` in canonical
        form.

        Without ``cams``: a float, a per-bodypart tuple, or a per-camera dict
        of per-bodypart tuples. With ``cams``: always a tuple of length
        ``len(cams) * len(bodyparts)``, ordered by camera, then bodypart,
        matching the order of the observation vector.
        """
        nbp = len(bodyparts)
        cshape = coords.shape
        assert (
            (len(cshape) == 2) and (cshape[1] == 3) and (cshape[0] == nbp)
        ), f"`coords` must have shape ({nbp}, 3), but has shape {cshape}"

        def per_bodypart(v, label='"noise_vars"'):
            assert isinstance(v, (int, float, list, tuple)), \
                f'invalid type for {label}'
            if isinstance(v, (int, float)):
                return (float(v),) * nbp
            assert len(v) == nbp, f'invalid number of entries in {label}'
            return tuple(float(i) for i in v)

        assert isinstance(noise_vars, (int, float, list, tuple, dict))
        if cams is None:
            if isinstance(noise_vars, (int, float)):
                norm_noise = float(noise_vars)
            elif isinstance(noise_vars, dict):
                norm_noise = {cam: per_bodypart(v, f'"noise_vars" for camera {cam}')
                              for cam, v in noise_vars.items()}
            else:
                norm_noise = per_bodypart(noise_vars)
            return coords, bodyparts, norm_noise

        ncam = len(cams)
        if isinstance(noise_vars, dict):
            missing = [c for c in cams if c not in noise_vars]
            assert not missing, f'"noise_vars" has no entry for cameras {missing}'
            norm_noise = tuple(
                i for c in cams
                for i in per_bodypart(noise_vars[c], f'"noise_vars" for camera {c}'))
        elif isinstance(noise_vars, (list, tuple)) and len(noise_vars) == ncam * nbp and ncam > 1:
            # already flattened
            norm_noise = tuple(float(i) for i in noise_vars)
        else:
            norm_noise = per_bodypart(noise_vars) * ncam
        return coords, bodyparts, norm_noise


@dataclass
class EnsembleConfig:
    """
    Configuration parameters for ensembling

    Parameters
    ----------
    agg_method : {"median", "mean"}, default="median"
        Aggregation method used when combining multiple predictions.

    R_min : float, default=0.0
        Variance (px^2) added to the ensemble variance of each detection.

    drop_low_lik : bool, default=True
        If True, discard observations with likelihood/confidence
        below runConfig.score_thresh.
    """
    agg_method: str = "median"
    R_min: float = 0.
    drop_low_lik: bool = True

class _ConfigDumper(yaml.SafeDumper):
    """Writes mappings in block style and lists inline."""


_ConfigDumper.add_representer(
    list, lambda d, v: d.represent_sequence('tag:yaml.org,2002:seq', v, flow_style=True))


_NON_RUN_FIELDS = {'filt', 'proc', 'obs', 'acc', 'ens', 'ekf', 'imeks', 'cams', 'cam_params'}


@dataclass
class runConfig:
    """
    High-level runtime configuration controlling filtering, preprocessing,
    and post-processing behavior.

    Parameters
    ----------
    proc : ProcNoiseConfig
        Process noise configuration.

    obs : ObservationConfig
        Observation configuration.

    cam_params : list of dict
        Camera calibration parameters, one dict per camera.

    ekf : EKFConfig
        Core EKF settings passed to the estimator.

    imeks : iMEKSConfig
        Process-model and gating settings passed to the estimator.

    cams : list, optional
        Camera identifiers, in the order of ``cam_params``. Required when
        ``obs.noise_vars`` is given per camera.

    use_acc : bool, default=False
        If True, build the accelerometer-integrated estimator (`iMEKSAcc`).

    filt : PoseEstimator
        Estimator built from the settings above in ``__post_init__``
        (not an init argument).

    verbose : bool, default=True
        If True, print progress and diagnostic information.

    tolerance : float, optional
        Maximum difference (s) between timestamps for detections from
        different cameras to be treated as the same frame when the per-camera
        DeepLabCut results are merged (see `fuzzy_concat`). Each camera's
        timestamps are matched to the nearest timestamp of the first camera,
        and detections farther apart than this are left unmatched. If None,
        half the shortest frame interval across cameras is used.

    score_thresh : float, default=0.
        Minimum confidence score required to accept a keypoint detection.

    dilate_missing : int, default=10
        Number of frames to dilate around missing detections
        when masking invalid segments.

    missing_block_max_dur : float, default=10
        Maximum duration (seconds) of consecutive missing observations
        allowed before terminating a segment.

    min_len : float, default=60.0
        Minimum segment length (seconds) required to retain a
        filtered trajectory.

    min_obs : int, default=1
        Minimum number of valid pixel coordinates in a frame (two per
        detected keypoint, x and y) required to perform a measurement
        update; frames with fewer are treated as having no observations.

    weigh_confidence : bool, default=True
        If True, weight observations according to their confidence
        scores when constructing the measurement covariance.

    medfilt_window : int, default=5
        Window size for median filtering applied to raw detections
        prior to filtering.

    outlier_thresh : float, default=25
        Euclidean error threshold (pixels) for heuristic 
        outlier rejection prior to statistical gating.
    """
    proc: ProcNoiseConfig
    obs: ObservationConfig
    cam_params: list[dict[str, np.ndarray]]
    ekf: EKFConfig = field(default_factory=EKFConfig)
    imeks: iMEKSConfig = field(default_factory=iMEKSConfig)
    acc: AccConfig = field(default_factory=AccConfig)
    ens: EnsembleConfig = None
    cams: list = None
    use_acc: bool = False
    verbose: bool = True
    tolerance: float = None
    score_thresh: float = 0.
    dilate_missing: int = 10
    missing_block_max_dur: float = 10
    min_len: float = 60.
    min_obs: int = 1
    weigh_confidence: bool = True
    medfilt_window: int = 5
    outlier_thresh: float = 25
    filt: PoseEstimator = field(init=False, repr=False)

    def __post_init__(self):
        assert not isinstance(self.obs.noise_vars, dict), (
            'per-camera "noise_vars" must be flattened in camera order; '
            'use `runConfig.load`, or `ObservationConfig.standardize(..., cams=cams)`'
        )
        self.filt = self.build_filter()

    def build_filter(self) -> PoseEstimator:
        """
        Instantiate the estimator from the stored settings. Called by
        ``__post_init__``; call again after changing ``ekf``, ``imeks``,
        ``obs.coords``, ``cam_params``, ``acc.true_pos`` or ``use_acc``.
        """
        kw = {**asdict(self.ekf), **asdict(self.imeks)}
        if self.use_acc:
            s = np.asarray(self.acc.true_pos, dtype=float)
            return iMEKSAcc.create(self.obs.coords - s, self.cam_params,
                                   true_pos=-s, **kw)
        return iMEKS.create(self.obs.coords, self.cam_params, **kw)

    @classmethod
    def load(cls, config: dict|str|os.PathLike, 
             cam_params: list[dict[str, np.ndarray]]| os.PathLike, 
             cams: list = None, use_acc: bool | None = None,
             **kwargs):
        """
        Construct a `runConfig` instance from a configuration file or dictionary.

        This method:
            1. Loads and validates configuration parameters.
            2. Loads camera calibration parameters if a path is provided.
            3. Instantiates the specified filter class using observation geometry
            and EKF/iMEKS configuration parameters.
            4. Returns a fully constructed `runConfig` object.

        Parameters
        ----------
        config : dict or path-like
            Either:
                - A configuration dictionary, or
                - Path to a YAML configuration file.

            The configuration must contain at minimum an ``obs`` section
            with fields ``coords`` and ``bodyparts``. Optional sections:
            ``ekf``, ``imeks``, ``proc``, ``ens``, ``acc``, and ``run``.

        cam_params : list of dict or path-like
            Camera calibration parameters. May be:
                - A list of calibration dictionaries (one per camera), or
                - A path to a calibration file, which will be loaded via
                `load_calibrations`.

        use_acc : bool, optional
            If given, overrides ``use_acc`` from the configuration.

        cams : list, optional
            Subset of camera identifiers to load when `cam_params` is a path.

        **kwargs
            Keyword overrides for configuration fields. Any field defined in
            `EKFConfig`, `iMEKSConfig`, `ProcNoiseConfig`, `AccConfig`,
            `ObservationConfig`, `EnsembleConfig` or `runConfig` (except ``filt``)
            may be overridden here.

        Returns
        -------
        runConfig
            Fully initialized run configuration object with instantiated filter.

        Notes
        -----
        Keyword overrides take precedence over values specified in the
        configuration file.

        The estimator is built in ``__post_init__`` (see `build_filter`).
        ``use_acc`` overrides the value saved in the file's ``run`` section
        when given.
        """
        cam_params, cams = load_calibrations(cam_params, cams=cams)
        config_data = runConfig.read_config(config, cams=cams, **kwargs)
        if use_acc is not None:
            config_data['use_acc'] = use_acc
        return cls(**config_data, cam_params=cam_params, cams=list(cams))

    def to_dict(self) -> dict:
        """
        Return the configuration as a plain dictionary in the format accepted
        by `read_config` (sections ``ekf``, ``imeks``, ``proc``, ``acc``,
        ``ens``, ``obs`` and ``run``), with NumPy arrays and tuples converted
        to lists so that it can be written with ``yaml.safe_dump``.

        The filter itself and the camera calibration are not included; pass
        the calibration to `load` again when reloading.
        """
        def clean(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, np.generic):
                return v.item()
            if isinstance(v, dict):
                return {k: clean(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [clean(x) for x in v]
            return v

        out = {}
        for name in ('ekf', 'imeks', 'proc', 'acc', 'ens'):
            cfg = getattr(self, name)
            if cfg is not None:
                out[name] = asdict(cfg)

        # noise is stored flattened by camera, then bodypart; write it back in
        # the simplest equivalent form (scalar, per-bodypart, or per-camera)
        obs = asdict(self.obs)
        nv, nbp = obs['noise_vars'], len(obs['bodyparts'])
        if isinstance(nv, (list, tuple)) and len(nv) != nbp:
            if self.cams is None or len(nv) != nbp * len(self.cams):
                raise ValueError(
                    f"`noise_vars` has {len(nv)} entries, which does not match "
                    f"{nbp} bodyparts or the stored cameras"
                )
            per_cam = [tuple(nv[i * nbp:(i + 1) * nbp]) for i in range(len(self.cams))]
            if len(set(per_cam)) > 1:
                nv = dict(zip(self.cams, per_cam))
            else:
                nv = per_cam[0]
        if isinstance(nv, (list, tuple)) and len(set(nv)) == 1:
            nv = nv[0]
        obs['noise_vars'] = nv
        out['obs'] = obs

        out['run'] = {
            f.name: getattr(self, f.name)
            for f in fields(self) if f.name not in _NON_RUN_FIELDS
        }
        return clean(out)

    def save(self, path: str | os.PathLike):
        """
        Save the configuration to a YAML file that `runConfig.load` can read.

        Parameters
        ----------
        path : path-like
            Output YAML file.

        Notes
        -----
        Camera calibration is not saved. Reload with
        ``runConfig.load(path, cam_params, cams=...)``.
        """
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, Dumper=_ConfigDumper, sort_keys=False)
    
    @staticmethod
    def read_config(config: dict | str | os.PathLike, cams: list = None, **kwargs):
        """
        Load, validate, normalize, and canonicalize configuration data.

        This method performs the following steps:

        1. Loads configuration from a dictionary or YAML file.
        2. Splits the configuration into sections:
            ``ekf``, ``imeks``, ``proc``, ``obs``, ``ens``, and ``run``.
        3. Applies keyword overrides to any recognized field across all
        configuration dataclasses.
        4. Validates required observation geometry.
        5. Canonicalizes observation noise specifications.
        6. Instantiates configuration dataclasses.

        Parameters
        ----------
        config : dict or path-like
            Either:
                • A configuration dictionary, or
                • Path to a YAML configuration file.

            The top-level structure may contain:

                ekf    : dict (optional)
                ens    : dict (optional)
                imeks  : dict (optional)
                proc   : dict (optional)
                acc    : dict (optional)
                obs    : dict (required)
                run    : dict (optional)
        cams : list, optional
            Camera identifiers, in the order of the calibration. If given,
            per-camera ``noise_vars`` are flattened into one tuple ordered
            by camera, then bodypart; otherwise they are kept as a dict.

        **kwargs
            Keyword overrides for any recognized configuration field
            across all sub-config classes (EKFConfig, iMEKSConfig,
            ProcNoiseConfig, AccConfig, ObservationConfig, 
            EnsembleConfig, runConfig).

            Overrides are matched by field name and injected into
            the appropriate configuration section.

            An AssertionError is raised if an unknown keyword is supplied.

        Returns
        -------
        dict
            Dictionary containing:

                'ekf'   : EKFConfig
                'imeks' : iMEKSConfig
                'proc'  : ProcNoiseConfig
                'acc'   : AccConfig
                'obs'   : ObservationConfig
                'ens'   : EnsembleConfig

            plus all key-value pairs defined in the ``run`` section.

        Raises
        ------
        AssertionError
            If:
                • Required sections or fields are missing
                • Observation geometry is malformed
                • Noise variance dimensions are inconsistent
                • An unrecognized keyword override is supplied

        Validation Rules
        ----------------
        • ``obs.coords`` must have shape (N_bodyparts, 3).
        • ``len(obs.bodyparts) == coords.shape[0]``.
        • ``noise_vars`` must be one of:
            - scalar (int or float)
            - sequence of length N_bodyparts
            - dict mapping camera name -> scalar or sequence

        Noise Canonicalization
        ----------------------
        After validation, ``obs.noise_vars`` is put into a canonical form that
        depends on whether ``cams`` is given.

        Without ``cams``:
            scalar                      -> float
            sequence of N_bodyparts     -> tuple[float] of length N_bodyparts
            dict (camera -> scalar or sequence)
                                        -> dict[camera -> tuple[float] of
                                           length N_bodyparts]; per-camera
                                           scalars are repeated for each bodypart

        With ``cams`` (as when called from `runConfig.load`):
            always a tuple[float] of length N_cams * N_bodyparts, ordered by
            camera, then bodypart, matching the order of the observation
            vector. Scalars and per-bodypart sequences are repeated for every
            camera; dicts must contain every camera in ``cams`` and are
            flattened in that order. A sequence that is already of length
            N_cams * N_bodyparts is taken as already flattened.
        
        Notes
        -----
        This function does not instantiate the filter.
        Filter creation occurs in ``runConfig.__post__init__``.
        """
        if isinstance(config, (str, os.PathLike)):
            with open(config, "r") as f:
                config_data = yaml.safe_load(f)
        else:
            assert isinstance(config, dict)
            config_data = copy.deepcopy(config)

        proc = config_data.pop('proc', {})
        acc = config_data.pop('acc', {})
        ekf = config_data.pop('ekf', {})
        imeks = config_data.pop('imeks', {})
        run = config_data.pop('run', {})
        ens = config_data.pop('ens', {})
        assert 'obs' in config_data, 'missing field "obs" in config'
        obs = config_data.pop('obs')

        cfgs = {
            'ekf': (ekf, EKFConfig),
            'imeks': (imeks, iMEKSConfig),
            'proc': (proc, ProcNoiseConfig),
            'acc': (acc, AccConfig),
            'obs': (obs, ObservationConfig),
            'ens': (ens, EnsembleConfig),
            'run': (run, runConfig)
        }

        field_map = {
            f.name: section
            for section, (_, cls) in cfgs.items()
            for f in fields(cls)
            if not (cls is runConfig and f.name in _NON_RUN_FIELDS)
        }

        keys = list(kwargs.keys())
        for k in keys:
            assert k in field_map, f"unrecognized argument key-word argument {k}"
            cfgs[field_map[k]][0][k] = kwargs.pop(k)

        assert 'coords' in obs, 'missing field "coords" under field "obs"'
        assert 'bodyparts' in obs, 'missing field "bodyparts"  under field "obs"'

        obs['coords'] = np.asarray(obs['coords'])
        obs['coords'], obs['bodyparts'], obs['noise_vars'] = ObservationConfig.standardize(
            obs['coords'], obs['bodyparts'], noise_vars=obs.get('noise_vars',4.),
            cams=cams)
        
        return {
            'ekf': EKFConfig(**ekf),
            'imeks': iMEKSConfig(**imeks),
            'proc': ProcNoiseConfig(**proc),
            'acc': AccConfig(**acc),
            'obs': ObservationConfig(**obs),
            'ens': EnsembleConfig(**ens),
            **run
        }