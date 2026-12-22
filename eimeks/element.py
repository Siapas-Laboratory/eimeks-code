import datajoint as dj
import numpy as np
import inspect
import importlib
import pandas as pd
import os 
from pathlib import Path
import shutil
from . import config
from abc import ABC, abstractmethod
from .utils import slugify

schema = dj.schema()
_linking_module = None


def activate(
    model_schema_name: str,
    *,
    create_schema: bool = True,
    create_tables: bool = True,
    linking_module: bool = None,
):
    """
    Activate the element schema.

    This function initializes the schema and registers external dependencies
    provided via a linking module. The linking module must define required
    functions and expose upstream DataJoint tables.

    Parameters
    ----------
    model_schema_name : str
        Name of the schema on the database server.

    create_schema : bool, optional
        If True (default), create the schema if it does not already exist.

    create_tables : bool, optional
        If True (default), create all tables in the schema if they do not exist.

    linking_module : module or str
        A Python module (or importable module name) that provides:
            1. References to upstream tables
            2. Implementations of required helper functions

    Raises
    ------
    AssertionError
        If `linking_module` is not a valid Python module.

    Notes
    -----
    Upstream tables required in `linking_module`:
        - Session
        - Device
        - Drive
        - IMURecording

    Required functions implemented in `linking_module`:
        - get_imu_data(key: dict) -> tuple[np.ndarray, np.ndarray]
        - get_device_name(dev_key: dict) -> str
        - get_storage_drive() -> dict
        - get_mount_point(drive_key: dict) -> str
        - get_session_path(sess_key: dict) -> str
    """

    if isinstance(linking_module, str):
        linking_module = importlib.import_module(linking_module)
    assert inspect.ismodule(
        linking_module
    ), "The argument 'dependency' must be a module's name or a module"

    global _linking_module
    _linking_module = linking_module

    # activate
    schema.activate(
        model_schema_name,
        create_schema=create_schema,
        create_tables=create_tables,
        add_objects=_linking_module.__dict__,
    )
    add_common()


# -------------- Functions required by element-eimeks ---------------
def get_imu_data(key:dict)->tuple[np.ndarray, np.ndarray]:
    """
    Fetch IMU accelerometer data and timestamps.

    Parameters
    ----------
    key : dict
        Primary key identifying an entry in the IMURecording table.

    Returns
    -------
    t : np.ndarray
        1D array of timestamps corresponding to IMU measurements.

    acc : np.ndarray
        Array of shape (N, 3) containing accelerometer measurements.
    """
    return _linking_module.get_imu_data(key)

def get_device_name(dev_key: dict) -> str:
    """
    Return the name of a device.

    Parameters
    ----------
    dev_key : dict
        Primary key identifying an entry in the Device table.

    Returns
    -------
    str
        Device name.
    """
    return _linking_module.get_device_name(dev_key)

def get_storage_drive() -> dict:
    """
    Return the default storage drive key.

    Returns
    -------
    drive_key : dict
        Primary key identifying an entry in the Drive table corresponding
        to the storage location.
    """
    return _linking_module.get_storage_drive()

def get_mount_point(drive_key:dict) -> str:
    """
    Return the filesystem mount point for a drive.

    Parameters
    ----------
    drive_key : dict
        Primary key identifying an entry in the Drive table.

    Returns
    -------
    drive_path : str
        Absolute path to the mounted drive.
    """
    return _linking_module.get_mount_point(drive_key)


def get_session_path(sess_key:dict) -> str:
    """
    Return the root directory for a session's analysis outputs.

    The returned path is relative to the drive mount point.

    Parameters
    ----------
    sess_key : dict
        Primary key identifying an entry in the Session table.

    Returns
    -------
    str
        Relative path to the session's root directory.
    """
    return _linking_module.get_session_path(sess_key)

# ----------------------- Table Declarations ------------------------

@schema
class BodyPart(dj.Manual):
    definition = """
    body_part: varchar(255)
    ---
    """

@schema
class KeypointDetectionFramework(dj.Manual):
    definition = """
    framework_name: varchar(255)
    ---
    """

@schema
class KeypointDetector(dj.Manual):
    definition = """
    detector_name: varchar(255)
    -> KeypointDetectionFramework
    ---
    """

@schema
class KeypointResult(dj.Manual):
    definition = """
    -> Session
    -> Device
    -> KeypointDetector
    ---
    -> Drive
    result_dir: varchar(255)    # path relative to drive where all results are stored
    """

    class Estimates(dj.Part):
        definition = """
        -> master
        -> BodyPart
        ---
        """

    def delete(self,**kwargs):
        keys = self.fetch('KEY')
        for key in keys:
            row = self & key
            drive_path = Path(get_mount_point((_linking_module.Drive & row).fetch1('KEY')))
            res_dir = drive_path/row.fetch1('result_dir')
            for f in res_dir.iterdir():
                f.unlink()
            super(KeypointResult, row).delete()


    @classmethod
    def _do_add(cls, key, timestamps, estimates):
        T = len(timestamps)

        for est in estimates:
            assert len(est["x"]) == T
            assert len(est["y"]) == T
            assert len(est["confidence"]) == T

        drive_key = get_storage_drive()
        drive_path = Path(get_mount_point(drive_key))
        sess_key = (_linking_module.Session & key).fetch1('KEY')
        dirname = ''.join(cls.full_table_name.replace('`','').split('.'))
        res_dir = drive_path / get_session_path(sess_key) / dirname
        res_dir.mkdir(mode=0o777, exist_ok=True, parents=True)
        dev = get_device_name((_linking_module.Device & key).fetch1('KEY'))
        detector = (KeypointDetector & key).fetch1('detector_name')
        fname_pfx = f"dev-{dev}-detector-{detector}"

        created_files = []

        try:
            ts_file = res_dir / f"{fname_pfx}-timestamps.npy"
            np.save(ts_file, timestamps)
            created_files.append(ts_file)

            master_key = {
                **key,
                **drive_key,
                "result_dir": str(res_dir.relative_to(drive_path)),
            }

            cls.insert1(master_key)

            for est in estimates:
                body_part = est["body_part"]
                file_name = f"{fname_pfx}-{body_part}.h5"
                file_path = res_dir / file_name

                pd.DataFrame({
                    "x": est["x"],
                    "y": est["y"],
                    "likelihood": est["confidence"],
                }).to_hdf(file_path, key="df", mode="w")

                created_files.append(file_path)

                bp_key = {"body_part": body_part}
                if not (BodyPart & bp_key):
                    BodyPart.insert1(bp_key)

                cls.Estimates.insert1({
                    **key,
                    **bp_key,
                })

        except Exception:
            for f in created_files:
                if f.exists():
                    f.unlink()
            raise

        return master_key

    @classmethod
    def add(cls, key: dict,
        timestamps: np.ndarray,
        estimates: list[dict],
        *, transaction=True
    ):
        """
        Add a keypoint result entry and store data on disk.

        Parameters
        ----------
        key : dict
            Primary key for KeypointResult (Session, Device, KeypointDetector).

        timestamps : np.ndarray, shape (T,)
            1D array of timestamps.

        estimates : list of dict
            One entry per bodypart. Each dict must contain:
                {
                    "bodypart": str,
                    "x": np.ndarray shape (T,),
                    "y": np.ndarray shape (T,),
                    "confidence": np.ndarray shape (T,)
                }
        """
        if transaction:
            with dj.conn().transaction:
                return cls._do_add(key, timestamps, estimates)
        else:
            return cls._do_add(key, timestamps, estimates)
    
    
    def load(self):
        fld = self.fetch1("result_dir")
        dev = get_device_name((_linking_module.Device & self).fetch1('KEY'))
        detector = (KeypointDetector & self).fetch1('detector_name')
        fname_pfx = f"dev-{dev}-detector-{detector}"
        drv = get_mount_point((_linking_module.Drive & self).fetch1('KEY'))
        fld = Path(drv)/fld
        timestamps = np.load(fld/f'{fname_pfx}-timestamps.npy')

        # Fetch per-bodypart data
        body_parts = (self.Estimates & self).fetch('body_part')

        if len(body_parts) == 0:
            raise ValueError("No keypoint estimates found for this key.")

        df = pd.concat({bp: pd.read_hdf(fld/f"{fname_pfx}-{bp}.h5") 
                   for bp in body_parts},
                   axis=1, names = ['bodyparts'])
        df.index = timestamps
        return df
    
    def get_cam_params(self):
        fwk = (KeypointDetectionFramework & self).fetch1('framework_name')
        for ingestor in ResultIngestBase.__subclasses__():
            if ingestor.framework_name == fwk:
                source = ingestor & self
        return source.get_cam_params()


class ResultIngestBase(dj.Computed):
    DEFINITION_TEMPLATE = """
    -> {source}
    ---
    -> KeypointResult
    """
    framework_name: str



    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

        if cls is ResultIngestBase:
            return  # don't check base class itself

        if cls.framework_name is None:
            raise TypeError(
                f"{cls.__name__} must define class attribute 'framework_name'"
            )

        # enforce required methods exist
        required_methods = [
            "get_detector_name",
            "get_device_key",
            "get_session_key",
            "load_results",
        ]

        for method in required_methods:
            if getattr(cls, method, None) is getattr(ResultIngestBase, method, None):
                raise TypeError(
                    f"{cls.__name__} must implement method '{method}'"
                )

    # --- "abstract" methods ---
    def get_detector_name(self, key=None):
        """
        """
        raise NotImplementedError
    
    def get_device_key(self, key=None):
        """
        """
        raise NotImplementedError
    
    def get_session_key(self, key=None):
        """
        
        """
        raise NotImplementedError
    
    def get_cam_params(self, key=None):
        """
        this function should take as input the key to the source table
        (i.e. DLCSource) and return a dictionary of camera parameters

        Parameters
        ----------
        key: dict
            key to source table
        
        Returns
        -------
        cam_params: dict
            camera parameters dictionary with fields

            name : str
                name of the camera
            matrix: np.ndarray
                (3,3) camera intrinsics matrix
            distortions: np.ndarray
                vector of distortion coefficients of length 4 or 5
                order should be (k1,k2,p1,p2,k3)
            rotation: np.ndarray
                (3,) rotation vector component of camera extrinsics
            translation: np.ndarray
                (3,1) translation vector componend of camera extrinsics
            fisheye: bool
                flag indicating if a fisheye distortion model should be used
        """
        raise NotImplementedError

    def load_results(self, key):
        """
        Returns:
            timestamps : np.ndarray
            estimates : list[dict]
        """
        raise NotImplementedError

    def make(self, key):

        detector = self.get_detector_name(key)
        dev_key = self.get_device_key(key)
        sess_key = self.get_session_key(key)
        timestamps, estimates = self.load_results(key)
        KeypointDetectionFramework.insert1({
            'framework_name': self.framework_name
        }, skip_duplicates = True)

        det_key = {
            "framework_name": self.framework_name,
            "detector_name": detector
        }
        KeypointDetector.insert1(det_key, skip_duplicates = True)
        kpr_key = {**dev_key, **sess_key, **det_key}
        KeypointResult.add(kpr_key, timestamps, estimates, transaction=False)
        self.insert1({**key, **kpr_key})


@schema
class KeypointResultSet(dj.Manual):
    definition = """
    set_id: int unsigned auto_increment 
    ---
    -> Session
    start_time = null   : float   # timestamp of first estimate in the set
    end_time = null     : float   # timestamp of last estimate in the set
    """

    class Result(dj.Part):
        definition = """
        -> master
        -> KeypointResult
        ---
        """
    
    @classmethod
    def create(cls, result_keys: list[dict], start_time: float = None, end_time: float = None):
        results = KeypointResult & result_keys
        assert len(_linking_module.Session & results.proj()) == 1
        with dj.conn().transaction:
            sess_key = (_linking_module.Session & results.proj()).fetch1('KEY')
            cls.insert1({
                **sess_key, 
                'start_time': start_time,
                'end_time': end_time
            })
            key = {'set_id': dj.conn().query('SELECT LAST_INSERT_ID()').fetchone()[0]}
            for res in results.fetch('KEY'):
                cls.Result.insert1({**res, **key})
        return key

    def load(self):
        start_time, end_time = self.fetch1('start_time', 'end_time')
        start_time = None if np.isnan(start_time) else start_time
        end_time = None if np.isnan(end_time) else end_time
        det_res = (KeypointDetector & (self.Result & self.proj())).fetch('KEY')
        dfs = []
        cam_params = {}
        for k in det_res:
            results = (KeypointResult & (self.Result & k & self.proj())).fetch('KEY')
            _dfs = {}
            cam_params = {}
            for i in results:
                res = KeypointResult & i
                cp = res.get_cam_params()
                assert cp['name'] == get_device_name((_linking_module.Device & res).fetch1('KEY'))
                if not cp['name'] in set(j['name'] for j in cam_params.values()):
                    cam_params[f'cam_{len(cam_params)}'] = cp
                df = res.load()
                _dfs[cp['name']] = df.loc[start_time:end_time]
            dfs.append(_dfs)
        if len(dfs) == 1:
            dfs = dfs[0]
        return dfs, cam_params
    

@schema
class RigidBody(dj.Manual):
    definition = """
    body_name           : varchar(255)  # name of this rigid body
    ---
    description = ''    : varchar(255)  # short description of this rigid body
    """

    class BodyPart(dj.Part):
        definition = """
        -> master
        part_id: tinyint unsigned
        ---
        -> BodyPart
        x: float    # x coordinate of this part in the body reference frame
        y: float    # y coordinate of this part in the body reference frame
        z: float    # z coordinate of this part in the body reference frame
        """
    
    @classmethod
    def infer(cls, name: str, bodyparts: list, result_set:KeypointResultSet, description:str = '', score_thresh = 0.5):
        from .io import load_calibrations, load_dlc
        from .filters import iMEKS
        dfs, cam_params = result_set.load()
        if isinstance(dfs, list):
            dfs = dfs[0]
        cams = list(dfs.keys())
        cam_params, _ = load_calibrations(cam_params, cams=cams)
        y, _ = load_dlc(bodyparts=bodyparts, dfs = dfs, cams = cams)
        coords = iMEKS.approx_head_model(y, cam_params, score_thresh=score_thresh)
        cls.add(name, bodyparts, coords, description=description)



    @classmethod
    def add(cls, name: str, bodyparts: list, coords: np.ndarray, description:str = '') -> dict[str,int]:
        """
        """
        assert len(bodyparts) == coords.shape[0]
        key = {'body_name': name, 'description': description}

        with dj.conn().transaction:
            cls.insert1(key)
            for i,(bp,c) in enumerate(zip(bodyparts, coords)):
                bp_key = {'body_part': bp}
                if len(BodyPart & bp_key) == 0:
                    BodyPart.insert1(bp_key)
                cls.BodyPart.insert1({
                    'body_name': name,
                    'part_id': i,
                    'body_part': bp,
                    'x':c[0],
                    'y':c[1],
                    'z':c[2], 
                })

    def load(self):
        """
        """
        assert len(self) == 1
        x, y, z, bodyparts = (self.BodyPart & self).fetch('x','y','z', 'body_part', order_by='part_id')
        coords = np.vstack([x.squeeze(),y.squeeze(),z.squeeze()]).T
        return list(bodyparts), coords
    
    def plot(self, ax=None, show_labels=True, connect=False, **scatter_kwargs):
        """
        Plot rigid body geometry in its reference frame.

        Parameters
        ----------
        ax : matplotlib axis, optional
            Existing 3D axis to plot on. If None, a new figure is created.
        show_labels : bool, default True
            Whether to annotate each body part with its name.
        connect : bool, default False
            If True, connect points in part_id order.
        **scatter_kwargs :
            Additional kwargs passed to ax.scatter.

        Returns
        -------
        ax : matplotlib axis
            The axis containing the plot.
        """
        import matplotlib.pyplot as plt

        bodyparts, coords = self.load()
        coords = np.asarray(coords)

        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection="3d")

        # scatter
        scatter_defaults = dict(s=50)
        scatter_defaults.update(scatter_kwargs)
        ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], **scatter_defaults)

        # optional connection
        if connect:
            ax.plot(coords[:, 0], coords[:, 1], coords[:, 2], linewidth=1)

        # labels
        if show_labels:
            for bp, (x, y, z) in zip(bodyparts, coords):
                ax.text(x, y, z, bp)

        # formatting
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_title((self.fetch1("body_name")))

        # equal aspect ratio
        ranges = coords.max(axis=0) - coords.min(axis=0)
        center = coords.mean(axis=0)
        radius = max(ranges) / 2
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)

        return ax

@schema
class EKFConfig(dj.Manual):
    definition = """
    ekf_config_id           : int unsigned auto_increment
    ---
    causal = 0              : tinyint unsigned  # Perform forward filtering only (no RTS smoothing).
    approx_obs_jac = 0      : tinyint unsigned  # Use numerical approximation for the observation Jacobian.
    reject_outliers = 1     : tinyint unsigned  # Enable Mahalanobis-based outlier rejection.
    max_update_iters = 100  : int               # Maximum iterations during the update step.
    iter_tol = 1e-6         : float             # Convergence tolerance for iterative updates.
    description = ""        : varchar(255)      # description of this config
    """

    def load(self):
        tup = self.fetch1()
        del tup['ekf_config_id']
        del tup['description']
        tup['causal'] = bool(tup['causal'])
        tup['approx_obs_jac'] = bool(tup['approx_obs_jac'])
        tup['reject_outliers'] = bool(tup['reject_outliers'])
        return tup

@schema
class IMEKSConfig(dj.Manual):
    definition = """
    imeks_config_id : int unsigned auto_increment
    ---
    k=0.0                   : float                 # Decay constant enforcing a restoring prior on the z position
    z_t=0.0                 : float                 # Target z position toward which decay occurs
    v_k=0.3                 : float                 # Velocity damping constant
    w_k=24.0                : float                 # Angular velocity damping constant
    alpha=0.001             : float                 # Significance level for Mahalanobis-based outlier rejection
    bonferroni=1            : tinyint unsigned      # Apply Bonferroni correction when testing multiple sub-observations
    description = ""        : varchar(255)          # description of this config
    """

    def load(self):
        tup = self.fetch1()
        del tup['imeks_config_id']
        del tup['description']
        tup['bonferroni'] = bool(tup['bonferroni'])
        return tup

@schema
class AccConfig(dj.Manual):
    definition = """
    acc_config_id           : int unsigned auto_increment
    ---
    true_pos_x = 0.0        : float             # true x position of the body origin w.r.t. the origin of the IMU reference frame
    true_pos_y = 0.0        : float             # true x position of the body origin w.r.t. the origin of the IMU reference frame
    true_pos_z = 0.0        : float             # true x position of the body origin w.r.t. the origin of the IMU reference frame
    b_a_drift_vel_x = 0.01  : float             # x component of the maximum expected drift velocity of accelerometer bias      
    b_a_drift_vel_y = 0.01  : float             # y component of the maximum expected drift velocity of accelerometer bias      
    b_a_drift_vel_z = 0.01  : float             # z component of the maximum expected drift velocity of accelerometer bias      
    acc_var_floor = 0.1     : float             # Minimum variance to assign to all accelerometer measurements
    acc_var_scale = 0.1     : float             # scale factor for low-pass-filtered accelerometer measurement noise covariance as estimated by rolling variance
    acc_var_win = 2.        : float             # width in seconds of rolling window used to approximate acclerometer noise covariance
    description = ""        : varchar(255)      # description of this config
    """


    def load(self):
        tup = self.fetch1()
        cfg = {
            'b_a_drift_vel': (
                tup['b_a_drift_vel_x'], 
                tup['b_a_drift_vel_y'], 
                tup['b_a_drift_vel_z']
            ),
            'true_pos': (
                tup['true_pos_x'], 
                tup['true_pos_y'], 
                tup['true_pos_z']
            ),
            'acc_var_floor': tup['acc_var_floor'],
            'acc_var_scale': tup['acc_var_scale'],
            'acc_var_win': tup['acc_var_win']
        }
        return cfg


@schema
class ProcNoiseConfig(dj.Manual):
    definition = """
    proc_config_id          : int unsigned auto_increment
    ---
    proc_noise = 0.01       : float             # st dev of process noise for all non-velocity error states
    acc_max_x = 1000.       : float             # x component of the maximum expected linear acceleration      
    acc_max_y = 1000.       : float             # y component of the maximum expected linear acceleration 
    acc_max_z = 500.        : float             # z component of the maximum expected linear acceleration    
    wacc_max_x = 6.2832     : float             # x component of the maximum expected angular acceleration 
    wacc_max_y = 6.2832     : float             # y component of the maximum expected angular acceleration
    wacc_max_z = 9.4248     : float             # z component of the maximum expected angular acceleration
    description = ""        : varchar(255)      # description of this config
    """

    def load(self):
        tup = self.fetch1()
        cfg = {
            'proc_noise': tup['proc_noise'],
            'acc_max': (
                tup['acc_max_x'], 
                tup['acc_max_y'], 
                tup['acc_max_z']
            ),
            'wacc_max': (
                tup['wacc_max_x'], 
                tup['wacc_max_y'], 
                tup['wacc_max_z']
            ),
        }
        return cfg

@schema
class ObservationConfig(dj.Manual):
    definition = """
    obs_config_id           : int unsigned auto_increment
    ---
    -> RigidBody
    var_mult = 0.           : float  # multiplier applied to detection noise variances based on the number of visible points
    default_var = 4.        : float  # measurement noise variance to use if no device or bodypart specific variances are specified
    description = ""        : varchar(255)      # description of this config
    """

    
    class DeviceModelNoise(dj.Part):
        definition = """
        -> master
        -> RigidBody.BodyPart
        -> Device
        ---
        var = 4.    : float     # var of measurement noise to assign to detections of this bodypart on this camera
        """
    class ModelNoise(dj.Part):
        definition = """
        -> master
        -> RigidBody.BodyPart
        ---
        var = 4.    : float     # var of measurement noise to assign to detections of this bodypart
        """
    
    
    @classmethod
    def add(cls, body_name, noise_vars=None, dev_keys=[], body_parts=None, var_mult=0., default_var=4., description=""):
        """
        Insert an observation configuration for a rigid body.

        Parameters
        ----------
        body_name : str
            Name of an entry in ``RigidBody``.

        noise_vars : float, sequence of float, or sequence of these, optional
            Measurement noise variances (px^2) for 2-D detections.
            Without ``dev_keys``, either:
                - a scalar applied to all bodyparts, or
                - one variance per bodypart, ordered as in ``body_parts``.
            With ``dev_keys``, one entry per device, each a scalar or one
            variance per bodypart. If omitted, ``default_var`` is used for
            every detection.

        dev_keys : sequence of dict, optional
            Primary keys of entries in ``Device``, in the same order as
            ``noise_vars``. If given, variances are stored per device in
            ``DeviceModelNoise``; otherwise they are shared across devices
            and stored in ``ModelNoise``.

        body_parts : list of str, optional
            Order of the per-bodypart variances in ``noise_vars``. Must be a
            permutation of the RigidBody's bodyparts. Defaults to the
            RigidBody's part order.

        var_mult : float, default=0.
            Multiplier applied to detection noise variances based on the
            number of visible points.

        default_var : float, default=4.
            Variance used when no device- or bodypart-specific variances
            are stored.

        description : str, default=""
            Description of this configuration.

        Returns
        -------
        dict
            Primary key (``obs_config_id``) of the inserted configuration.
        """
        body_key = {'body_name': body_name}
        bps, coords = (RigidBody & body_key).load()
        bps = list(bps)
        body_parts = bps if body_parts is None else list(body_parts)
        assert sorted(body_parts) == sorted(bps), \
            f'`body_parts` must be a permutation of {bps}'
        dev_keys = list(dev_keys)
        if len(dev_keys) > 0:
            assert isinstance(noise_vars, (list, tuple))
            assert len(noise_vars) == len(dev_keys)
            noise_vars = {get_device_name(dev): v for dev, v in zip(dev_keys, noise_vars)}

        # standardize noise_vars
        if noise_vars is not None:
            _, _, noise_vars = config.ObservationConfig.standardize(coords, body_parts, noise_vars)

        with dj.conn().transaction:
            cls.insert1({**body_key, 'var_mult': var_mult, 'default_var': default_var, "description": description})
            key = {'obs_config_id': dj.conn().query('SELECT LAST_INSERT_ID()').fetchone()[0]}
            if isinstance(noise_vars, dict):
                for dev in dev_keys:
                    for var, bp in zip(noise_vars[get_device_name(dev)], body_parts):
                        rbp = RigidBody.BodyPart & body_key & {'body_part': bp}
                        cls.DeviceModelNoise.insert1({
                            **key,
                            **rbp.fetch1('KEY'),
                            **dev,
                            'var': var
                        })
            else:
                if isinstance(noise_vars, float):
                    noise_vars = (noise_vars,) * len(body_parts)
                if isinstance(noise_vars, tuple):
                    for var, bp in zip(noise_vars, body_parts):
                        rbp = RigidBody.BodyPart & body_key & {'body_part': bp}
                        cls.ModelNoise.insert1({
                            **key,
                            **rbp.fetch1('KEY'),
                            'var': var
                        })
        return key
        
    def load(self):
        """
        """
        tup = self.fetch1()
        del tup['obs_config_id']
        del tup['body_name']
        del tup['description']
        body_parts, tup['coords'] = (RigidBody & self.proj('body_name')).load()
        tup['bodyparts'] = body_parts

        if len(self.ModelNoise & self.proj())>0:
            noise_vars = (self.ModelNoise & self.proj()).fetch('var', order_by='part_id')
            assert len(noise_vars) == len(body_parts)
            tup['noise_vars'] = tuple(noise_vars)
        elif len(self.DeviceModelNoise & self.proj())>0:
            noise = self.DeviceModelNoise & self.proj()
            cams = (_linking_module.Device & noise).fetch('KEY')
            tup['noise_vars'] = {}
            for cam in cams:
                cam_name = get_device_name(cam)
                var = (noise & cam).fetch('var', order_by='part_id')
                assert len(var) == len(body_parts)
                tup['noise_vars'][cam_name] = tuple(var)
        else:
            tup['noise_vars'] = tup['default_var']
        del tup['default_var']
        return tup

@schema
class EnsembleConfig(dj.Manual):
    definition = """
    ens_config_id           : int unsigned auto_increment
    ---
    agg_method = 'median'   : enum('median', 'mean')    # method for aggregating estimates aross networks
    r_min                   : blob                      # minimum allowable measurement covariance for an ensemble-based smoother
    drop_low_lik = 1        : tinyint unsigned          # flag to delete estimates below a score threshold for an ensemble-based smoother
    description = ""        : varchar(255)      # description of this config
    """

    def load(self):
        tup = self.fetch1()
        del tup['ens_config_id']
        del tup['description']
        tup['drop_low_lik'] = bool(tup['drop_low_lik'])
        tup['R_min'] = tup.pop('r_min')
        return tup

@schema
class RunConfig(dj.Manual):
    definition = """
    run_config_id               : int unsigned auto_increment
    ---
    -> EKFConfig
    -> IMEKSConfig
    -> ProcNoiseConfig
    -> ObservationConfig
    -> [nullable] AccConfig
    -> [nullable] EnsembleConfig
    verbose = 1                 : tinyint unsigned  # Whether to log filter progress
    tolerance = null            : float             # Maximum allowable timestamp difference when aligning frames across cameras
    score_thresh = 0.5          : float             # Minimum confidence required to retain a keypoint detection
    dilate_missing = 10         : int               # Number of frames to dilate missing detections
    missing_block_max_dur = 10  : float             # Maximum duration (seconds) of a missing-data block before skipping segment
    min_len = 60                : float             # Minimum acceptable contiguous segment duration (seconds)
    min_obs = 1                 : int               # Minimum number of valid observations required per frame
    weigh_confidence = 1        : tinyint unsigned  # Whether to scale measurement covariance by confidence scores
    medfilt_window = 5          : int               # Window size for median filter used to identify spatial outliers
    outlier_thresh = 25.        : float             # Pixel-distance threshold for rejecting spatial outliers prior to filtering
    description = ""            : varchar(255)      # description of this config
    """

    def load(self):
        tup = self.fetch1()
        tup['verbose'] = bool(tup['verbose'])
        tup['weigh_confidence'] = bool(tup['weigh_confidence'])
        del tup['run_config_id']
        del tup['ekf_config_id']
        del tup['imeks_config_id']
        del tup['proc_config_id']
        del tup['obs_config_id']
        del tup['acc_config_id']
        del tup['ens_config_id']
        del tup['description']

        cfg = {
            'run': tup,
            'ekf': (EKFConfig & self.proj('ekf_config_id')).load(),
            'imeks':(IMEKSConfig & self.proj('imeks_config_id')).load(),
            'proc':(ProcNoiseConfig & self.proj('proc_config_id')).load(),
            'obs': (ObservationConfig & self.proj('obs_config_id')).load()
        }
        if len(EnsembleConfig & self.proj('ens_config_id'))>0:
            cfg['ens'] = (EnsembleConfig & self.proj('ens_config_id')).load()
        
        if  len(AccConfig & self.proj('acc_config_id'))>0:
            cfg['acc'] = (AccConfig & self.proj('acc_config_id')).load()
        return cfg

@schema
class IMEKSResult(dj.Computed):
    definition = """
    -> KeypointResultSet
    -> RunConfig
    ---
    -> Drive
    output_file     : varchar(255)
    """

    def make(self, key):
        from .run import run_imeks
        # load results and config
        dfs, cam_params = (KeypointResultSet & key).load()
        cfg = (RunConfig & key).load()

        # get storage drive
        drive_key = get_storage_drive()
        drive_path = Path(get_mount_point(drive_key))

        # Construct result directory
        sess_key = (_linking_module.Session & (KeypointResultSet & key)).fetch1('KEY')
        dirname = ''.join(self.full_table_name.replace('`','').split('.'))
        res_dir = drive_path / get_session_path(sess_key) / dirname
        res_dir.mkdir(mode=0o777, exist_ok=True, parents=True)
        out_file = res_dir/f'set_{key["set_id"]}_cfg_{key["run_config_id"]}.npz'

        run_imeks(cfg, cam_params, dfs=dfs, out_file = out_file)
        self.insert1({
            **key, **drive_key, 
            'output_file': str(out_file.relative_to(drive_path))
        })
    
@schema
class EnsIMEKSResult(dj.Computed):
    definition = """
    -> KeypointResultSet
    -> RunConfig
    ---
    -> Drive
    output_file     : varchar(255)
    """

    def make(self, key):
        from .run import run_ens_imeks
        # load results and config
        assert len(EnsembleConfig & (RunConfig & key).proj('ens_config_id'))>0
        assert len(KeypointDetector & (KeypointResultSet.Result & key))>1
        dfs, cam_params = (KeypointResultSet & key).load()
        cfg = (RunConfig & key).load()

        # get storage drive
        drive_key = get_storage_drive()
        drive_path = Path(get_mount_point(drive_key))

        # Construct result directory
        sess_key = (_linking_module.Session & (KeypointResultSet & key)).fetch1('KEY')
        dirname = ''.join(self.full_table_name.replace('`','').split('.'))
        res_dir = drive_path / get_session_path(sess_key) / dirname
        res_dir.mkdir(mode=0o777, exist_ok=True, parents=True)
        out_file = res_dir/f'set_{key["set_id"]}_cfg_{key["run_config_id"]}.npz'

        run_ens_imeks(cfg, cam_params, dfs=dfs, out_file = out_file)
        self.insert1({
            **key, **drive_key, 
            'output_file': str(out_file.relative_to(drive_path))
        })
    

@schema
class IMEKSAccResult(dj.Computed):
    definition = """
    -> KeypointResultSet
    -> IMURecording
    -> RunConfig
    ---
    -> Drive
    output_file     : varchar(255)
    """

    def make(self, key):
        from .run import run_imeks_acc
        # load results and config

        assert len(AccConfig & (RunConfig & key).proj('acc_config_id'))>0
        dfs, cam_params = (KeypointResultSet & key).load()
        start, end = (KeypointResultSet & key).fetch1('start_time', 'end_time')
        acc_ts, acc = get_imu_data(key)
        mask = np.ones(acc_ts.size, dtype=bool)
        if start is not None:
            mask[acc_ts<start] = False
        if end is not None:
            mask[acc_ts>end] = False
        acc = acc[mask]
        acc_ts = acc_ts[mask]
        cfg = (RunConfig & key).load()

        # get storage drive
        drive_key = get_storage_drive()
        drive_path = Path(get_mount_point(drive_key))

        # Construct result directory
        sess_key = (_linking_module.Session & (KeypointResultSet & key)).fetch1('KEY')
        dirname = ''.join(self.full_table_name.replace('`','').split('.'))
        res_dir = drive_path / get_session_path(sess_key) / dirname
        res_dir.mkdir(mode=0o777, exist_ok=True, parents=True)

        imu_key = (_linking_module.IMURecording & key).fetch1('KEY')
        imu_str = slugify('_'.join(f"{k}-{v}" for k,v in imu_key.items()))
        out_file = res_dir/f'set_{key["set_id"]}_cfg_{key["run_config_id"]}_{imu_str}.npz'

        run_imeks_acc(cfg, cam_params, acc, acc_ts, dfs=dfs, out_file = out_file)
        self.insert1({
            **key, **drive_key, 
            'output_file': str(out_file.relative_to(drive_path))
        })
    
@schema
class EnsIMEKSAccResult(dj.Computed):
    definition = """
    -> KeypointResultSet
    -> IMURecording
    -> RunConfig
    ---
    -> Drive
    output_file     : varchar(255)
    """

    def make(self, key):
        from .run import run_ens_imeks_acc
        # load results and config
        assert len(AccConfig & (RunConfig & key).proj('acc_config_id'))>0
        assert len(EnsembleConfig & (RunConfig & key).proj('ens_config_id'))>0
        assert len(KeypointDetector & (KeypointResultSet.Result & key))>1
        dfs, cam_params = (KeypointResultSet & key).load()
        start, end = (KeypointResultSet & key).fetch1('start_time', 'end_time')
        acc_ts, acc = get_imu_data(key)
        mask = np.ones(acc_ts.size, dtype=bool)
        if start is not None:
            mask[acc_ts<start] = False
        if end is not None:
            mask[acc_ts>end] = False
        acc = acc[mask]
        acc_ts = acc_ts[mask]
        cfg = (RunConfig & key).load()

        # get storage drive
        drive_key = get_storage_drive()
        drive_path = Path(get_mount_point(drive_key))

        # Construct result directory
        sess_key = (_linking_module.Session & (KeypointResultSet & key)).fetch1('KEY')
        dirname = ''.join(self.full_table_name.replace('`','').split('.'))
        res_dir = drive_path / get_session_path(sess_key) / dirname
        res_dir.mkdir(mode=0o777, exist_ok=True, parents=True)
        
        imu_key = (_linking_module.IMURecording & key).fetch1('KEY')
        imu_str = slugify('_'.join(f"{k}-{v}" for k,v in imu_key.items()))
        out_file = res_dir/f'set_{key["set_id"]}_cfg_{key["run_config_id"]}_{imu_str}.npz'

        run_ens_imeks_acc(cfg, cam_params, acc, acc_ts, dfs=dfs, out_file = out_file)
        self.insert1({
            **key, **drive_key, 
            'output_file': str(out_file.relative_to(drive_path))
        })
    
def load(self, use_acc, **load_kwargs):
    from .io import iMEKSResult
    drive_path = Path(get_mount_point((_linking_module.Drive & self).fetch1('KEY')))
    res = np.load(drive_path/self.fetch1('output_file'))
    cfg = (RunConfig & self).load()
    return iMEKSResult.load(res, cfg, use_acc=use_acc, **load_kwargs)

def load_with_acc(self, **kwargs):
    return load(self, True, **kwargs)

def load_no_acc(self, **kwargs):
    return load(self, False, **kwargs)

IMEKSResult.load = load_no_acc
EnsIMEKSResult.load = load_no_acc
IMEKSAccResult.load = load_with_acc
EnsIMEKSAccResult.load = load_with_acc


def plot(self, lw = .5, s = .5, alpha = .8, cmap = 'viridis', 
         pos_entropy_range = (None, None), 
         rot_entropy_range = (None, None), 
         confidence_thresh = 0.7, t_start = 0, t_end = np.inf):
    from matplotlib import pyplot as plt
    res = self.load(pos_entropy_range=pos_entropy_range, rot_entropy_range=rot_entropy_range)
    res = res.subset_time(t_start, t_end)
    mask = res.confidence < confidence_thresh
    pos = res.pos.copy()
    pos[mask] = np.nan
    ptp = np.nanmax(pos, axis=0) - np.nanmin(pos, axis=0)
    fig, ax = plt.subplots(2,3,figsize=(7,7 * ptp[1]/ptp[0]), 
                           width_ratios = [ptp[0],ptp[2], 
                                           min(ptp[2],ptp[0])/10], 
                           height_ratios=[ptp[2],ptp[1]],
                        gridspec_kw={'wspace':0.05, 'hspace':0.05})
    ax[1,0].plot(pos[:,0],pos[:,1], lw=lw, alpha=alpha, c = 'k')
    ax[1,0].scatter(pos[:,0], pos[:,1], s = s, c=res.t, zorder=2, alpha=alpha, cmap=cmap)
    ax[1,0].set_ylim(ax[1,0].get_ylim()[::-1])
    ax[1,0].set_ylabel('y [mm]')
    ax[1,0].set_xlabel('x [mm]')

    ax[0,0].plot(pos[:,0],pos[:,2], lw=lw, alpha=alpha, c = 'k')
    ax[0,0].scatter(pos[:,0], pos[:,2], s = s, c=res.t, zorder=2, alpha=alpha, cmap=cmap)
    ax[0,0].set_xlim(ax[1,0].get_xlim())
    ax[0,0].set_ylim(ax[0,0].get_ylim()[::-1])
    ax[0,0].set_xticks([])
    ax[0,0].set_ylabel('z [mm]')

    ax[0,1].axis('off')
    ax[1,1].plot(pos[:,2],pos[:,1], lw=lw, alpha=alpha, c = 'k')
    im = ax[1,1].scatter(pos[:,2], pos[:,1], s = s, c=res.t, zorder=2, alpha=alpha, cmap=cmap)
    ax[1,1].set_ylim(ax[1,0].get_ylim())
    ax[1,1].set_xlim(ax[0,0].get_ylim())
    ax[1,1].set_yticks([])
    ax[1,1].set_xlabel('z [mm]')
    ax[0,2].axis('off')
    fig.colorbar(im, cax=ax[1,2], label='time [s]')
    return fig, ax

IMEKSResult.plot = plot
EnsIMEKSResult.plot = plot
IMEKSAccResult.plot = plot
EnsIMEKSAccResult.plot = plot

def add_common():
    for ingestor in ResultIngestBase.__subclasses__():
        KeypointDetectionFramework.insert1(
            {'framework_name': ingestor.framework_name}
        , skip_duplicates = True)
    if len(EKFConfig())==0:
        EKFConfig.insert1({'description': 'default'})
    if len(IMEKSConfig())==0:
        IMEKSConfig.insert1({'description': 'default'})
    if len(ProcNoiseConfig())==0:
        ProcNoiseConfig.insert1({'description': 'default'})
    if len(AccConfig())==0:
        AccConfig.insert1({'description': 'default'})
    if len(EnsembleConfig())==0:
        EnsembleConfig.insert1({'r_min':0., 'description': 'default'})