from .filters import PoseEstimator, iMEKS, iMEKSAcc
from .utils import get_bounds
from .io import load_dlc, load_dlc_ensemble, iMEKSResult
from .config import runConfig
from typing import Union
from scipy import ndimage
import os
import pandas as pd
import numpy as np
import traceback

def _find_contiguous(
    missing: np.ndarray, t:np.ndarray, 
    dilate_missing:int=10, missing_block_max_dur:float=10
) -> list[tuple[float,float]]:
    """
    Identify contiguous observable time segments separated by long missing blocks.

    Missing frames are first dilated (binary morphological dilation) to expand
    short gaps. Contiguous missing blocks longer than `missing_block_max_dur`
    seconds are treated as boundaries between independent filtering segments.

    Parameters
    ----------
    missing : np.ndarray, shape (N,)
        Boolean array where True indicates insufficient observations
        at a timepoint.

    t : np.ndarray, shape (N,)
        Monotonically increasing timestamps.

    dilate_missing : int, default=10
        Number of dilation iterations applied to the missing mask.
        Expands short missing gaps before segmentation.

    missing_block_max_dur : float, default=10
        Minimum duration (seconds) for a missing block to trigger
        a segment break.

    Returns
    -------
    bounds : list of tuple[int, int]
        List of (start_idx, end_idx) index pairs defining contiguous,
        observable segments. The end index is exclusive.
    """
    dt = np.median(np.diff(t))
    n = t.size
    starts, ends = get_bounds(ndimage.binary_dilation(missing, iterations=dilate_missing))
    durs = np.append(t, t[-1] + dt)[ends] - t[starts]
    
    st = 0
    bounds = []
    for i in np.where(durs>missing_block_max_dur)[0]:
        if (starts[i] - st)>0: 
            # handles if the first block of nans starts at the begining
            bounds.append((st,starts[i]))
        st = ends[i]
    if st<n:
        bounds.append((st,n))
    return bounds

def _run_filter_segments(
    y:np.ndarray, t:np.ndarray, w:np.ndarray, 
    R:np.ndarray, cfg:runConfig, 
    bounds:list[tuple[float,float]], 
    u:np.ndarray=None, wu:np.ndarray=None
) -> tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    """
    Run the filter independently on contiguous observable segments.

    For each segment defined in `bounds`, the filter is executed if the
    segment duration exceeds `min_len`. Shorter segments are skipped.
    Results are written back into full-length arrays with NaNs outside
    processed segments.

    Parameters
    ----------
    y : np.ndarray
        Measurement array for the full session.

    t : np.ndarray, shape (N,)
        Timestamps corresponding to measurements.

    w : np.ndarray
        Process noise covariance matrix.

    R : np.ndarray
        Measurement covariance array (per timepoint).

    cfg : runConfig
        Configuration object containing filter instance and
        hyperparameters.

    bounds : list of tuple[int, int]
        Contiguous (start_idx, end_idx) segments to process.

    u : np.ndarray, optional
        Control inputs (e.g., IMU measurements), if required by the filter.

    wu : np.ndarray, optional
        Control noise covariance.

    Returns
    -------
    result: iMEKSResult
        An iMEKSResult object containing:
            pos: [N x 3] position estimates (NaN outside processed segments)
            quat: [N x 4] orientation estimates as quaternions (NaN outside processed segments)
            t: [N] timestamps
            P_pos: [N x 3 x 3] position covariance (NaN outside processed segments)
            P_rot: [N x 4 x 4] orientation covariance (NaN outside processed segments)
            coords: coordinate labels from cfg.obs.coords
            bodyparts: bodypart labels from cfg.obs.bodyparts 
    """

    n = t.size
    pos = np.full((n,3), np.nan)
    P_pos = np.full((n,3,3), np.nan)
    quat = np.full((n,4), np.nan)
    P_rot = np.full((n,3,3), np.nan)

    for idx, (i,j) in enumerate(bounds,1):
        st,en = t[i],t[j-1]
        if (en - st)>cfg.min_len:
            if cfg.verbose:
                print(f'filtering segment {idx} corresponding to timestamp range: [{st:.3f}, {en:.3f}]')
            if u is not None:
                x_hat, x_nominal, P_hat, _ = cfg.filt.run(y[i:j], t[i:j], w, R[i:j], u=u[i:j], wu=wu[i:j])
            else:
                x_hat, x_nominal, P_hat, _ = cfg.filt.run(y[i:j], t[i:j], w, R[i:j])
            if cfg.verbose:
                print('formatting output')
            pos[i:j], P_pos[i:j], quat[i:j], P_rot[i:j] = cfg.filt.format_output(x_hat, x_nominal, P_hat)
        elif cfg.verbose:
            print(f'skipping segment {idx} with duration {en - st:.3f}')
    
    return iMEKSResult.load(dict(pos=pos, quat=quat, t=t, P_pos=P_pos, P_rot=P_rot), cfg.to_dict())

def _do_imeks(
    y: np.ndarray,
    t: np.ndarray,
    R: np.ndarray,
    cfg: runConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Execute the iMEKS filter on segmented data.

    This function:
        1. Identifies contiguous observable segments.
        2. Constructs the process noise covariance matrix from `cfg`.
        3. Runs the filter on each valid segment.

    Parameters
    ----------
    y : np.ndarray
        Formatted measurement array.

    t : np.ndarray
        Timestamps.

    R : np.ndarray
        Measurement covariance array.

    cfg : runConfig
        Configuration object containing filter instance and
        hyperparameters.

    Returns
    -------
    See `_run_filter_segments`.
    """
    # find contiguous regions
    missing = np.isfinite(y).sum(axis=1)<cfg.min_obs
    bounds = _find_contiguous(missing, t, dilate_missing=cfg.dilate_missing, 
                              missing_block_max_dur=cfg.missing_block_max_dur)
    if cfg.verbose:
        print(f"{len(bounds)} contiguous segments found")

    # create the filter
    proc_noise = [cfg.proc.proc_noise]*6 if isinstance(cfg.proc.proc_noise,(float,int)) else cfg.proc.proc_noise
    wacc_max = [cfg.proc.wacc_max]*3 if isinstance(cfg.proc.wacc_max, (float, int)) else cfg.proc.wacc_max
    acc_max = [cfg.proc.acc_max]*3 if isinstance(cfg.proc.acc_max, (float, int)) else cfg.proc.acc_max
    w = np.diag(np.concatenate((proc_noise,acc_max,wacc_max)))**2
    return _run_filter_segments(y, t, w, R, cfg, bounds)

def _do_imeks_acc(
    y: np.ndarray,
    t: np.ndarray,
    R: np.ndarray,
    cfg: runConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Execute the accelerometer-augmented iMEKS filter on segmented data.

    Same as `_do_imeks`, but includes additional process noise terms
    for accelerometer bias drift.

    Parameters
    ----------
    y : np.ndarray
        Formatted measurement array.

    t : np.ndarray
        Timestamps.

    R : np.ndarray
        Measurement covariance array.

    cfg : runConfig
        Configuration object containing filter instance and
        hyperparameters, including accelerometer noise parameters.

    Returns
    -------
    See `_run_filter_segments`.
    """
    # find contiguous regions
    missing = np.isfinite(y).sum(axis=1)<cfg.min_obs
    bounds = _find_contiguous(missing, t, dilate_missing=cfg.dilate_missing, 
                              missing_block_max_dur=cfg.missing_block_max_dur)
    if cfg.verbose:
        print(f"{len(bounds)} contiguous segments found")

    # create the filter
    proc_noise = [cfg.proc.proc_noise]*6 if isinstance(cfg.proc.proc_noise,(float,int)) else cfg.proc.proc_noise
    wacc_max = [cfg.proc.wacc_max]*3 if isinstance(cfg.proc.wacc_max, (float, int)) else cfg.proc.wacc_max
    acc_max = [cfg.proc.acc_max]*3 if isinstance(cfg.proc.acc_max, (float, int)) else cfg.proc.acc_max
    b_a_drift_vel = [cfg.acc.b_a_drift_vel]*3 if isinstance(cfg.acc.b_a_drift_vel, (float, int)) else cfg.acc.b_a_drift_vel
    w = np.diag(np.concatenate((proc_noise,acc_max,wacc_max,b_a_drift_vel)))**2
    return _run_filter_segments(y, t, w, R, cfg, bounds)


def run_imeks(
    config: Union[dict, str, os.PathLike],
    cam_params: Union[list[dict[str, np.ndarray]], os.PathLike],
    files: list[os.PathLike] = None,
    timestamps: list[np.ndarray] = None,
    dfs: list[pd.DataFrame] = None,
    cams:list[str] = None,
    out_file: Union[str, os.PathLike] = None,
    **kwargs
)-> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    High-level entry point for running the iMEKS filter.

    This function:
        1. Loads configuration and camera calibration parameters.
        2. Loads and aligns DeepLabCut predictions.
        3. Formats measurements and covariances.
        4. Runs the iMEKS filter on valid segments.

    Parameters
    ----------
    config : dict or path-like
        Filter configuration dictionary or YAML file.

    cam_params : list or path-like
        Camera calibration parameters or path to calibration file.

    files, timestamps, dfs
        Inputs for loading DeepLabCut data (see `load_dlc`).

    cams : list of str, optional
        Camera subset and ordering.

    **kwargs
        Additional configuration overrides.

    Returns
    -------
    results : iMEKSResult
        Filter outputs and metadata encapsulated in an iMEKSResult object.
    """
    
    cfg = runConfig.load(config,cam_params,cams=cams,**kwargs)

    y,t = load_dlc(files = files, timestamps=timestamps, dfs = dfs,
                   bodyparts=cfg.obs.bodyparts, tolerance=cfg.tolerance, cams=cams)
    y,t,R = iMEKS.format_input(
        y,t, dlc_vars= cfg.obs.noise_vars, 
        var_mult= cfg.obs.var_mult,
        medfilt_window=cfg.medfilt_window,
        outlier_thresh=cfg.outlier_thresh,
        score_thresh=cfg.score_thresh,
        weigh_confidence=cfg.weigh_confidence
    )
    
    result = _do_imeks(y,t,R,cfg)
    
    if out_file is not None:
        try:
            result.write(out_file)
        except:
            print("WARNING: failed to write output file. Caught the following:")
            traceback.print_exc()
    return result



def run_ens_imeks(
    config: Union[dict, str, os.PathLike],
    cam_params: Union[list[dict[str, np.ndarray]], os.PathLike],
    files: list[os.PathLike] = None,
    timestamps: list[np.ndarray] = None,
    dfs: list[pd.DataFrame] = None,
    cams:list[str] = None,
    out_file: Union[str, os.PathLike] = None,
    **kwargs
)-> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run ensemble iMEKS filtering across multiple DLC models.

    Loads ensemble predictions, aggregates them into a single
    measurement stream, and runs the iMEKS filter.

    Parameters
    ----------
    config : dict or path-like
        Filter configuration dictionary or YAML file.

    cam_params : list or path-like
        Camera calibration parameters or path to calibration file.

    files, timestamps, dfs
        Inputs for loading DeepLabCut data (see `load_dlc_ensemble`).

    cams : list of str, optional
        Camera subset and ordering.
    
    Returns
    -------
    results : iMEKSResult
        Filter outputs and metadata encapsulated in an iMEKSResult object.
    """

    cfg = runConfig.load(config,cam_params,cams=cams,**kwargs)

    ys,t = load_dlc_ensemble(files = files, timestamps=timestamps, dfs = dfs,
                   bodyparts=cfg.obs.bodyparts, tolerance=cfg.tolerance, cams=cams)
    
    y,t,R = iMEKS.format_ensemble_input(
        ys,t, R_min = cfg.ens.R_min,
        drop_low_lik=cfg.ens.drop_low_lik,
        weigh_confidence=cfg.weigh_confidence,
        agg_method=cfg.ens.agg_method,
        medfilt_window=cfg.medfilt_window,
        outlier_thresh=cfg.outlier_thresh,
        score_thresh=cfg.score_thresh
    )
    
    result = _do_imeks(y,t,R,cfg)
    
    if out_file is not None:
        try:
            result.write(out_file)
        except:
            print("WARNING: failed to write output file. Caught the following:")
            traceback.print_exc()
    return result


def run_imeks_acc(
    config: Union[dict, str, os.PathLike],
    cam_params: Union[list[dict[str, np.ndarray]], os.PathLike],
    acc, acc_timestamps,
    files: list[os.PathLike] = None,
    timestamps: list[np.ndarray] = None,
    dfs: list[pd.DataFrame] = None,
    cams:list[str] = None,
    out_file: Union[str, os.PathLike] = None,
    **kwargs
)-> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run accelerometer-augmented iMEKS filtering.

    Extends `run_imeks` by incorporating accelerometer data
    into the measurement model.

    Parameters
    ----------
    acc : np.ndarray
        Accelerometer measurements.

    acc_timestamps : np.ndarray
        Accelerometer timestamps.

    Other parameters
        Same as `run_imeks`.

    Returns
    -------
    results : iMEKSResult
        Filter outputs and metadata encapsulated in an iMEKSResult object.
    """
    cfg = runConfig.load(config,cam_params,cams=cams,use_acc=True,**kwargs)

    y,t = load_dlc(files = files, timestamps=timestamps, dfs = dfs,
                   bodyparts=cfg.obs.bodyparts, tolerance=cfg.tolerance, cams=cams)
    
    y,t,R = iMEKSAcc.format_input(
        y,t, acc, acc_timestamps, dlc_vars= cfg.obs.noise_vars, 
        var_mult= cfg.obs.var_mult,
        medfilt_window=cfg.medfilt_window,
        outlier_thresh=cfg.outlier_thresh,
        score_thresh=cfg.score_thresh,
        weigh_confidence=cfg.weigh_confidence,
        acc_var_floor = cfg.acc.acc_var_floor,
        acc_var_scale = cfg.acc.acc_var_scale,
        acc_var_win = cfg.acc.acc_var_win
    )
    
    result = _do_imeks_acc(y,t,R,cfg)
    
    if out_file is not None:
        try:
            result.write(out_file)
        except:
            print("WARNING: failed to write output file. Caught the following:")
            traceback.print_exc()
    return result


def run_ens_imeks_acc(
    config: Union[dict, str, os.PathLike],
    cam_params: Union[list[dict[str, np.ndarray]], os.PathLike],
    acc, acc_timestamps,
    files: list[os.PathLike] = None,
    timestamps: list[np.ndarray] = None,
    dfs: list[pd.DataFrame] = None,
    cams:list[str] = None,
    out_file: Union[str, os.PathLike] = None,
    **kwargs
)-> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run ensemble iMEKS filtering with accelerometer input.

    Combines ensemble DLC predictions and IMU data before
    running the accelerometer-augmented iMEKS filter.

    Parameters
    ----------
    acc : np.ndarray
        Accelerometer measurements.

    acc_timestamps : np.ndarray
        Accelerometer timestamps.

    Other parameters
        Same as `run_ens_imeks`.

    Returns
    -------
    results : iMEKSResult
        Filter outputs and metadata encapsulated in an iMEKSResult object.
    """
    cfg = runConfig.load(config,cam_params,use_acc=True,cams=cams,**kwargs)
    ys,t = load_dlc_ensemble(files = files, timestamps=timestamps, dfs = dfs,
                            bodyparts=cfg.obs.bodyparts, tolerance=cfg.tolerance, cams=cams)

    y,t,R = iMEKSAcc.format_ensemble_input(
        ys,t, acc, acc_timestamps,
        R_min = cfg.ens.R_min,
        drop_low_lik=cfg.ens.drop_low_lik,
        weigh_confidence=cfg.weigh_confidence,
        agg_method=cfg.ens.agg_method,
        medfilt_window=cfg.medfilt_window,
        outlier_thresh=cfg.outlier_thresh,
        score_thresh=cfg.score_thresh,
        acc_var_floor = cfg.acc.acc_var_floor,
        acc_var_scale = cfg.acc.acc_var_scale,
        acc_var_win = cfg.acc.acc_var_win
    )
    
    result = _do_imeks_acc(y,t,R,cfg)
    
    if out_file is not None:
        try:
            result.write(out_file)
        except:
            print("WARNING: failed to write output file. Caught the following:")
            traceback.print_exc()
 
    return result
