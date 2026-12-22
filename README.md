# EiMEKS

**E**nsemble **i**terative **M**ultiplicative **E**xtended **K**alman **S**moother: 6-DOF rigid-body pose (position and attitude) estimated directly from multi-view 2-D keypoint detections, with time-resolved uncertainty.

EiMEKS treats the detected keypoints as noisy measurements of a rigid body seen by calibrated cameras. It does not triangulate keypoints and fit a model to them afterward. Instead, the rigid model is built into the observation model, which means:

- a keypoint seen by only one camera still contributes to the estimate;
- each detection is tested against the pose predicted for its view, so outliers are rejected per view;
- occluded keypoints stay constrained by the visible ones and by the estimated linear and angular velocity;
- every frame comes with a posterior covariance and a confidence score in physical units: the probability that position and attitude errors fall within tolerances you choose;
- accelerometer measurements from a head-mounted IMU can optionally be fused in.

The method is described in [citation]. Although it was developed for head pose, nothing in it is specific to the head: any rigid body tracked with three or more non-collinear keypoints can be estimated the same way.

## Variants

| Function | Detector input | Accelerometer |
|---|---|---|
| `run_imeks` | single network | no |
| `run_ens_imeks` | ensemble of networks | no |
| `run_imeks_acc` | single network | yes |
| `run_ens_imeks_acc` | ensemble of networks | yes |

In the ensemble variants, detections are aggregated across networks (median by default) and the measurement noise of each detection is set from the ensemble's variance. In the single-network variants, each keypoint has a fixed noise variance.

## Installation

The simplest route is the conda environment file, which installs EiMEKS and everything needed to run the example notebook:

```bash
git clone https://github.com/Siapas-Laboratory/eimeks-code.git
cd eimeks
conda env create -f environment.yml
conda activate eimeks
python -m ipykernel install --user --name eimeks --display-name "Python (eimeks)"
```

The last line registers the environment as a Jupyter kernel, so that the [example notebook](#example) can be run with it.

Alternatively, install the package into an existing environment with pip:

```bash
git clone https://github.com/Siapas-Laboratory/eimeks-code.git
cd eimeks
pip install -e .
```

Requirements: Python ≥ 3.10, JAX, Flax, NumPy, SciPy, pandas, OpenCV (`opencv-python`) and PyYAML. The example notebook also needs `matplotlib` and `ipykernel`, which `environment.yml` includes. The optional DataJoint pipeline also requires `datajoint`.

JAX runs on CPU by default. For GPU support, install the JAX build for your CUDA version following the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html), after creating the environment.

## Quick start

```python
from eimeks.run import run_ens_imeks

cams = ["top", "side"]
result = run_ens_imeks(
    config="config.yaml",                 # filter configuration (see below)
    cam_params="calibration.toml",        # Anipose-style calibration
    files=[                               # one dict per network: camera -> DLC .h5
        {"top": "net1/top.h5", "side": "net1/side.h5"},
        {"top": "net2/top.h5", "side": "net2/side.h5"},
    ],
    timestamps=[{"top": t_top, "side": t_side}] * 2,   # camera -> (T,) seconds
    cams=cams,                            # camera order (default: sorted names)
    out_file="pose.npz",                  # optional: save the result
)

result.pos      # (T, 3) position of the body-frame origin, world frame
result.quat     # (T, 4) attitude as a unit quaternion [w, x, y, z] (body -> world)
result.P_pos    # (T, 3, 3) position covariance
result.P_rot    # (T, 3, 3) attitude covariance (body-frame rotation vector)
result.t        # (T,) timestamps
result.confidence  # (T,) confidence score (see Outputs)
```

Any configuration field can also be overridden by keyword, for example `run_ens_imeks(..., R_min=6.25, iter_tol=1e-3)`.

For a complete, runnable walkthrough, see the [example notebook](#example).

For accelerometer integration, also pass the accelerometer samples and their timestamps:

```python
from eimeks.run import run_ens_imeks_acc

result = run_ens_imeks_acc(
    "config.yaml", "calibration.toml",
    acc, acc_timestamps,             # (N, 3) in units of g, body-frame axes; (N,) seconds
    files=files, timestamps=timestamps, cams=cams,
)
```

## Inputs

### Keypoint detections

Detections are DeepLabCut outputs: x, y and likelihood for each bodypart. Pass them in one of two ways:

- **Files:** `files` maps camera name → DLC `.h5` file, and `timestamps` maps camera name → frame times. The frame times can be a `(T,)` array or a path to a `.npy` file.
- **Loaded DataFrames:** `dfs` maps camera name → DLC DataFrame, indexed by timestamp, with the scorer level already dropped.

For the ensemble variants, pass a list of these dictionaries, one per network. Every network must produce the same aligned timestamps.

Frames from different cameras are matched to the first camera's timestamps, to within `tolerance` (seconds). By default the tolerance is half the shortest frame period across cameras. `cams` sets the camera order and must match the calibration. If you leave it out, cameras are sorted by name.

Only the bodyparts listed in `obs.bodyparts` are used, in that order.

### Camera calibration

Pass an [Anipose](https://anipose.readthedocs.io)-style `calibration.toml`, or the equivalent dictionary. It has one entry per camera, with `name`, `matrix` (3×3 intrinsics), `distortions` (OpenCV order `(k1, k2, p1, p2[, k3])`), and world-to-camera `rotation` (a Rodrigues vector) and `translation`. Use `cams` to select and order cameras by `name`.

The observation model is a pinhole camera with OpenCV radial-tangential distortion. Fisheye distortion is not currently supported.

### Rigid-body model

`obs.coords` holds the 3-D coordinates of each keypoint in the body frame, in the same units as the calibration (typically mm). The body frame's origin and axes define what `pos` and `quat` refer to.

- **Markers or LEDs of known geometry:** take `coords` from the design.
- **Anatomical keypoints:** `iMEKS.approx_head_model(y, cam_params)` estimates a model from data. It triangulates frames where every keypoint is detected, picks the most typical frame, and levels it to the median pitch and roll. The heading of the result is arbitrary, so rotate it so that x points forward.

### Accelerometer

Accelerometer samples must be calibrated to units of g and rotated so that their axes are aligned with the body frame. Its z-axis must point down when the head is level, matching a world frame whose z-axis points along gravity. The samples are low-pass filtered (2nd-order Butterworth, 2 Hz) and matched to the nearest video frame. The filter estimates the slowly drifting bias.

Set `acc.true_pos` to the position of the accelerometer in the body frame, in the same units as `coords`. Internally, the accelerometer model is evaluated in a frame centred on the sensor, and the estimates are converted back to the body origin, so `coords`, `pos` and `pt3d` all refer to the body frame as usual.

## Configuration

Settings are read from a YAML file (or a dict) with the sections below. Keyword arguments to the `run_*` functions override any field by name.

```yaml
obs:
  bodyparts: [nose, neck, leftEar, rightEar]
  coords:                         # (n_bodyparts, 3), body frame, mm
    - [ 25.0,  0.0, 0.0]
    - [-20.0,  0.0, 0.0]
    - [  0.0, -15.0, -5.0]
    - [  0.0,  15.0, -5.0]
  noise_vars: [6.25, 11.6, 11.6, 16.0]   # single-network variance per keypoint, px^2
  var_mult: 0.0

ens:
  R_min: 6.25                     # ensemble variants: variance added to the ensemble variance, px^2
  agg_method: median
  drop_low_lik: true

proc:                             # process noise
  proc_noise: 0.01                # std per unit time for position and attitude
  acc_max: [3000, 3000, 2000]     # max expected linear acceleration, mm/s^2
  wacc_max: [50, 50, 100]         # max expected angular acceleration, rad/s^2

imeks:
  v_k: 5.0                        # linear velocity damping, 1/s
  w_k: 24.0                       # angular velocity damping, 1/s
  alpha: 0.001                    # outlier test significance level
  bonferroni: true

ekf:
  max_update_iters: 200           # extra iterations after the first update
  iter_tol: 1.0e-6
  reject_outliers: true

acc:                              # accelerometer variants only
  true_pos: [0.0, -20.0, -15.0]   # accelerometer position in the body frame, mm
  b_a_drift_vel: 0.01             # bias random-walk std per unit time, g/s
  acc_var_floor: 0.01             # minimum measurement variance, g^2
  acc_var_scale: 0.1
  acc_var_win: 2.0                # rolling-variance window, s

run:
  score_thresh: 0
  weigh_confidence: true
  medfilt_window: 5
  outlier_thresh: 25
```

The values above are those used in the paper, with an illustrative head model. The code defaults match them, except that the paper used a conservative ceiling of `max_update_iters: 200` (default `100`). Dataset-dependent settings (`coords`, `noise_vars`, `R_min`, `true_pos`, and `min_obs`) must be set for each setup.

### Reference

**`obs`: observation model**

| Field | Default | Description |
|---|---|---|
| `bodyparts` | required | Bodypart names, in the order of `coords`. |
| `coords` | required | `(n, 3)` keypoint coordinates in the body frame. |
| `noise_vars` | `4.0` | Single-network measurement variance (px²). One value for all keypoints, one per keypoint, or a dict mapping camera to a per-keypoint list. We recommend the network's per-keypoint test MSE. |
| `var_mult` | `0.0` | Variance (px²) added to every detection in a frame for each missing keypoint detection in that frame. |

**`ens`: ensemble variants**

| Field | Default | Description |
|---|---|---|
| `R_min` | `0.0` | Variance (px²) added to the ensemble variance of each detection. The smallest per-keypoint test MSE is a reasonable choice. |
| `agg_method` | `median` | How to combine detections across networks: `median` or `mean`. |
| `drop_low_lik` | `true` | Drop detections whose mean likelihood is below `score_thresh`. |

**`proc`: process noise.** The noise is diagonal and scales with the time step. Its standard deviations are set to the largest expected rate of change of each state.

| Field | Default | Description |
|---|---|---|
| `proc_noise` | `0.01` | Std per unit time for position and attitude. |
| `acc_max` | `(3000, 3000, 2000)` | Max expected linear acceleration per axis (mm/s²). |
| `wacc_max` | `(50, 50, 100)` | Max expected angular acceleration per axis (rad/s²). |

**`imeks`: process model and outlier rejection**

| Field | Default | Description |
|---|---|---|
| `v_k` | `5.0` | Linear velocity damping (1/s). |
| `w_k` | `24.0` | Angular velocity damping (1/s). |
| `k`, `z_t` | `0.0` | Optional restoring force pulling z toward `z_t`. |
| `alpha` | `0.001` | Significance level of the χ² outlier test applied to each detection (and to the accelerometer reading). |
| `bonferroni` | `true` | Bonferroni-correct `alpha` across all of a frame's sub-observations. |

**`ekf`: measurement update**

| Field | Default | Description |
|---|---|---|
| `causal` | `false` | Filter only, without the backward smoothing pass. Suitable for real-time and closed-loop use. |
| `reject_outliers` | `true` | Apply the χ² outlier test. |
| `max_update_iters` | `100` | Maximum iterations after the first update; the total is at most `max_update_iters + 1`. Iteration stops early once converged. |
| `iter_tol` | `1e-6` | Stop iterating once the norm of the update step falls below this value. |
| `approx_obs_jac` | `false` | Use an autodiff Jacobian instead of the analytic one (for debugging). |

**`acc`: accelerometer variants**

| Field | Default | Description |
|---|---|---|
| `true_pos` | `(0, 0, 0)` | Position of the accelerometer in the body frame (same units as `coords`). |
| `b_a_drift_vel` | `0.01` | Bias random-walk std per unit time (g/s). |
| `acc_var_floor` | `0.01` | Minimum accelerometer measurement variance (g²). |
| `acc_var_scale` | `0.1` | Scale applied to the rolling variance of the filtered signal. |
| `acc_var_win` | `2.0` | Rolling-variance window (s). |

**`run`: preprocessing and segmentation**

| Field | Default | Description |
|---|---|---|
| `score_thresh` | `0.0` | Discard detections below this likelihood before filtering. |
| `weigh_confidence` | `true` | Divide measurement variances by detection confidence. |
| `medfilt_window` | `5` | Median-filter window (frames) for the pre-screening step. |
| `outlier_thresh` | `25` | Discard detections farther than this from the median-filtered trajectory (px). |
| `min_obs` | `1` | Minimum number of valid pixel coordinates in a frame (two per detected keypoint); frames with fewer count as missing. |
| `dilate_missing` | `10` | Dilation (frames) applied to missing frames before segmentation. |
| `missing_block_max_dur` | `10` | Missing blocks longer than this (s) split the recording into separate segments. |
| `min_len` | `60` | Skip segments shorter than this (s). |
| `tolerance` | auto | Maximum timestamp difference (s) when matching frames across cameras. By default, half the shortest frame period. |
| `verbose` | `true` | Print progress. |

### Tuning

- **Measurement noise.** Use the network's test-set error. Take the per-keypoint MSE for `noise_vars`, and the smallest per-keypoint MSE for `R_min`.
- **Process noise.** Set `acc_max` and `wacc_max` to the largest accelerations you expect from the animal. In the paper, one set of process-noise parameters worked for rats and degus across all datasets.
- **Iterations.** The iterated update stops as soon as successive iterates differ by less than `iter_tol`, or after `max_update_iters` iterations. Frames that never reach the tolerance run all the way to the ceiling and dominate runtime, so either relaxing `iter_tol` (the example notebook compares `1e-3` with the paper's `1e-6`) or lowering `max_update_iters` (the paper used a conservative ceiling of 200) speeds things up considerably. Check that the estimates agree with the stricter settings on your own data.

## Outputs

The `run_*` functions return an `iMEKSResult`. Frames outside processed segments are NaN.

| Attribute | Shape | Description |
|---|---|---|
| `pos`, `P_pos` | `(T, 3)`, `(T, 3, 3)` | Position of the body-frame origin and its covariance, world frame. |
| `quat`, `P_rot` | `(T, 4)`, `(T, 3, 3)` | Attitude (body → world, Hamilton `[w, x, y, z]`) and the covariance of the body-frame attitude error, as a rotation vector (rad). |
| `eul`, `P_eul` | `(T, 3)`, `(T, 3, 3)` | Attitude as intrinsic ZYX Euler angles (yaw, pitch, roll; rad) with first-order covariance. |
| `pt3d` | `(T, n, 3)` | Model keypoints placed at the estimated pose. |
| `pos_entropy`, `rot_entropy` | `(T,)` | Differential entropy of the position and attitude posteriors. |
| `confidence` | `(T,)` | Confidence score; see below. |

**Confidence scores.** `pos_confidence` is the posterior probability that the position error is below `pos_thresh` (mm). `rot_confidence` is the same for the attitude error and `rot_thresh` (radians). `confidence` is the smaller of the two. Both are estimated by quasi-Monte Carlo integration with 2^`m` Sobol samples. The defaults are 10 mm and 15°. To use other tolerances, reload the result:

```python
from eimeks.io import iMEKSResult
import numpy as np

res = iMEKSResult.load("pose.npz", "config.yaml",
                       pos_thresh=13, rot_thresh=np.radians(30))
good = res[res.confidence > 0.95]
```

A reasonable choice for `pos_thresh` is half the distance between the two closest keypoints. With `break_ties=True`, frames where every sample falls inside the tolerance get distinct scores just below 1, ordered by posterior spread. This is useful for ROC analyses and doesn't change which frames pass a threshold.

**Other methods:**
- `get_credible_interval(alpha)`: per-axis credible intervals for position and Euler angles.
- `project(cam_params)`: projects `pt3d` into each camera for overlays.
- `subset_time(start, end)`: returns the frames in that time range. Indexing (`res[mask]`) also works.
- `write(path)`: saves the result as `.npz`.

## Lower-level API

The `run_*` functions handle loading, preprocessing, segmentation and output formatting. To work with the filter directly:

```python
from eimeks.filters import iMEKS

filt = iMEKS.create(coords, cam_params, v_k=5.0, max_update_iters=200)
y, t, R = iMEKS.format_ensemble_input(ys, t, R_min=6.25)
x_hat, nom_hat, P_hat, masks = filt.run(y, t, w, R)
pos, P_pos, quat, P_rot = filt.format_output(x_hat, nom_hat, P_hat)
```

Here `w` is the diagonal matrix of process-noise variances per unit time. The state vector is `[p, δθ, v, δω]` (plus `b_a` for `iMEKSAcc`), and the nominal state is `[q, ω]`. The filter is built on `esEKF`, a general error-state iterated EKF/RTS smoother in JAX. Subclasses supply `predict`, `batch_observe`, `reset_errors`, `prior_offset` and `initialize`. `validate_observations()` checks the analytic observation Jacobian against autodiff.

## Example

[`notebooks/eimeks_workflow.ipynb`](notebooks/eimeks_workflow.ipynb) walks through EiMEKS on a 5-minute segment of one of the LED open-field recordings from the paper (two cameras, three head-mounted LEDs, a five-network DeepLabCut ensemble and the head-mounted accelerometer). It shows how to:

- specify the detection, timestamp and calibration files for each camera and network;
- load and inspect the raw detections with `load_dlc_ensemble`;
- build a configuration as a dictionary or a YAML file, with the paper's settings for this dataset, and override fields by keyword;
- run EiMEKS (`run_ens_imeks`), iMEKS (`run_imeks`) and iMEKS+Acc (`run_imeks_acc`), including how to pass accelerometer data;
- plot the estimated trajectory and the position and attitude traces;
- trade accuracy for speed by relaxing the convergence tolerance (`iter_tol=1e-3` versus the paper's `1e-6`) and compare the resulting estimates.

The data for the segment are in [`data/rat-leds/`](data/rat-leds/), laid out as one folder per camera containing one DeepLabCut `.h5` file per network (`shuffle1.h5` … `shuffle5.h5`) and the frame timestamps (`timestamps.npy`), together with `calibration.toml`, `config.yaml` and the accelerometer samples (`acc.npz`, arrays `acc` and `ts`). This layout is only a convention of the example: the `run_*` functions take explicit file paths.

## DataJoint pipeline (optional)

`eimeks.element` provides a DataJoint element for running EiMEKS in a lab database. It has tables for keypoint results, rigid-body models, configurations, and results for each variant (`IMEKSResult`, `EnsIMEKSResult`, `IMEKSAccResult`, `EnsIMEKSAccResult`). Activate it with a linking module. That module provides the upstream `Session`, `Device`, `Drive` and `IMURecording` tables, and the helper functions listed in `activate`'s docstring.

```python
from eimeks import element
element.activate("my_eimeks", linking_module="my_lab.pipeline")
```

## Citation

If you use EiMEKS, please cite:

```bibtex
[citation]
```

## License

EiMEKS is released under the [MIT License](LICENSE).