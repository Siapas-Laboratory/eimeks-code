import numpy as np
import pandas as pd
from jax.scipy import linalg as jla
from jax import numpy as jnp

def get_bounds(arr: np.ndarray)->tuple[np.ndarray, np.ndarray]:
    """
    Find start and end indices of contiguous True regions in a boolean array.

    This function detects contiguous segments where `arr` is `True` by identifying 
    risinl        Array of indices where `arr` transitions from `True` → `False`.

    Examples
    --------
    >>> arr = np.array([False, True, True, False, True, False])
    >>> starts, ends = get_bounds(arr)
    >>> starts
    array([1, 4])
    >>> ends
    array([3, 5])
    >>> [arr[s:e] for s, e in zip(starts, ends)]
    [array([ True,  True]), array([ True])]
    """

    assert arr.dtype == bool
    # Convert to int and find changes
    d = np.diff(arr.astype(int), prepend=0,append=0)
    # Starts: where it goes from 0 → 1
    starts = np.flatnonzero(d == 1)
    # Ends: where it goes from 1 → 0
    ends = np.flatnonzero(d == -1)
    return starts, ends


def fuzzy_concat(dfs: dict[str, pd.DataFrame], tolerance: float = None)->pd.DataFrame:
    """
    Concatenate multiple pandas DataFrames with floating-point indices that may
    not perfectly align, matching rows across DataFrames within a given tolerance.

    This function aligns all DataFrames to the index of the first DataFrame in
    the input dictionary by snapping each subsequent DataFrame's index to the
    nearest value in the reference index (using `align_nearest`). Rows whose
    indices differ by more than `tolerance` are left unmatched.

    Parameters
    ----------
    dfs : dict of {str: pandas.DataFrame}
        Dictionary mapping names (e.g., camera IDs) to DataFrames. Each DataFrame
        must have a numeric index.
    tolerance : float, optional
        Maximum allowable difference between indices for alignment. If `None`,
        each DataFrame’s alignment tolerance is inferred automatically using
        as half the minimum index period accross all dataframes. When determining
        the tolerance the indices of all dataframes are validated to ensure there
        are no abnormally short gaps index periods.

    Returns
    -------
    concatenated : pandas.DataFrame
        Single DataFrame containing all input DataFrames concatenated column-wise.
        The index corresponds to the reference DataFrame’s index.

    Notes
    -----
    - The first DataFrame in the dictionary determines the reference index.

    Examples
    --------
    >>> dfs = {
    ...     "cam1": pd.DataFrame({"x": [1, 2, 3]}, index=[0.00, 0.10, 0.20]),
    ...     "cam2": pd.DataFrame({"y": [10, 20, 30]}, index=[0.02, 0.11, 0.19]),
    ... }
    >>> fuzzy_concat(dfs, tolerance=0.02)
          cam1          cam2
             x             y
    0.00   1.0           NaN
    0.02   NaN          10.0
    0.10   2.0          20.0
    0.20   3.0          30.0

    """
    iter_items = iter(dfs.items())
    # use the first dataframe's index as the reference
    k,ref = next(iter_items)
    ref_index = ref.index.to_numpy()
    dfs2 = {k:ref}

    if tolerance is None:
        # get putative tolerances for all dataframe indices
        tols = []
        for df in dfs.values():
            di = df.index.sort_values().diff()
            fp = np.nanmedian(di.values)
            assert di.min()>(fp/2), f'irregular periods found. min period is {di.min():.3f} while median period is {fp:.3f}'
            tols.append(fp/2)
        # use the minimum putative tolerance
        tolerance = min(tols)

    # align indices of all dataframes to the reference
    for k,v in iter_items:
        df_copy = v.copy()
        df_copy.index = align_nearest(ref_index, v.index.to_numpy(), 
                                     tolerance = tolerance)
        dfs2[k] = df_copy
    return pd.concat(dfs2, axis=1)


def align_nearest(ref:np.ndarray, b:np.ndarray, tolerance:float = None, return_mask:bool = False)->np.ndarray:
    """
    Align elements of an array to their nearest neighbors in a reference array,
    within an optional distance tolerance. Matching is performed using a 
    `scipy.spatial.cKDTree`

    This function finds, for each element in `b`, the closest value in `ref`
    (based on Euclidean distance). If a `tolerance` is provided, matches farther
    than this threshold are ignored. Unmatched elements retain their original value.

    Parameters
    ----------
    ref : array_like
        Reference array of values to align to.
    b : array_like
        Input array whose elements will be aligned to the nearest values in `ref`.
    tolerance : float, optional
        Maximum allowed distance between a value in `b` and its nearest neighbor
        in `ref` for alignment to occur. If `None`, a default tolerance is estimated
        as half the median spacing between consecutive elements in `ref`.

    Returns
    -------
    new_index : np.ndarray
        Array of same shape as `b`. Each element in `b` is replaced by its nearest
        match in `ref` if within the `tolerance`, otherwise left unchanged.

    Examples
    --------
    >>> ref = [0.0, 0.1, 0.2, 0.3]
    >>> b = [0.05, 0.11, 0.27, 0.5]
    >>> align_nearest(ref, b, tolerance=0.03)
    array([0.05, 0.1 , 0.3 , 0.5 ])  # only values within 0.03 of a ref point snap
    """

    from scipy.spatial import cKDTree
    assert np.all(np.isfinite(ref))
    assert np.all(np.isfinite(b))
    ref = np.asarray(ref).reshape(-1, 1)
    b = np.asarray(b).reshape(-1, 1)
    
    if tolerance is None:
        # Estimate threshold from median spacing of a
        da = np.median(np.diff(np.sort(ref[:, 0])))
        tolerance = da / 2
    tree = cKDTree(ref)
    distances, indices = tree.query(b, distance_upper_bound=tolerance)
    matched = np.isfinite(distances)
    new_index = b.copy()
    new_index[matched] = ref[indices[matched]] 
    if return_mask:
        return new_index.squeeze(), matched.squeeze()
    return new_index.squeeze()

def mahalanobis(r, sigma, eps=1e-6):
    """
    convenience function for computing the mahalonobis distance
    of a vector `r` w.r.t to a zero mean gaussian with covariance `sigma`

    Parameters
    ----------
    r: np.ndarray 
        Test vector. Shape (n,)
    sigma: np.ndarray
        Covariance matrix. Shape (n,n)

    Returns
    -------
    d: float
        mahalanobis distance

    """
    sigma_reg = sigma + eps * jnp.eye(sigma.shape[-1])
    sol = jla.solve(sigma_reg, r, assume_a='pos')
    d = r @ sol
    return d

def concat_params(cam_params:list[dict[str,np.ndarray]])->tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    """
    Concatenate per-camera calibration parameters into stacked arrays.

    This utility takes a list of camera parameter dictionaries (one per camera)
    and stacks their intrinsic matrices, rotation matrices, translation vectors,
    and distortion coefficients into fixed-shape NumPy arrays indexed by camera.

    Each element of `cam_params` is expected to contain:
        - 'K'   : (3, 3) camera intrinsic matrix
        - 'R'   : (3, 3) rotation matrix (world → camera)
        - 't'   : (3, 1) translation vector (world → camera)
        - 'dist': (4,) or (5,) distortion coefficients

    If the distortion vector has length 4, it is assumed to be missing the
    final coefficient and is zero-padded to length 5.

    Parameters
    ----------
    cam_params : list of dict[str, np.ndarray]
        List of camera parameter dictionaries, one per camera.

    Returns
    -------
    Ks : np.ndarray, shape (N, 3, 3)
        Stacked camera intrinsic matrices, where N is the number of cameras.

    Rs : np.ndarray, shape (N, 3, 3)
        Stacked camera rotation matrices.

    ts : np.ndarray, shape (N, 3, 1)
        Stacked camera translation vectors.

    dists : np.ndarray, shape (N, 5)
        Stacked distortion coefficient vectors. All rows have length 5;
        shorter vectors are zero-padded.
    """
    ncams = len(cam_params)
    Ks = np.zeros((ncams,3,3))
    Rs = np.zeros((ncams,3,3))
    ts = np.zeros((ncams,3,1))
    dists = np.zeros((ncams,5))
    for i,v in enumerate(cam_params):
        Rs[i] = v['R'].copy()
        ts[i] = v['t'].copy()
        Ks[i] = v['K'].copy()
        if v['dist'].size == 4:
            dists[i] = np.append(v['dist'], 0)
        else:
            dists[i] = v['dist'].copy()
    return Ks, Rs, ts, dists

# Source - https://stackoverflow.com/a/295466
# Posted by S.Lott, modified by community. See post 'Timeline' for change history
# Retrieved 2026-03-23, License - CC BY-SA 4.0

import unicodedata
import re

def slugify(value, allow_unicode=False):
    """
    Taken from https://github.com/django/django/blob/master/django/utils/text.py
    Convert to ASCII if 'allow_unicode' is False. Convert spaces or repeated
    dashes to single dashes. Remove characters that aren't alphanumerics,
    underscores, or hyphens. Convert to lowercase. Also strip leading and
    trailing whitespace, dashes, and underscores.
    """
    value = str(value)
    if allow_unicode:
        value = unicodedata.normalize('NFKC', value)
    else:
        value = unicodedata.normalize('NFKD', value).encode('ascii', 'ignore').decode('ascii')
    value = re.sub(r'[^\w\s-]', '', value.lower())
    return re.sub(r'[-\s]+', '-', value).strip('-_')