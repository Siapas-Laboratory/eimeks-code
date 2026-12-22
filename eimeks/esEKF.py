from abc import ABC, abstractmethod
import numpy as np
from typing import Union
import pandas as pd
from scipy.optimize import approx_fprime
from flax import struct
import jax.numpy as jnp
from jax import lax, jacfwd, vmap, jit
# from jax_tqdm import scan_tqdm


@struct.dataclass(kw_only=True)
class esEKF(ABC):
    n_states: int                   # Dimension of the error state vector.
    n_obs: int                      # Dimension of the observation vector.
    n_nominal_states: int           # Dimension of the nominal state vector (0 if unused). Defaults to 0.
    causal: bool = False             # If True, performs only forward filtering (no RTS smoothing)
    approx_obs_jac: bool = False    # If True, always uses numerical approximation for the observation Jacobian
    reject_outliers: bool = True    # flag to reject outliers
    max_update_iters: int = 100     # maximum iterations
    iter_tol: float = 1e-6          # threshold on correction magnitude below which no further iterations are performed

    def normalize(self, sv: jnp.ndarray) -> jnp.ndarray:
        """
        Normalize the error state vector.

        This is a no-op in the base class. Subclasses may override this method
        to enforce constraints on the error state (e.g., quaternion normalization).

        Parameters
        ----------
        sv : jnp.ndarray
            [n_states] or [N × n_states] error state(s) to normalize.

        Returns
        -------
        jnp.ndarray
            Normalized error state(s), same shape as input.
        """
        return sv
    
    @abstractmethod
    def predict(
        self, sv:jnp.ndarray, 
        nom:jnp.ndarray, 
        P:jnp.ndarray,     
        w:jnp.ndarray, 
        dt:float, 
        u:jnp.ndarray, 
        wu:jnp.ndarray
    ) -> tuple[jnp.ndarray,jnp.ndarray,jnp.ndarray,jnp.ndarray]:
        """
        Predict the next error and nominal states and propagate the state covariance.

        This method performs the prediction (time update) step of the filter. It
        advances the nominal state, propagates the error-state covariance, and may
        incorporate control inputs or process noise depending on the specific
        subclass implementation.

        Parameters
        ----------
        sv : jnp.ndarray
            Shape (n_states,). Current error state vector.
        nom : jnp.ndarray
            Shape (n_nominal_states,). Current nominal state vector.
        P : jnp.ndarray
            Shape (n_states, n_states). Current error covariance matrix.
        w : jnp.ndarray
            Shape (n_states, n_states). Process noise sample (used by subclass implementation).
        dt : float
            Time step for state propagation.
        u : jnp.ndarray, optional
            Control input vector, if applicable.
        wu : jnp.ndarray, optional
            Control noise input, if applicable.

        Returns
        -------
        sv_pred : jnp.ndarray
            Shape (n_states,). Predicted error state vector.
        nom_pred : jnp.ndarray
            Shape (n_nominal_states,). Predicted nominal state vector.
        P_pred : jnp.ndarray
            Shape (n_states, n_states). Predicted state covariance matrix.
        F : jnp.ndarray
            Shape (n_states, n_states). Process model Jacobian ∂f/∂x evaluated at the current state.
        """
        ...


    @abstractmethod
    def batch_observe(self, sv:jnp.ndarray, nom:jnp.ndarray) -> tuple[jnp.ndarray,jnp.ndarray]:
        """
        Compute predicted observations and their Jacobians for a batch of states.

        This method computes the expected measurement(s) and corresponding
        observation Jacobians for each pair of error and nominal states in the batch.

        Parameters
        ----------
        sv : jnp.ndarray
            Shape (N, n_states). Batch of error state vectors.
        nom : jnp.ndarray
            Shape (N, n_nominal_states). Corresponding nominal state vectors.

        Returns
        -------
        h : jnp.ndarray
            Shape (N, n_obs). Predicted observations.
        Jh : jnp.ndarray or None
            Shape (N, n_obs, n_states). Observation Jacobians with respect to the
            error state. May be None if analytical Jacobians are not available.
        """
        ...

    def _batch_observe_approx_jac(self, sv:jnp.ndarray, nom:jnp.ndarray) -> tuple[jnp.ndarray,jnp.ndarray]:
        """
        do batch_observe and approximate the jacobian with jacfwd
        """
        def do_obs(x,n):
            obs, _ = self.batch_observe(jnp.atleast_2d(x), jnp.atleast_2d(n))
            return obs.squeeze(), obs.squeeze()
        jac, obs = vmap(jacfwd(do_obs, has_aux=True), in_axes=(0,0))(sv, nom)
        return obs, jac

    def observe(
        self, sv:jnp.ndarray, 
        nom:jnp.ndarray = None,  
        approx_jac:bool = False
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """
        Compute predicted observations and Jacobians for one or more (error, nominal) states.

        This method wraps the batch observation functionality to handle single or multiple
        input states. It optionally computes the observation Jacobian numerically if
        requested or if the filter is configured to approximate it. Outputs are squeezed
        to remove singleton batch dimensions when only a single state is provided.

        Parameters
        ----------
        sv : jnp.ndarray
            Shape (n_states,) or (N, n_states). Error state vector(s) for which to compute
            predictions.
        nom : jnp.ndarray, optional
            Shape (n_nominal_states,) or (N, n_nominal_states). Corresponding nominal state
            vector(s). If None, defaults to zeros.
        approx_jac : bool, optional
            If True, forces numerical approximation of the Jacobian even if an analytical
            implementation is available.

        Returns
        -------
        h : jnp.ndarray
            Shape (n_obs,) or (N, n_obs). Predicted observations corresponding to the input
            states.
        Jh : jnp.ndarray
            Shape (n_obs, n_states) or (N, n_obs, n_states). Observation Jacobians with
            respect to the error states, or approximated numerically if requested.
        """

        
        # Ensure shape consistency
        sv = jnp.atleast_2d(sv)
        n_inputs, n_states = sv.shape
        assert n_states == self.n_states, f"expected n_states={self.n_states}, got {n_states}"

        if nom is None:
            nom = jnp.zeros((n_inputs, self.n_nominal_states))
        else:
            nom = jnp.atleast_2d(nom)
            assert nom.shape == (n_inputs, self.n_nominal_states)

        # Branch between exact and approximate Jacobian
        h, Jh = lax.cond(
            self.approx_obs_jac or approx_jac,
            lambda args: self._batch_observe_approx_jac(*args),
            lambda args: self.batch_observe(*args),
            operand=(sv,nom)
        )

        return h.squeeze(), Jh.squeeze()

    
    def reset_errors(self, x:jnp.ndarray, nom:jnp.ndarray, P:jnp.ndarray) -> tuple[jnp.ndarray,jnp.ndarray,jnp.ndarray]:
        """
        Reset the error state, nominal state, and covariance after an update.

        This method provides a hook to modify the error and nominal states and
        covariance after the filter update step. By default, it returns the
        inputs unchanged, but subclasses can override it to implement specific
        error reset strategies (e.g., quaternion normalization or error-state
        reparametrization).

        Parameters
        ----------
        x : jnp.ndarray
            Shape (n_states,). Updated error state vector.
        nom : jnp.ndarray
            Shape (n_nominal_states,). Updated nominal state vector.
        P : jnp.ndarray
            Shape (n_states, n_states). Updated error covariance matrix.

        Returns
        -------
        x_reset : jnp.ndarray
            Shape (n_states,). Reset error state vector.
        nom_reset : jnp.ndarray
            Shape (n_nominal_states,). Reset nominal state vector.
        P_reset : jnp.ndarray
            Shape (n_states, n_states). Reset error covariance matrix.
        """
        return x, nom, P
    

    def validate_observations(self) -> tuple[float,float]:
        """
        Validate the observation model by comparing analytical and numerical Jacobians.

        This method performs a sanity check on the `observe` method by:
        - Generating random error and nominal states (single and batched).
        - Computing predicted observations and analytical Jacobians.
        - Computing numerical Jacobians via `approx_jac=True`.
        - Asserting that the output shapes match expected dimensions.
        - Computing mean squared errors between analytical and numerical Jacobians.

        Returns
        -------
        err1 : float
            Mean squared error between analytical and numerical Jacobians for a
            single input state.
        err2 : float
            Mean squared error between analytical and numerical Jacobians for a
            batch of two input states.

        Raises
        ------
        AssertionError
            If the shapes of the predicted observations or Jacobians do not match
            the expected dimensions.
        """

        y = jnp.array(np.random.randn(self.n_states))
        nom = jnp.array(np.random.randn(self.n_nominal_states))
        h, Jh = self.observe(y, nom)
        _, Jh_approx = self.observe(y, nom, approx_jac=True)
        assert h.shape == (self.n_obs,)
        assert Jh.shape == (self.n_obs, self.n_states)
        err1 = np.mean((Jh - Jh_approx)**2)


        y2 = jnp.array(np.random.randn(2,self.n_states))
        nom2 = jnp.array(np.random.randn(2,self.n_nominal_states))
        h2, Jh2 = self.observe(y2, nom2)
        _, Jh2_approx = self.observe(y2, nom2, approx_jac=True)
        assert h2.shape == (2,self.n_obs)
        assert Jh2.shape == (2,self.n_obs, self.n_states)
        err2 = np.mean((Jh2 - Jh2_approx)**2)
        
        return err1, err2
    
    def compute_innovation(
        self, y:jnp.ndarray, x:jnp.ndarray, nom:jnp.ndarray, 
        P:jnp.ndarray, R:jnp.ndarray, mask:jnp.ndarray
    ) -> tuple[jnp.ndarray,jnp.ndarray,jnp.ndarray]:
        """
        Compute the standard Kalman innovation and its associated covariance.

        This method calculates the innovation (measurement residual), observation
        Jacobian, and innovation covariance for the given error and nominal states.
        It can be overridden in subclasses (e.g., for an InEKF) to implement
        specialized innovation calculations.

        Parameters
        ----------
        y : jnp.ndarray
            Shape (n_obs,). Measurement vector.
        x : jnp.ndarray
            Shape (n_states,). Error state prior.
        nom : jnp.ndarray
            Shape (n_nominal_states,). Nominal state prior.
        P : jnp.ndarray
            Shape (n_states, n_states). Error state prior covariance.
        R : jnp.ndarray
            Shape (n_obs, n_obs). Measurement noise covariance.
        mask : jnp.ndarray
            Shape (n_obs,). Boolean or float mask indicating which measurements
            should be kept (1 = valid, 0 = ignored).

        Returns
        -------
        inov_resid : jnp.ndarray
            Shape (n_obs,). Innovation (residual) vector, with masked elements
            zeroed.
        Jh : jnp.ndarray
            Shape (n_obs, n_states). Observation Jacobian with respect to the
            error state.
        inov_cov : jnp.ndarray
            Shape (n_obs, n_obs). Innovation covariance matrix, incorporating
            measurement noise and masking.
        """
        h, Jh = self.observe(x, nom)
        m = jnp.astype(mask, jnp.float32)
        safe_y = jnp.where(mask, y, h)
        inov_resid = safe_y - h
        Jh = Jh * m[:, None]  # zero masked rows — masked obs contribute nothing to gain
        inov_cov = Jh @ P @ Jh.T + R * jnp.outer(m, m) + jnp.diag(1 - m)
        return inov_resid, Jh, inov_cov
        
        
    def find_outliers(
        self,
        inov_resid: jnp.ndarray,
        inov_cov: jnp.ndarray,
        mask: jnp.ndarray
    ) -> jnp.ndarray:
        """
        Identify outlier measurements based on the innovation and its covariance.

        This base implementation simply returns the input mask unchanged. Subclasses
        should override this method to implement a specific outlier detection strategy,
        e.g., using Mahalanobis distance or other statistical criteria.

        Parameters
        ----------
        inov_resid : jnp.ndarray
            Shape (n_obs,) or (N, n_obs). Innovation (residual) vector(s) from the
            Kalman update.
        inov_cov : jnp.ndarray
            Shape (n_obs, n_obs) or (N, n_obs, n_obs). Innovation covariance matrix
            corresponding to the residual(s).
        mask : jnp.ndarray
            Shape (n_obs,) or (N, n_obs). Boolean or float mask indicating which
            observations are currently considered valid.

        Returns
        -------
        outlier_mask : jnp.ndarray
            Shape (n_obs,) or (N, n_obs). Updated mask indicating valid measurements.
            By default, this is identical to the input mask.
        """
        return mask

    def prior_offset(self, x_iter, nom_iter, x_prior, nom_prior):
        """The prior expressed in the current iterate's error coordinates.
 
        With θ = iterate ⊟ prior and J = d[(iterate ⊞ d) ⊟ prior]/dd at d = 0, the prior
        on the iterate's error δx_j is N(-J^{-1} θ, J^{-1} P_prior J^{-T}).
 
        Returns
        -------
        delta : (n_states,)
            -J^{-1} θ, the prior mean in the iterate's error coordinates.
        Jinv : (n_states, n_states)
            J^{-1}, which moves the prior covariance into those coordinates.
 
        Default: additive error states, so θ = x_iter - x_prior and J = I. Subclasses
        whose errors are absorbed into the nominal must override this.
        """
        return x_prior - x_iter, jnp.eye(self.n_states)
    

    def forward(self, x, nom, P, dt, w, y, R, u, wu, update_mask):
        # === Predict step === 
        x_prior, nom_prior, P_prior, F = self.predict(x, nom, P, w, dt, u=u, wu=wu)
        x_prior = self.normalize(x_prior)
        P_prior = 0.5 * (P_prior + P_prior.T)
 
        obs_mask = ~jnp.isnan(y)
        K_dummy = jnp.zeros((self.n_states, self.n_obs), dtype=x_prior.dtype)
 
        # === One iterated-EKF step from the current iterate ===
        def _update(x_iter, nom_iter, mask):
            # linearize the prior error about the iterate: δx_prior ≈ θ + J δx_j, so the
            # prior on δx_j is N(-J^{-1} θ, J^{-1} P J^{-T})  (θ = 0, J = I on the first pass)
            delta, Jinv = self.prior_offset(x_iter, nom_iter, x_prior, nom_prior)
            P_j = Jinv @ P_prior @ Jinv.T
            P_j = 0.5 * (P_j + P_j.T)
 
            inov_resid, Jh, inov_cov = self.compute_innovation(y, x_iter, nom_iter, P_j, R, mask)
            inov_cov = 0.5 * (inov_cov + inov_cov.T)

            # K = PH^TS^-1 -> S^TK^T = HP^T -> K^T = solve(S^T, HP^T)
            K = jnp.linalg.solve(inov_cov.T + 1e-4 * jnp.eye(self.n_obs), Jh @ P_j.T).T
            K = jnp.where(update_mask[:, None], K, 0.0)
 
            # MAP step for δx_j (Gauss-Newton). Masked rows of Jh are zero, so masked
            # residuals stay zero.
            dx = (delta + K @ (inov_resid - Jh @ delta)).reshape(-1)
 
            x_iter = x_iter + dx    # error entries of x_iter are 0 after reset, so this is nom ⊞ dx;
                                    # non-error entries (p, v, b_a) are updated additively
            x_iter, nom_iter, _ = self.reset_errors(x_iter, nom_iter, P_j)
            return x_iter, nom_iter, dx, K, Jh, P_j
 
        # === Outlier mask from the innovation at the prior, before any update ===
        if self.reject_outliers:
            r0, _, S0 = self.compute_innovation(y, x_prior, nom_prior, P_prior, R, obs_mask)
            mask2 = self.find_outliers(r0, 0.5 * (S0 + S0.T), obs_mask)
        else:
            mask2 = obs_mask
 
        carry0 = _update(x_prior, nom_prior, mask2)

        # === Iterative refinement: stop at convergence or after max_update_iters ===
        def cond_fn(state):
            i, carry = state
            return (i < self.max_update_iters) & (jnp.linalg.norm(carry[2]) >= self.iter_tol)

        def body_fn(state):
            i, carry = state
            x_iter, nom_iter = carry[:2]
            return i + 1, _update(x_iter, nom_iter, mask2)

        _, (x_iter, nom_iter, _, K, Jh, P_j) = lax.while_loop(cond_fn, body_fn, (0, carry0))
 
        # === Posterior covariance and state ===
        P_post = (jnp.eye(self.n_states) - K @ Jh) @ P_j
        P_post = 0.5 * (P_post + P_post.T)
        x_post, nom_post, P_post = self.reset_errors(x_iter, nom_iter, P_post)
        x_post = self.normalize(x_post)
 
        any_valid = jnp.any(obs_mask)
        x_post = jnp.where(any_valid, x_post, x_prior)
        nom_post = jnp.where(any_valid, nom_post, nom_prior)
        P_post = jnp.where(any_valid, P_post, P_prior)
        K = jnp.where(any_valid, K, K_dummy)
        mask2 = jnp.where(any_valid, mask2, obs_mask)
 
        return x_prior, nom_prior, P_prior, F, K, x_post, nom_post, P_post, mask2


    @abstractmethod
    def initialize(self, y:np.ndarray, u:np.ndarray)->tuple[np.ndarray,np.ndarray,np.ndarray]:
        """
        Initialize the filter state from a sequence of observations and control inputs.

        This abstract method should be implemented by subclasses to provide an initial
        estimate of the error state, nominal state, and covariance matrix given one or
        more initial observations and corresponding control inputs.

        Parameters
        ----------
        y : np.ndarray
            Shape (N × n_obs) or (n_obs,). Initial observation(s).
        u : np.ndarray
            Shape (N × n_controls) or (n_controls,). Corresponding control input(s).

        Returns
        -------
        x_init : np.ndarray
            Shape (n_states,). Initial error state vector.
        nom_init : np.ndarray
            Shape (n_nominal_states,). Initial nominal state vector.
        P_init : np.ndarray
            Shape (n_states, n_states). Initial error covariance matrix.
        """
        ...

    def run(
        self,
        y: np.ndarray,
        t: np.ndarray,
        w: np.ndarray,
        R: np.ndarray,
        x_init: np.ndarray|None = None,
        P_init: np.ndarray|None = None,
        nom_init: np.ndarray|None = None,
        u: np.ndarray|None = None,
        wu: np.ndarray|None = None,
        get_intermediates: bool = False,
        update_masks: np.ndarray|None = None,
    ) -> Union[
        # No intermediates
        tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
        # With intermediates
        tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray,
            jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray,
            jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
        """
        Run the EKF (and optionally RTS smoother) over a full sequence of observations.

        This method executes a full forward pass through the filter, optionally
        performing a Rauch-Tung-Striebel (RTS) smoothing pass for non-causal state
        estimation. The initial state can be provided or inferred via the `initialize` 
        method.

        Parameters
        ----------
        y : np.ndarray
            Shape (T × n_obs) or (n_obs,). Sequence of observations.
        t : np.ndarray
            Shape (T,). Observation timestamps.
        w : np.ndarray
            Shape (n_states × n_states) or (T × n_states × n_states). Process noise sample(s).
        R : np.ndarray
            Shape (T × n_obs × n_obs) or (n_obs × n_obs). Observation noise covariance(s).
        x_init : np.ndarray, optional
            Shape (n_states,). Initial error state vector. If None, initialized via `initialize`.
        P_init : np.ndarray, optional
            Shape (n_states × n_states). Initial error covariance. If None, initialized via `initialize`.
        nom_init : np.ndarray, optional
            Shape (n_nominal_states,). Initial nominal state. If None, initialized via `initialize`.
        u : np.ndarray or list of np.ndarray, optional
            Control inputs per timestep. Shape (T × n_controls) or (n_controls,) for single-step.
        wu : np.ndarray or list of np.ndarray, optional
            Control noise per timestep. Shape (T × n_controls × n_controls) or (n_controls × n_controls).
        get_intermediates : bool, default False
            If True, return additional intermediate variables such as priors, gains, and smoother gains.
        update_masks : np.ndarray, optional
            Shape (T × n_states). Boolean masks specifying per-step state dimensions to update.
        show_progress : bool, default True
            If True, optionally show progress bars (currently commented out).

        Returns
        -------
        If `self.causal` is True:
            - x_post : jnp.ndarray, shape (T × n_states)
                Filtered error state sequence.
            - nom_post : jnp.ndarray, shape (T × n_nominal_states)
                Nominal state sequence.
            - P_post : jnp.ndarray, shape (T × n_states × n_states)
                Filtered covariance sequence.
            - Optional intermediates if `get_intermediates` is True:
                F : jnp.ndarray, shape (T × n_states × n_states)
                    Process model Jacobians.
                x_prior : jnp.ndarray, shape (T × n_states)
                    Predicted (prior) error states.
                nom_prior : jnp.ndarray, shape (T × n_nominal_states)
                    Predicted nominal states.
                P_prior : jnp.ndarray, shape (T × n_states × n_states)
                    Predicted (prior) covariances.
                Ks : list of jnp.ndarray
                    Kalman gains per timestep.
                masks : jnp.ndarray, shape (T × n_obs)
                    Observation masks used at each step.

        If `self.causal` is False:
            - x_hat : jnp.ndarray, shape (T × n_states)
                Smoothed error state sequence.
            - nom_post : jnp.ndarray, shape (T × n_nominal_states)
                Nominal state sequence.
            - P_hat : jnp.ndarray, shape (T × n_states × n_states)
                Smoothed covariance sequence.
            - Optional intermediates if `get_intermediates` is True:
                F : jnp.ndarray, shape (T × n_states × n_states)
                    Process Jacobians.
                x_prior : jnp.ndarray, shape (T × n_states)
                    Prior predicted states.
                nom_prior : jnp.ndarray, shape (T × n_nominal_states)
                    Prior nominal states.
                P_prior : jnp.ndarray, shape (T × n_states × n_states)
                    Prior predicted covariances.
                x_post : jnp.ndarray, shape (T × n_states)
                    Posterior states from the forward pass.
                P_post : jnp.ndarray, shape (T × n_states × n_states)
                    Posterior covariances from the forward pass.
                Ks : list of jnp.ndarray
                    Kalman gains per timestep.
                Cks : list of Optional[jnp.ndarray]
                    RTS smoother gains per timestep (last element may be None).
                masks : jnp.ndarray, shape (T × n_obs)
                    Observation masks used at each step.

        Notes
        -----
        - Handles time-varying process and observation noise.
        - Automatically initializes state if `x_init`, `nom_init`, or `P_init` are not provided.
        - Supports per-step control inputs and update masks.
        - Applies error-state normalization after prediction and smoothing steps.
        """

        n = int(y.shape[0])
        assert t.size == n, f"incompatible data and timestamps lengths ({n} and {t.size} respectively)"

        # Ensure control inputs and update masks
        if u is None:
            u = np.full(n, np.nan)
            wu = np.full(n, np.nan)
        if update_masks is None:
            update_masks = np.ones((n, self.n_states), dtype=bool)

        # Initialize states
        if (x_init is None) or (nom_init is None) or (P_init is None):
            _x, _nom, _P = self.initialize(y, u)
            x0 = x_init if x_init is not None else _x
            nom0 = nom_init if nom_init is not None else _nom
            P0 = P_init if P_init is not None else _P
        else:
            x0, nom0, P0 = x_init, nom_init, P_init
        if w.ndim==2:
            w = np.tile(w,(n,1,1))

        # Prepare dt array
        dt_array = jnp.concatenate([jnp.array([0.0]), t[1:] - t[:-1]])
        
        (x_hat, nom_post, P_hat, F, x_prior, 
         nom_prior, P_prior, x_post, P_post,
         Ks, Cks, masks) = self.do_run(jnp.array(y), jnp.array(R), jnp.array(u), 
                                    jnp.array(wu), jnp.array(w), jnp.array(update_masks), 
                                    dt_array, jnp.array(x0), jnp.array(nom0), jnp.array(P0))
        
        if get_intermediates:
            return x_hat, nom_post, P_hat, F, x_prior, nom_prior, P_prior, x_post, P_post, Ks, Cks, masks
        else:
            return x_hat, nom_post, P_hat, masks


    def do_run(
        self,y:jnp.ndarray,R:jnp.ndarray,u:jnp.ndarray,wu:jnp.ndarray,
        w:jnp.ndarray,update_masks:jnp.ndarray, dt:jnp.ndarray,
        x0:jnp.ndarray, nom0:jnp.ndarray, P0:jnp.ndarray
    )->tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray,
        jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray,
        jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:

        @jit
        def run_forward(y, R, u, wu, w, update_masks, dt, x0, nom0, P0):
            def forward_step(carry, args):
                x, nom, P = carry
                y_i, R_i, u_i, wu_i, w_i, update_mask_i, dt_i = args
                out = self.forward(x, nom, P, dt_i, w_i, y_i, R_i, u_i, wu_i, update_mask_i)
                x_prior, nom_prior, P_prior, F, K, x_post, nom_post, P_post, mask = out
                carry = (x_post, nom_post, P_post)
                outputs = (x_prior, nom_prior, P_prior, F, K, x_post, nom_post, P_post, mask)
                return carry, outputs
            _, outputs = lax.scan(forward_step, (x0, nom0, P0), (y, R, u, wu, w, update_masks, dt))
            return outputs

        @jit
        def run_backward(x_hat_last, nom_hat_last, P_hat_last,
                         x_post, nom_post, P_post, F, x_prior, nom_prior, P_prior):
            # all sequences are time-reversed: element k pairs frame i (posterior) with frame i+1 (prior, F)
            def rts_step(carry, args):
                x_post_i, nom_post_i, P_post_i, F_i_plus1, x_prior_i_plus1, nom_prior_i_plus1, P_prior_i_plus1 = args
                x_hat_next, nom_hat_next, P_hat_next = carry
                valid = jnp.isfinite(x_post_i).all()
                safe_x_post_i = jnp.where(valid, x_post_i, x_hat_next)
                safe_nom_post_i = jnp.where(valid, nom_post_i, nom_hat_next)
                safe_P_post_i = jnp.where(valid, P_post_i, P_hat_next)
                Ck = jnp.linalg.solve(P_prior_i_plus1.T, (safe_P_post_i @ F_i_plus1.T).T).T
                # smoothed minus predicted at i+1, in the predicted state's error coordinates
                # (attitude: log(q_prior^-1 ∘ q_smoothed)); both states are reset
                diff, _ = self.prior_offset(x_prior_i_plus1, nom_prior_i_plus1, x_hat_next, nom_hat_next)
                # apply the correction to the filtered state, absorbing attitude/angular-velocity
                # corrections into the nominal states (covariance transport neglected, as is standard)
                x_hat_i, nom_hat_i, _ = self.reset_errors(safe_x_post_i + Ck @ diff, safe_nom_post_i, safe_P_post_i)
                x_hat_i = self.normalize(x_hat_i)
                P_hat_i = safe_P_post_i + Ck @ (P_hat_next - P_prior_i_plus1) @ Ck.T
                P_hat_i = 0.5 * (P_hat_i + P_hat_i.T)
                return (x_hat_i, nom_hat_i, P_hat_i), (x_hat_i, nom_hat_i, P_hat_i, Ck)

            _, rts_outputs = lax.scan(
                rts_step, (x_hat_last, nom_hat_last, P_hat_last),
                (x_post, nom_post, P_post, F, x_prior, nom_prior, P_prior)
            )
            return rts_outputs

        forward_outputs = run_forward(y, R, u, wu, w, update_masks, dt, x0, nom0, P0)
        x_prior, nom_prior, P_prior, F, Ks, x_post, nom_post, P_post, masks = forward_outputs
        no_Cks = jnp.full((y.shape[0]-1, self.n_states, self.n_states), jnp.nan)

        if self.causal:
            return x_post, nom_post, P_post, F, x_prior, nom_prior, P_prior, x_post, P_post, Ks, no_Cks, masks

        valid = jnp.isfinite(x_post).all(axis=1) & jnp.isfinite(P_post).all(axis=(1,2))
        last = int(jnp.where(valid, jnp.arange(valid.size), -1).max())  # concrete Python int

        if last <= 0:
            print('Failed backward pass. No finite measurements on forward pass!')
            return x_post, nom_post, P_post, F, x_prior, nom_prior, P_prior, x_post, P_post, Ks, no_Cks, masks

        # posteriors of frames 0..last-1 pair with priors/F of frames 1..last; run in reverse time
        x_hat_rev, nom_hat_rev, P_hat_rev, Cks_rev = run_backward(
            x_post[last], nom_post[last], P_post[last],
            x_post[:last][::-1], nom_post[:last][::-1], P_post[:last][::-1],
            F[1:last+1][::-1], x_prior[1:last+1][::-1], nom_prior[1:last+1][::-1], P_prior[1:last+1][::-1],
        )
        x_hat = jnp.vstack([x_hat_rev[::-1], x_post[last:]])
        nom_hat = jnp.vstack([nom_hat_rev[::-1], nom_post[last:]])
        P_hat = jnp.vstack([P_hat_rev[::-1], P_post[last:]])
        return x_hat, nom_hat, P_hat, F, x_prior, nom_prior, P_prior, x_post, P_post, Ks, Cks_rev[::-1], masks