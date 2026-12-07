"""OPES expanded-ensemble bias on the ACT tempering coordinate ΔH₁.

The expansion is over the *strength* γ ∈ [0, 1] of the tempering perturbation:

    H(γ) = H_physical + γ·ΔH₁,   ΔH₁ = H(scaled solute) − H(physical)

so γ=0 is exactly the physical Hamiltonian and γ=1 is exactly the REST2-scaled one
(rest_min). A ladder {γ_k} defines the expanded ensemble; OPES learns the free-energy
offsets ΔF_k on the fly to make every γ_k equally sampled. Because H(γ) is linear in
the perturbation, the bias depends on the configuration only through the single CV
s = ΔH₁ — which is exactly what the tempering CustomCVForce supplies. No approximation: the
endpoints are the exact physical and exact REST2 Hamiltonians, the interpolation is a
genuine (linear) thermodynamic path, and reweighting is exact.

    V(s) = −kT · logΣ_k exp(β ΔF_k − β γ_k s)        (bias added to H_physical)
    f_OPES = −dV/ds = −⟨γ⟩(s) ∈ [−γ_max, 0]          (bounded — a feature vs metad)
    ΔF_k   = −kT (log S_k − log W),  reweighted on the fly with w_t = exp(β V(s_t))

The bias is materialised on the s-grid each `update_stride` (stable log-sum-exp in
double), so propagation stays native between updates. `frame_log_weights()` exposes the
per-frame reweighting weights to the physical ensemble for the alchemical MBAR.

Reference: Invernizzi, Piaggi, Parrinello, *Phys. Rev. X* 10, 041034 (2020).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


class OPESExpandedBias:
    """The OPES expanded-ensemble bias V(s) and its online estimate of the ΔF_k.

    ``fused`` is the object that carries the tempering coordinate in an OpenMM system, in
    this package an ``AlchemEEFep`` or a ``RelativeEEFep``. It has to provide ``s_grid`` (the
    grid the bias table lives on), ``delta_h(context)`` (the current value of s) and
    ``set_bias_table(context, V)``. ``gammas`` sets the ladder explicitly; otherwise it is
    ``n_states`` evenly spaced values up to ``gamma_max``.

    The sampler drives the bias itself: it writes ``grid_V()`` into the context before each
    block of MD and, while the bias is still being learned, calls ``_accumulate(s)`` and
    ``_refresh_dF()`` afterwards. ``run`` is a stand-alone tempering run without the λ walk: it
    takes single MD steps and, after every ``update_stride`` of them, accumulates, refreshes the
    ΔF_k and only then writes the new table, so its first block runs under whatever table the
    context already held.
    """

    def __init__(self, fused=None, temperature=298.15, n_states=16, gamma_max=1.0,
                 update_stride=50, gammas=None):
        self.f = fused
        self.kT = 0.0083144621 * float(temperature)
        self.beta = 1.0 / self.kT
        if gammas is not None:
            self.gammas = np.asarray(gammas, dtype=float)
        else:
            self.gammas = np.linspace(0.0, float(gamma_max), int(n_states))
        nst = len(self.gammas)
        self.dF = np.zeros(nst)                    # ΔF_k (kJ/mol), ΔF_0 ≡ 0
        self.update_stride = int(update_stride)
        self._logW = -np.inf
        self._logS = np.full(nst, -np.inf)
        self._n = 0
        self.s_hist = []        # recorded ΔH₁ samples
        self.logw_hist = []     # instantaneous log weight to physical: β V(s_t)
        self.out_of_grid = 0
        self._last_update_n = -1
        self._last_preupdate_logw = None

    # -- bias law --------------------------------------------------------------
    def V(self, s):
        """OPES expanded bias V(s) (kJ/mol). Accepts scalar or array.

        s is clipped to the grid range: the bias the GPU actually applies rides a
        Continuous1DFunction that holds V *flat* outside [s_min, s_max], whereas the raw
        analytic form diverges as −γ·s. Clipping makes the reweighting weight (op.V(s)) and the
        online estimator consistent with the force on the dynamics for out-of-range frames."""
        s = np.atleast_1d(np.asarray(s, dtype=float))
        grid = getattr(self.f, "s_grid", None)     # only clamp when a materialised grid exists
        if grid is not None:
            s = np.clip(s, grid[0], grid[-1])
        ex = self.beta * (self.dF[None, :] - self.gammas[None, :] * s[:, None])
        V = -self.kT * logsumexp(ex, axis=1)
        return V if V.size > 1 else float(V[0])

    def grid_V(self):
        return np.asarray(self.V(self.f.s_grid), dtype=float)

    def frozen_copy(self, fused=None):
        """Return an independent, immutable-by-convention production bias.

        The returned object contains the learned gamma free energies but none of the
        adaptive history.  Production drivers must refrain from calling ``_accumulate``
        or ``_refresh_dF``; keeping a normal OPES object preserves the exact ``V(s)``
        and grid materialisation used during learning.
        """
        out = OPESExpandedBias(
            self.f if fused is None else fused,
            temperature=self.kT / 0.0083144621,
            gammas=self.gammas.copy(),
            update_stride=self.update_stride,
        )
        out.dF = self.dF.copy()
        return out

    # -- online estimator ------------------------------------------------------
    def _accumulate(self, s):
        bV = self.beta * float(self.V(s))
        grid = getattr(self.f, "s_grid", None)
        if grid is not None and not (grid[0] <= float(s) <= grid[-1]):
            self.out_of_grid += 1
        self._logW = np.logaddexp(self._logW, bV)
        self._logS = np.logaddexp(self._logS, bV - self.beta * self.gammas * s)
        self.s_hist.append(float(s))
        self.logw_hist.append(bV)

    def _refresh_dF(self):
        if np.isneginf(self._logW):
            return
        dF = -self.kT * (self._logS - self._logW)
        self.dF = dF - dF[0]                       # anchor ΔF_0 = 0

    # -- driver ----------------------------------------------------------------
    def run(self, context, nsteps):
        integ = context.getIntegrator()
        for _ in range(nsteps):
            integ.step(1)
            self._n += 1
            if self._n % self.update_stride == 0:
                s = self.f.delta_h(context)
                self._accumulate(s)
                self._last_update_n = self._n
                self._last_preupdate_logw = self.logw_hist[-1]
                self._refresh_dF()
                self.f.set_bias_table(context, self.grid_V())

    def current_log_weight(self, s):
        """Return βV under the bias that generated the current configuration."""
        if self._last_update_n == self._n and self._last_preupdate_logw is not None:
            return float(self._last_preupdate_logw)
        return self.beta * float(self.V(s))

    def reset_history(self):
        """Clear adaptive history without changing the configured gamma ladder."""
        self.dF[:] = 0.0
        self._logW = -np.inf
        self._logS[:] = -np.inf
        self._n = 0
        self.s_hist.clear(); self.logw_hist.clear()
        self.out_of_grid = 0
        self._last_update_n = -1; self._last_preupdate_logw = None

    # -- analysis / reweighting ------------------------------------------------
    def frame_log_weights(self):
        """log weights (to the physical ensemble) of recorded frames, log-normalised."""
        lw = np.asarray(self.logw_hist)
        if lw.size == 0:
            return lw
        return lw - logsumexp(lw)

    def reweight_average(self, observable):
        """⟨observable⟩_physical from the recorded frames (observable: array per frame)."""
        lw = self.frame_log_weights()
        w = np.exp(lw)
        return float(np.sum(w * np.asarray(observable, dtype=float)))

    def state_marginal(self):
        """Mean expanded-ensemble occupancy of each γ_k (flat ⇒ well-converged ladder)."""
        s = np.asarray(self.s_hist)
        if s.size == 0:
            return None
        ex = self.beta * (self.dF[None, :] - self.gammas[None, :] * s[:, None])
        p = np.exp(ex - logsumexp(ex, axis=1, keepdims=True))
        return p.mean(axis=0)

    def effective_sample_size(self):
        """Kish ESS fraction of the reweight to physical (the ACT statistical cost)."""
        lw = self.frame_log_weights()
        if lw.size == 0:
            return float("nan")
        return float(np.exp(2 * logsumexp(lw) - logsumexp(2 * lw)) / lw.size)


def auto_ladder(fused, context, temperature=298.15, gamma_max=1.0, kt_per_rung=2.0,
                n_pilot=9, equil_steps=200, sample_steps=600, sample_stride=10):
    """Size the γ-ladder from a short pilot by thermodynamic integration in γ.

    Setting the bias table of ``fused`` to V(s)=γ·s makes the dynamics sample exactly
    H(γ)=H_phys+γ·ΔH₁, so dF/dγ = ⟨ΔH₁⟩_γ. We scan γ, measure Var(s), and place
    rungs at equal thermodynamic-length spacing. ``kt_per_rung`` is retained as the
    target dimensionless metric distance for API compatibility. Returns (gammas, info).
    The bias table is reset to zero on
    exit; re-equilibrate the context before the production OPES run.
    """
    kT = 0.0083144621 * float(temperature)
    s_grid = fused.s_grid
    gp = np.linspace(0.0, float(gamma_max), int(n_pilot))
    mean_s = np.zeros(int(n_pilot))
    var_s = np.zeros(int(n_pilot))
    integ = context.getIntegrator()
    for i, g in enumerate(gp):
        fused.set_bias_table(context, g * s_grid)          # dynamics at H(γ)
        integ.step(equil_steps)
        acc = []
        for _ in range(max(1, sample_steps // sample_stride)):
            integ.step(sample_stride)
            acc.append(fused.delta_h(context))
        mean_s[i] = float(np.mean(acc))
        var_s[i] = float(np.var(acc, ddof=1)) if len(acc) > 1 else 0.0
    # F(γ) = ∫₀^γ ⟨s⟩ dγ'  (cumulative trapezoid)
    F = np.concatenate([[0.0], np.cumsum(0.5 * (mean_s[1:] + mean_s[:-1]) * np.diff(gp))])
    dF_total = F[-1] - F[0]
    metric = np.sqrt(np.maximum(var_s, 0.0)) / kT
    M = np.concatenate([[0.0], np.cumsum(0.5 * (metric[1:] + metric[:-1]) * np.diff(gp))])
    n_rungs = max(2, min(64, int(np.ceil(M[-1] / max(float(kt_per_rung), 1e-6))) + 1))
    gammas = (np.interp(np.linspace(0.0, M[-1], n_rungs), M, gp)
              if M[-1] > 1e-12 else np.linspace(0.0, gamma_max, n_rungs))
    if np.any(np.diff(gammas) <= 1e-10):
        gammas = np.linspace(0.0, gamma_max, n_rungs)
    gammas[0], gammas[-1] = 0.0, gamma_max
    fused.set_bias_table(context, np.zeros_like(s_grid))    # reset bias
    info = {"gamma_pilot": gp, "mean_s": mean_s, "var_s": var_s,
            "thermodynamic_length": M, "F_gamma": F, "dF_total": dF_total,
            "n_rungs": n_rungs, "kT": kT, "placement": "thermodynamic_length"}
    return gammas, info
