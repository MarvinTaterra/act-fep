"""Sampling diagnostics: statistical inefficiency, subsampling and λ-ladder diffusion."""
from __future__ import annotations

import numpy as np


def statistical_inefficiency(A):
    """g = 1 + 2 Σ_t C(t) (Chodera/pymbar form). Uncorrelated samples are ~g apart; the
    effective sample size is N/g. For an AR(1) series with autocorr φ, g=(1+φ)/(1-φ)."""
    A = np.asarray(A, dtype=float)
    N = A.size
    if N < 3:
        return 1.0
    dA = A - A.mean()
    var = np.dot(dA, dA) / N
    if var == 0:
        return 1.0
    g = 1.0
    for t in range(1, N - 1):
        c = np.dot(dA[:N - t], dA[t:]) / ((N - t) * var)
        if c <= 0:
            break
        g += 2.0 * c * (1.0 - t / N)
    return max(1.0, float(g))


def subsample_indices(A, g=None):
    """Indices of ~uncorrelated samples (spaced by the statistical inefficiency)."""
    g = statistical_inefficiency(A) if g is None else g
    return np.arange(0, len(A), max(1, int(np.ceil(g))), dtype=int)


def discrete_state_diagnostics(traces, n_states):
    """Diagnose actual diffusion through a discrete expanded-ensemble ladder.

    ``traces`` is one state-index sequence per independent walker/replica.  Pooled
    occupancy alone is deliberately insufficient: walkers commonly start at spread
    states, so every state can appear visited without any walker crossing the ladder.
    A passage is a trip from one endpoint to the other; two passages make one round
    trip.  The full traces remain the caller's responsibility to store if desired.
    """
    K = int(n_states)
    if K < 2:
        raise ValueError("n_states must be at least 2")
    rows = []
    pooled = np.zeros(K, dtype=int)
    transitions = np.zeros((K, K), dtype=int)
    for raw in traces:
        trace = np.asarray(raw, dtype=int).reshape(-1)
        if trace.size and (trace.min() < 0 or trace.max() >= K):
            raise ValueError("state trace contains an out-of-range index")
        counts = np.bincount(trace, minlength=K)
        pooled += counts
        if trace.size > 1:
            np.add.at(transitions, (trace[:-1], trace[1:]), 1)
        last_endpoint = None
        passages = 0
        for state in trace:
            endpoint = int(state) if state in (0, K - 1) else None
            if endpoint is None:
                continue
            if last_endpoint is None:
                last_endpoint = endpoint
            elif endpoint != last_endpoint:
                passages += 1
                last_endpoint = endpoint
        rows.append({
            "n_samples": int(trace.size),
            "N_k": counts.tolist(),
            "states_visited": int(np.count_nonzero(counts)),
            "endpoint_passages": int(passages),
            "round_trips": int(passages // 2),
        })
    return {
        "walkers": rows,
        "N_k": pooled.tolist(),
        "states_visited": int(np.count_nonzero(pooled)),
        "endpoint_passages": int(sum(row["endpoint_passages"] for row in rows)),
        "round_trips": int(sum(row["round_trips"] for row in rows)),
        "transition_counts": transitions.tolist(),
    }
