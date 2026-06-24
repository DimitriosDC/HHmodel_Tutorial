"""
Hodgkin-Huxley model utilities for a browser-based teaching exercise.

Units
-----
Voltage: mV
Time: ms
Conductance density: mS/cm^2
Capacitance density: microF/cm^2
Current density: microA/cm^2

The default parameter set is the classical squid giant axon HH model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np


@dataclass(frozen=True)
class HHParameters:
    """Parameter set for the classical Hodgkin-Huxley model."""

    C_m: float = 1.0          # microF/cm^2
    g_Na: float = 120.0      # mS/cm^2
    g_K: float = 36.0        # mS/cm^2
    g_L: float = 0.3         # mS/cm^2
    E_Na: float = 50.0       # mV
    E_K: float = -77.0       # mV
    E_L: float = -54.387     # mV


def _vtrap(x: np.ndarray | float, y: float) -> np.ndarray | float:
    """
    Numerically stable helper for expressions of the form x / (1 - exp(-x/y)).

    Around x = 0, direct evaluation gives 0/0. The mathematical limit is y.
    """
    x_arr = np.asarray(x, dtype=float)
    out = np.where(np.abs(x_arr / y) < 1e-7, y * (1.0 + x_arr / (2.0 * y)), x_arr / (1.0 - np.exp(-x_arr / y)))
    if np.isscalar(x):
        return float(out)
    return out


def alpha_m(V: np.ndarray | float) -> np.ndarray | float:
    return 0.1 * _vtrap(np.asarray(V) + 40.0, 10.0)


def beta_m(V: np.ndarray | float) -> np.ndarray | float:
    return 4.0 * np.exp(-(np.asarray(V) + 65.0) / 18.0)


def alpha_h(V: np.ndarray | float) -> np.ndarray | float:
    return 0.07 * np.exp(-(np.asarray(V) + 65.0) / 20.0)


def beta_h(V: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-(np.asarray(V) + 35.0) / 10.0))


def alpha_n(V: np.ndarray | float) -> np.ndarray | float:
    return 0.01 * _vtrap(np.asarray(V) + 55.0, 10.0)


def beta_n(V: np.ndarray | float) -> np.ndarray | float:
    return 0.125 * np.exp(-(np.asarray(V) + 65.0) / 80.0)


def steady_state_gates(V: float) -> Tuple[float, float, float]:
    """
    Return the steady-state m, h, n values at voltage V.

    These are used to initialize the model near rest so the trace does not begin
    with artificial gating transients.
    """
    am, bm = alpha_m(V), beta_m(V)
    ah, bh = alpha_h(V), beta_h(V)
    an, bn = alpha_n(V), beta_n(V)
    m0 = am / (am + bm)
    h0 = ah / (ah + bh)
    n0 = an / (an + bn)
    return float(m0), float(h0), float(n0)


def ionic_currents(V: np.ndarray, m: np.ndarray, h: np.ndarray, n: np.ndarray, params: HHParameters = HHParameters()) -> Dict[str, np.ndarray]:
    """
    Compute sodium, potassium, leak, and total outward ionic currents.

    Positive values correspond to outward ionic current in the HH equation:
        C_m dV/dt = I_app - I_Na - I_K - I_L
    """
    I_Na = params.g_Na * (m ** 3) * h * (V - params.E_Na)
    I_K = params.g_K * (n ** 4) * (V - params.E_K)
    I_L = params.g_L * (V - params.E_L)
    return {
        "I_Na": I_Na,
        "I_K": I_K,
        "I_L": I_L,
        "I_ion_total": I_Na + I_K + I_L,
    }


def hh_derivatives(state: np.ndarray, I_app: float, params: HHParameters = HHParameters()) -> np.ndarray:
    """
    Compute dV/dt, dm/dt, dh/dt, dn/dt for one HH state.
    """
    V, m, h, n = state

    I_Na = params.g_Na * (m ** 3) * h * (V - params.E_Na)
    I_K = params.g_K * (n ** 4) * (V - params.E_K)
    I_L = params.g_L * (V - params.E_L)

    dVdt = (I_app - I_Na - I_K - I_L) / params.C_m
    dmdt = alpha_m(V) * (1.0 - m) - beta_m(V) * m
    dhdt = alpha_h(V) * (1.0 - h) - beta_h(V) * h
    dndt = alpha_n(V) * (1.0 - n) - beta_n(V) * n

    return np.array([dVdt, dmdt, dhdt, dndt], dtype=float)


def simulate_hh(
    I_app: float = 10.0,
    t_max: float = 200.0,
    dt: float = 0.025,
    V0: float = -65.0,
    params: HHParameters = HHParameters(),
    method: str = "rk4",
) -> Dict[str, np.ndarray]:
    """
    Simulate the Hodgkin-Huxley model for a constant applied current.

    Parameters
    ----------
    I_app:
        Constant injected current density in microA/cm^2.
    t_max:
        Duration of the simulation in ms.
    dt:
        Numerical integration step in ms.
    V0:
        Initial membrane voltage in mV.
    params:
        HH parameter set.
    method:
        "rk4" for fourth-order Runge-Kutta or "euler" for forward Euler.

    Returns
    -------
    dict containing t, V, m, h, n, and ionic current arrays.
    """
    if dt <= 0:
        raise ValueError("dt must be positive.")
    if t_max <= 0:
        raise ValueError("t_max must be positive.")
    if method not in {"rk4", "euler"}:
        raise ValueError("method must be 'rk4' or 'euler'.")

    n_steps = int(np.round(t_max / dt)) + 1
    t = np.linspace(0.0, dt * (n_steps - 1), n_steps)

    V = np.empty(n_steps, dtype=float)
    m = np.empty(n_steps, dtype=float)
    h = np.empty(n_steps, dtype=float)
    n = np.empty(n_steps, dtype=float)

    V[0] = V0
    m[0], h[0], n[0] = steady_state_gates(V0)
    state = np.array([V[0], m[0], h[0], n[0]], dtype=float)

    for k in range(1, n_steps):
        if method == "euler":
            state = state + dt * hh_derivatives(state, I_app, params)
        else:
            k1 = hh_derivatives(state, I_app, params)
            k2 = hh_derivatives(state + 0.5 * dt * k1, I_app, params)
            k3 = hh_derivatives(state + 0.5 * dt * k2, I_app, params)
            k4 = hh_derivatives(state + dt * k3, I_app, params)
            state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        V[k], m[k], h[k], n[k] = state

    currents = ionic_currents(V, m, h, n, params)

    return {
        "t": t,
        "V": V,
        "m": m,
        "h": h,
        "n": n,
        **currents,
    }


def detect_spikes(
    t: np.ndarray,
    V: np.ndarray,
    threshold: float = 0.0,
    refractory_ms: float = 2.0,
) -> np.ndarray:
    """
    Detect spike times from upward threshold crossings.

    The refractory filter prevents one spike from being counted multiple times.
    """
    crossing_idx = np.where((V[:-1] < threshold) & (V[1:] >= threshold))[0] + 1
    if crossing_idx.size == 0:
        return np.array([], dtype=float)

    spike_times = []
    last_spike = -np.inf
    for idx in crossing_idx:
        if t[idx] - last_spike >= refractory_ms:
            spike_times.append(t[idx])
            last_spike = t[idx]
    return np.array(spike_times, dtype=float)


def firing_rate_hz(
    t: np.ndarray,
    V: np.ndarray,
    threshold: float = 0.0,
    discard_ms: float = 50.0,
    refractory_ms: float = 2.0,
) -> float:
    """
    Compute firing rate in Hz after discarding an initial transient period.
    """
    if t[-1] <= discard_ms:
        raise ValueError("Simulation duration must be longer than discard_ms.")

    spikes = detect_spikes(t, V, threshold=threshold, refractory_ms=refractory_ms)
    spikes = spikes[spikes >= discard_ms]
    duration_s = (t[-1] - discard_ms) / 1000.0
    return float(len(spikes) / duration_s)


def compute_fi_curve(
    currents: Iterable[float],
    t_max: float = 400.0,
    dt: float = 0.025,
    discard_ms: float = 100.0,
    threshold: float = 0.0,
    params: HHParameters = HHParameters(),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate the model across many applied currents and return the F-I curve.
    """
    currents = np.asarray(list(currents), dtype=float)
    rates = np.empty_like(currents)

    for i, I_app in enumerate(currents):
        out = simulate_hh(I_app=I_app, t_max=t_max, dt=dt, params=params)
        rates[i] = firing_rate_hz(out["t"], out["V"], threshold=threshold, discard_ms=discard_ms)

    return currents, rates
