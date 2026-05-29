"""
TSRKC2 / TSRK2: adaptive two-step second-order Runge--Kutta--Chebyshev solver.

Based on:
A. Moisa, "A family of two-step second order Runge--Kutta--Chebyshev methods",
Journal of Computational and Applied Mathematics 446 (2024) 115868.

The method is intended for mildly stiff systems whose Jacobian spectrum is close to
negative real axis, e.g. parabolic PDEs after spatial discretization.

Usage:
    rhs = MyRHS()
    sol = solve_tsrkc2(rhs, t0, y0, tf, h0=..., spectral_radius=...)
    t = sol.t
    y = sol.y

Right-hand side object must have method:
    rhs.compute(y, t) -> array with the same shape as y
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Union, Dict, Any, Protocol
import math
import numpy as np

Array = np.ndarray

class RHSProtocol(Protocol):
    def compute(self, y: Array, t: float) -> Array:
        ...

RHSLike = RHSProtocol
Sigma = Union[float, Callable[[Array, float], float], None]


@dataclass
class TSRKC2Coefficients:
    s: int
    q: float
    eps: float
    omega: float
    beta: float
    alpha: float
    gamma: float
    gamma_emb: float
    l_stab: float
    T: Array
    m: Array
    mt: Array
    c: Array


@dataclass
class TSRKC2StepResult:
    y_new: Array
    y_emb: Array
    err: float
    s: int
    h: float
    q: float
    sigma: float
    nfev: int
    coeffs: TSRKC2Coefficients


@dataclass
class TSRKC2Solution:
    t: Array
    y: Array
    stats: Dict[str, Any]


def _asarray_y(y: Array) -> Array:
    arr = np.asarray(y, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    return arr.copy()


def chebyshev_T_sequence(n: int, x: float) -> Array:
    """Return [T_0(x), ..., T_n(x)] by recurrence."""
    if n < 0:
        raise ValueError("n must be non-negative")
    T = np.empty(n + 1, dtype=float)
    T[0] = 1.0
    if n >= 1:
        T[1] = x
        for j in range(2, n + 1):
            T[j] = 2.0 * x * T[j - 1] - T[j - 2]
    return T


def chebyshev_T_d1_d2(n: int, x: float) -> tuple[float, float, float]:
    """Return T_n(x), T'_n(x), T''_n(x) using differentiated recurrence."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return 1.0, 0.0, 0.0
    T0, d0, dd0 = 1.0, 0.0, 0.0
    T1, d1, dd1 = x, 1.0, 0.0
    if n == 1:
        return T1, d1, dd1
    for _ in range(2, n + 1):
        T2 = 2.0 * x * T1 - T0
        d2 = 2.0 * T1 + 2.0 * x * d1 - d0
        dd2 = 4.0 * d1 + 2.0 * x * dd1 - dd0
        T0, d0, dd0 = T1, d1, dd1
        T1, d1, dd1 = T2, d2, dd2
    return T1, d1, dd1


def tsrkc2_coefficients(s: int, q: float, eps: float = 0.1) -> TSRKC2Coefficients:
    """
    Compute TSRKC2 coefficients for stage number s and step ratio q=h_prev/h.

    Formulas correspond to Eqs. (9), (16), (18), (22), (23), (34)
    in Moisa (2024). Here l_stab = 2*omega*s**2/beta.
    """
    if s < 2:
        raise ValueError("TSRKC2 requires s >= 2")
    if q < 0.0:
        raise ValueError("q must be non-negative")
    if eps <= 0.0:
        raise ValueError("eps must be positive")

    omega = math.cosh(math.acosh(1.0 + eps) / s)

    T_s, dT_s, ddT_s = chebyshev_T_d1_d2(s, omega)
    disc = ((1.0 - q) * dT_s) ** 2 + 4.0 * q * T_s * ddT_s
    disc = max(disc, 0.0)
    beta = (((1.0 - q) * dT_s + math.sqrt(disc)) / (2.0 * ddT_s)) * (s * s)

    alpha = ((1.0 + q) * s * s) / (q * s * s * T_s + beta * dT_s)
    gamma = 1.0 - alpha * T_s
    l_stab = 2.0 * omega * s * s / beta

    T = chebyshev_T_sequence(s, omega)

    mt = np.zeros(s + 1, dtype=float)  # \tilde m_j, indices 1..s
    m = np.zeros(s + 1, dtype=float)   # m_j, indices 2..s
    c = np.zeros(s + 1, dtype=float)   # c_j, indices 0..s-1 really used

    mt[1] = beta / (omega * s * s)
    c[0] = 0.0
    c[1] = mt[1]
    for j in range(2, s + 1):
        ratio = T[j - 1] / T[j]
        mt[j] = 2.0 * beta * ratio / (s * s)
        m[j] = 2.0 * omega * ratio
        c[j] = m[j] * c[j - 1] + (1.0 - m[j]) * c[j - 2] + mt[j]

    # Embedded formula based on v_{s-1}: Eq. (34)
    T_sm1, dT_sm1, _ = chebyshev_T_d1_d2(s - 1, omega)
    alpha_emb = ((1.0 + q) * s * s) / (q * s * s * T_sm1 + beta * dT_sm1)
    gamma_emb = 1.0 - alpha_emb * T_sm1

    return TSRKC2Coefficients(
        s=s,
        q=q,
        eps=eps,
        omega=omega,
        beta=beta,
        alpha=alpha,
        gamma=gamma,
        gamma_emb=gamma_emb,
        l_stab=l_stab,
        T=T,
        m=m,
        mt=mt,
        c=c,
    )


def choose_stage_count(
    h: float,
    sigma: float,
    q: float,
    eps: float = 0.1,
    max_stages: int = 100000,
) -> int:
    """
    Choose the minimal stage count s from asymptotic formula (33),
    then verify the exact interval l_s and increase s if needed.
    """
    if h <= 0.0:
        raise ValueError("h must be positive")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative")
    if sigma == 0.0:
        return 2

    A = 0.759782816506459
    B = 0.598626091572911
    q = max(float(q), 0.0)
    asym = A * (1.0 - q + math.sqrt(max(0.0, 1.0 - B * q + q * q)))
    s = max(2, int(math.ceil(math.sqrt(max(0.0, h * sigma * asym)))))

    while True:
        if s > max_stages:
            raise RuntimeError(
                f"required number of stages exceeds max_stages={max_stages}; "
                "reduce h or provide a smaller spectral radius estimate"
            )
        coeffs = tsrkc2_coefficients(s, q, eps)
        if h * sigma <= coeffs.l_stab:
            return s
        s += 1


def weighted_rms_error(y: Array, y_ref: Array, atol: Union[float, Array], rtol: Union[float, Array]) -> float:
    """Classical RMS weighted error norm."""
    y = np.asarray(y, dtype=float)
    y_ref = np.asarray(y_ref, dtype=float)
    scale = np.asarray(atol, dtype=float) + np.maximum(np.abs(y), np.abs(y_ref)) * np.asarray(rtol, dtype=float)
    return float(np.sqrt(np.mean(((y - y_ref) / scale) ** 2)))


def _compute_rhs(rhs: RHSLike, y: Array, t: float) -> Array:
    """Evaluate RHS object as rhs.compute(y, t)."""
    if not hasattr(rhs, "compute"):
        raise TypeError("rhs must be an object with method compute(y, t)")
    return np.asarray(rhs.compute(y, t), dtype=float)


def estimate_spectral_radius_fd(
    rhs: RHSLike,
    t: float,
    y: Array,
    n_iter: int = 12,
    seed: int = 12345,
) -> float:
    """
    Rough finite-difference power iteration for |lambda_max(J)|.

    This is a fallback. For large FEM/FD systems it is much better to provide
    spectral_radius yourself, e.g. known estimate of the diffusion operator.
    """
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    v = rng.normal(size=y.shape)
    nv = np.linalg.norm(v.ravel())
    if nv == 0.0:
        return 0.0
    v = v / nv
    f0 = _compute_rhs(rhs, y, t)
    lam = 0.0
    eps_base = math.sqrt(np.finfo(float).eps) * (1.0 + np.linalg.norm(y.ravel()))
    for _ in range(n_iter):
        dv = eps_base * v
        Jv = (_compute_rhs(rhs, y + dv, t) - f0) / eps_base
        nJv = np.linalg.norm(Jv.ravel())
        if nJv == 0.0 or not np.isfinite(nJv):
            return 0.0
        lam = nJv
        v = Jv / nJv
    return float(abs(lam))


def _get_sigma(spectral_radius: Sigma, rhs: RHSLike, t: float, y: Array) -> float:
    if spectral_radius is None:
        return estimate_spectral_radius_fd(rhs, t, y)
    if callable(spectral_radius):
        return float(abs(spectral_radius(y, t)))
    return float(abs(spectral_radius))


def tsrkc2_step(
    rhs: RHSLike,
    t: float,
    y: Array,
    y_prev: Optional[Array],
    h: float,
    h_prev: Optional[float],
    spectral_radius: Sigma = None,
    atol: Union[float, Array] = 1e-6,
    rtol: Union[float, Array] = 1e-3,
    eps: float = 0.1,
    rho_error: float = 1.0 / 6.0,
    max_stages: int = 100000,
) -> TSRKC2StepResult:
    """
    One adaptive TSRKC2 trial step.

    If y_prev/h_prev are absent, the startup mode q=0 is used and y_prev=y.
    """
    y = _asarray_y(y)
    if h <= 0.0:
        raise ValueError("h must be positive")

    startup = y_prev is None or h_prev is None or h_prev <= 0.0
    if startup:
        q = 0.0
        y_old = y.copy()  # x_{n-1}=x_n in the q=0 startup interpretation
    else:
        q = float(h_prev / h)
        y_old = _asarray_y(y_prev)

    sigma = _get_sigma(spectral_radius, rhs, t, y)
    s = choose_stage_count(h, sigma, q, eps=eps, max_stages=max_stages)
    coeffs = tsrkc2_coefficients(s, q, eps=eps)

    nfev = 0
    v0 = y.copy()
    f0 = _compute_rhs(rhs, v0, t)
    nfev += 1
    v1 = v0 + h * coeffs.mt[1] * f0

    v_jm2 = v0
    v_jm1 = v1
    v_s_minus_1 = v1.copy()  # valid when s=2

    for j in range(2, s + 1):
        stage_rhs = _compute_rhs(rhs, v_jm1, t + coeffs.c[j - 1] * h)
        nfev += 1
        v_j = coeffs.m[j] * v_jm1 + (1.0 - coeffs.m[j]) * v_jm2 + h * coeffs.mt[j] * stage_rhs
        if j == s - 1:
            v_s_minus_1 = v_j.copy()
        v_jm2, v_jm1 = v_jm1, v_j

    v_s = v_jm1
    y_new = coeffs.gamma * y_old + (1.0 - coeffs.gamma) * v_s
    y_emb = coeffs.gamma_emb * y_old + (1.0 - coeffs.gamma_emb) * v_s_minus_1

    norm = weighted_rms_error(y_new, y_emb, atol=atol, rtol=rtol)
    err = rho_error * (0.14383409683546367 + 0.6839661094418412 * s) * norm

    return TSRKC2StepResult(
        y_new=y_new,
        y_emb=y_emb,
        err=float(err),
        s=s,
        h=h,
        q=q,
        sigma=sigma,
        nfev=nfev,
        coeffs=coeffs,
    )


def _clamp(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)


def propose_new_step(
    h: float,
    err: float,
    err_prev: Optional[float],
    q: float,
    accepted: bool,
    safety: float = 0.8,
    min_factor: float = 0.1,
    max_factor: float = 5.0,
) -> float:
    """
    Step-size predictor: conventional second-order controller plus
    Watts--Gustafsson correction when previous error and q are available.
    """
    tiny = 1e-14
    err = max(float(err), tiny)
    conventional = safety * h / math.sqrt(err)

    if accepted and err_prev is not None and q > 0.0 and err_prev > 0.0:
        gustafsson = safety * h / math.sqrt(err) * (1.0 / q) * math.sqrt(err_prev / err)
        h_new = min(conventional, gustafsson)
    else:
        h_new = conventional

    factor = h_new / h
    if not accepted:
        max_factor = min(max_factor, 1.0)
    factor = _clamp(factor, min_factor, max_factor)
    return h * factor


def solve_tsrkc2(
    rhs: RHSLike,
    t0: float,
    y0: Array,
    tf: float,
    h0: Optional[float] = None,
    spectral_radius: Sigma = None,
    atol: Union[float, Array] = 1e-6,
    rtol: Union[float, Array] = 1e-3,
    eps: float = 0.1,
    rho_error: float = 1.0 / 6.0,
    safety: float = 0.8,
    min_factor: float = 0.1,
    max_factor: float = 5.0,
    max_stages: int = 100000,
    max_steps: int = 100000,
    store_solution: bool = True,
    verbose: bool = False,
) -> TSRKC2Solution:
    """
    Adaptive TSRKC2 integrator.

    Parameters
    ----------
    rhs : object with method compute(y, t)
        Right-hand side object of ODE system.
    spectral_radius : float or callable or None
        Estimate of spectral radius of the Jacobian. If None, a slow finite-
        difference estimate is used at every trial step.
    h0 : float
        Initial step. If None, (tf-t0)/100 is used.

    Returns
    -------
    TSRKC2Solution with fields t, y, stats.
    """
    if tf <= t0:
        raise ValueError("This implementation expects tf > t0")

    y = _asarray_y(y0)
    t = float(t0)
    interval = float(tf - t0)
    h = float(h0) if h0 is not None else interval / 100.0
    h = min(max(h, np.finfo(float).tiny), interval)

    y_prev: Optional[Array] = None
    h_prev: Optional[float] = None
    err_prev: Optional[float] = None

    ts = [t]
    ys = [y.copy()]
    stages = []
    errors = []
    sigmas = []
    hs = []
    qs = []

    nfev = 0
    n_accept = 0
    n_reject = 0
    n_steps = 0

    while t < tf:
        if n_steps >= max_steps:
            raise RuntimeError(f"max_steps={max_steps} exceeded")
        n_steps += 1

        h = min(h, tf - t)
        if h <= 0.0:
            break

        # If the required stage number is too large, reduce h and retry.
        try:
            trial = tsrkc2_step(
                rhs=rhs,
                t=t,
                y=y,
                y_prev=y_prev,
                h=h,
                h_prev=h_prev,
                spectral_radius=spectral_radius,
                atol=atol,
                rtol=rtol,
                eps=eps,
                rho_error=rho_error,
                max_stages=max_stages,
            )
        except RuntimeError:
            h *= 0.5
            n_reject += 1
            continue

        nfev += trial.nfev
        accept = trial.err <= 1.0 or h <= 10.0 * np.finfo(float).eps * max(1.0, abs(t))

        if accept:
            y_old = y.copy()
            t_old = t
            h_accepted = h
            t = t + h
            y = trial.y_new.copy()

            y_prev = y_old
            h_prev = h_accepted

            n_accept += 1
            stages.append(trial.s)
            errors.append(trial.err)
            sigmas.append(trial.sigma)
            hs.append(h_accepted)
            qs.append(trial.q)

            if store_solution:
                ts.append(t)
                ys.append(y.copy())

            h = propose_new_step(
                h=h_accepted,
                err=trial.err,
                err_prev=err_prev,
                q=trial.q,
                accepted=True,
                safety=safety,
                min_factor=min_factor,
                max_factor=max_factor,
            )
            err_prev = max(trial.err, 1e-14)

            if verbose:
                print(
                    f"accepted: t={t_old:.6g}->{t:.6g}, h={h_accepted:.3e}, "
                    f"err={trial.err:.3e}, s={trial.s}, q={trial.q:.3g}, sigma={trial.sigma:.3e}"
                )
        else:
            n_reject += 1
            h = propose_new_step(
                h=h,
                err=trial.err,
                err_prev=err_prev,
                q=trial.q,
                accepted=False,
                safety=safety,
                min_factor=min_factor,
                max_factor=max_factor,
            )
            if verbose:
                print(
                    f"rejected: t={t:.6g}, h_new={h:.3e}, "
                    f"err={trial.err:.3e}, s={trial.s}, q={trial.q:.3g}"
                )

    if not store_solution:
        ts = [float(t0), t]
        ys = [_asarray_y(y0), y.copy()]

    stats = {
        "nfev": nfev,
        "n_steps_total": n_steps,
        "n_accept": n_accept,
        "n_reject": n_reject,
        "max_stage": int(max(stages)) if stages else 0,
        "mean_stage": float(np.mean(stages)) if stages else 0.0,
        "stages": np.asarray(stages, dtype=int),
        "errors": np.asarray(errors, dtype=float),
        "sigmas": np.asarray(sigmas, dtype=float),
        "hs": np.asarray(hs, dtype=float),
        "qs": np.asarray(qs, dtype=float),
    }
    return TSRKC2Solution(t=np.asarray(ts, dtype=float), y=np.asarray(ys, dtype=float), stats=stats)


# ------------------------------ example ------------------------------

def _heat_1d_example() -> None:
    """Small check on u_t = u_xx, u(0)=u(1)=0, u(x,0)=sin(pi*x)."""
    N = 200
    D = 1.0
    x = np.linspace(0.0, 1.0, N + 2)[1:-1]
    dx = 1.0 / (N + 1)
    u0 = np.sin(np.pi * x)

    class Heat1DRHS:
        def compute(self, u: Array, t: float) -> Array:
            dudt = np.empty_like(u)
            dudt[0] = D * (-2.0 * u[0] + u[1]) / dx**2
            dudt[1:-1] = D * (u[:-2] - 2.0 * u[1:-1] + u[2:]) / dx**2
            dudt[-1] = D * (u[-2] - 2.0 * u[-1]) / dx**2
            return dudt

    rhs = Heat1DRHS()

    # Spectral radius of the 1D Dirichlet Laplacian is < 4D/dx^2.
    sigma = 4.0 * D / dx**2

    sol = solve_tsrkc2(
        rhs,
        t0=0.0,
        y0=u0,
        tf=0.1,
        h0=2e-3,
        spectral_radius=sigma,
        atol=1e-7,
        rtol=1e-5,
        max_stages=5000,
        verbose=False,
    )

    u_exact = np.exp(-np.pi**2 * 0.1) * np.sin(np.pi * x)
    err_inf = np.max(np.abs(sol.y[-1] - u_exact))
    print("TSRKC2 heat-equation example")
    print(f"accepted steps = {sol.stats['n_accept']}, rejected = {sol.stats['n_reject']}")
    print(f"nfev = {sol.stats['nfev']}, max stage = {sol.stats['max_stage']}")
    print(f"max error = {err_inf:.3e}")


if __name__ == "__main__":
    _heat_1d_example()
