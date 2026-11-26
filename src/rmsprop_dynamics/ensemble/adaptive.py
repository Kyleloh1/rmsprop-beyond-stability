"""Original-coordinate RMSProp trajectories with fixed and loss-triggered learning rates.

Used by Figures 13 and 14 (Section 8.4, adaptive learning rates).

Equations
---------
Original coordinates, objective L(x) = x^T A x / 2, gradient g = A x:

    v_{k+1} = beta v_k + q g_k g_k                 (q = one_minus_beta)
    x_{k+1} = x_k - h g_k / (sqrt(v_{k+1}) + eps)

Loss-triggered schedule (Section 8.4 text): with window N = 300,

    Lbar_k = mean(L(x_{k-N+1}), ..., L(x_k)),
    plateau at k if |Lbar_k - Lbar_{k-N}| <= rel_tol * max(Lbar_k, Lbar_{k-N}).

When the plateau test holds for ``consecutive`` updates in a row, h is divided
by ``factor``; after each reduction the counter restarts and ``min_since`` new
losses are collected before testing again. Reductions stop at ``h_floor``; the
run stops ``tail_after_last_cut`` updates after the last reduction.

Conventions
-----------
Step k = 0 is the initial state; arrays have one row per iterate.

Arithmetic
----------
binary64; the gradient A x is summed left to right (``maps.matvec``), which
reproduces the legacy plot_asym_adaptive.py trajectories bit for bit. The
loss has two options: 'explicit' (default, left-to-right sums, portable) and
'numpy_matmul' (the legacy expression ``0.5 * x @ A @ x``, whose rounding
depends on the BLAS library; on the legacy platform it reproduces the legacy
loss arrays bit for bit). The two differ in the last bit for some iterates;
the schedule's reduction steps are the same with both.

Not claimed
-----------
Floating-point trajectories only.

Legacy source
-------------
investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_adaptive.py
(step, loss, fixed, scheduled).
"""

from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..model.maps import rmsprop_step_original
from ..results import History, ResultBase, freeze

ORIGINAL_STATE_ORDER = ("x1", "x2", "x3")


@dataclass(frozen=True)
class FixedRateOptions:
    """Options of ``fixed_rate_trajectory``.

    Fields (defaults = legacy values of plot_asym_adaptive.py)
    ------
    h             learning rate (0.1)
    steps         number of updates (50,000)
    beta          0.98
    one_minus_beta the literal 0.02 used by the legacy script
    epsilon       1e-7
    loss_rounding 'explicit' (default) or 'numpy_matmul' (see module docstring)
    """

    h: float = 0.1
    steps: int = 50_000
    beta: float = 0.98
    one_minus_beta: float = 0.02
    epsilon: float = 1e-7
    loss_rounding: str = "explicit"

    def __post_init__(self):
        require(self.h > 0, "rmsprop_dynamics:adaptive:BadRate", f"h={self.h}")
        require(self.loss_rounding in LOSS_ROUNDINGS, "rmsprop_dynamics:adaptive:BadRounding",
                f"loss_rounding={self.loss_rounding!r}")
        require(self.steps >= 1, "rmsprop_dynamics:adaptive:BadSteps", f"steps={self.steps}")


@dataclass(frozen=True)
class OriginalTrajectoryResult(ResultBase):
    """Trajectory in original coordinates.

    Fields (besides ResultBase)
    ------
    x        (n+1, d) iterates x_0..x_n
    loss     (n+1,) L(x_k) = x_k^T A x_k / 2
    h        (n+1,) learning rate used to produce x_k (h[0] = initial rate)
    cuts     tuple of iterate indices k at which h was divided (schedule only)
    """

    x: np.ndarray = None
    loss: np.ndarray = None
    h: np.ndarray = None
    cuts: tuple = ()


LOSS_ROUNDINGS = ("explicit", "numpy_matmul")


def loss_value(a, x, rounding="explicit"):
    """Loss L(x) = x^T A x / 2.

    Inputs
    ------
    a        : (d,d) Hessian
    x        : (d,) parameters
    rounding : 'explicit' computes sum_j ((0.5 x) A)_j x_j with left-to-right
               sums (portable); 'numpy_matmul' evaluates the legacy
               expression ``0.5 * x @ a @ x`` through NumPy/BLAS

    Outputs
    -------
    float
    """
    if rounding == "numpy_matmul":
        return float(0.5 * x @ a @ x)
    require(rounding == "explicit", "rmsprop_dynamics:adaptive:BadRounding", f"rounding={rounding!r}")
    half = 0.5 * np.asarray(x, dtype=float)
    d = half.size
    total = 0.0
    for j in range(d):
        row = half[0] * a[0, j]
        for i in range(1, d):
            row = row + half[i] * a[i, j]
        total = total + row * x[j]
    return float(total)


def fixed_rate_trajectory(a, x0, v0, options=FixedRateOptions()):
    """Iterate RMSProp at a fixed learning rate in original coordinates.

    Inputs
    ------
    a : (d,d) float64 Hessian
    x0, v0 : (d,) float64 initial parameters and second moment
    options : FixedRateOptions

    Outputs
    -------
    OriginalTrajectoryResult with schema 'rmsprop-original-fixed-rate-v1'.
    """
    a = np.asarray(a, dtype=float)
    x = np.array(x0, dtype=float)
    v = np.array(v0, dtype=float)
    require(x.shape == v.shape == (a.shape[0],), "rmsprop_dynamics:adaptive:WrongShape", "x0, v0 must be (d,)")
    xs = np.empty((options.steps + 1, x.size))
    losses = np.empty(options.steps + 1)
    xs[0] = x
    losses[0] = loss_value(a, x, options.loss_rounding)
    for k in range(1, options.steps + 1):
        x, v = rmsprop_step_original(x, v, options.h, a, options.beta, options.one_minus_beta, options.epsilon)
        xs[k] = x
        losses[k] = loss_value(a, x, options.loss_rounding)
    require(np.all(np.isfinite(xs)), "rmsprop_dynamics:adaptive:NonFinite", "trajectory left the finite range")
    return OriginalTrajectoryResult(
        schema="rmsprop-original-fixed-rate-v1", state_order=ORIGINAL_STATE_ORDER,
        map_convention="original coordinates: v'=beta v+q g*g, x'=x-h g/(sqrt(v')+eps), g=A x",
        x=freeze(xs), loss=freeze(losses), h=freeze(np.full(options.steps + 1, options.h)))


@dataclass(frozen=True)
class ScheduleOptions:
    """Options of ``loss_triggered_schedule`` (defaults = Section 8.4 text).

    Fields
    ------
    h0                 initial learning rate (0.1)
    factor             divide h by this at each reduction (10)
    window             averaging window N (300)
    rel_tol            plateau tolerance (0.10)
    consecutive        plateau must hold this many updates in a row (300)
    min_since          losses collected after a reduction before testing (600)
    h_floor            no reduction once h <= h_floor (1e-5)
    cuts               number of reductions expected (4)
    tail_after_last_cut updates performed after the last reduction (3,000)
    max_steps          hard cap: at most max_steps - 1 = 19,999 updates (legacy loop
                       ``range(1, 20000)``)
    beta, one_minus_beta, epsilon, loss_rounding  as in FixedRateOptions
    """

    h0: float = 0.1
    factor: float = 10.0
    window: int = 300
    rel_tol: float = 0.10
    consecutive: int = 300
    min_since: int = 600
    h_floor: float = 1e-5
    cuts: int = 4
    tail_after_last_cut: int = 3000
    max_steps: int = 20_000
    beta: float = 0.98
    one_minus_beta: float = 0.02
    epsilon: float = 1e-7
    loss_rounding: str = "explicit"

    def __post_init__(self):
        require(self.loss_rounding in LOSS_ROUNDINGS, "rmsprop_dynamics:adaptive:BadRounding",
                f"loss_rounding={self.loss_rounding!r}")
        require(self.window >= 1 and self.consecutive >= 1 and self.cuts >= 1 and self.max_steps >= 2
                and 0 < self.rel_tol and 0 < self.h_floor < self.h0, "rmsprop_dynamics:adaptive:BadSchedule",
                "window, consecutive, cuts must be >= 1, max_steps >= 2, rel_tol > 0, 0 < h_floor < h0")
        require(self.min_since >= 2 * self.window, "rmsprop_dynamics:adaptive:BadWindow",
                "min_since must cover two windows")
        require(self.factor > 1, "rmsprop_dynamics:adaptive:BadFactor", f"factor={self.factor}")


def loss_triggered_schedule(a, x0, v0, options=ScheduleOptions()):
    """Run RMSProp and divide h by ``factor`` at loss plateaus.

    Inputs
    ------
    a : (d,d) Hessian;  x0, v0 : (d,) initial state;  options : ScheduleOptions

    Outputs
    -------
    OriginalTrajectoryResult with schema 'rmsprop-loss-triggered-schedule-v1';
    ``cuts`` lists the iterates k at which h was reduced and ``converged`` is
    True when exactly ``options.cuts`` reductions occurred.
    """
    a = np.asarray(a, dtype=float)
    x = np.array(x0, dtype=float)
    v = np.array(v0, dtype=float)
    h = options.h0
    xs, losses, rates, cuts = [x.copy()], [loss_value(a, x, options.loss_rounding)], [h], []
    consecutive = 0
    since = 0
    history_note = []
    for k in range(1, options.max_steps):
        x, v = rmsprop_step_original(x, v, h, a, options.beta, options.one_minus_beta, options.epsilon)
        xs.append(x.copy())
        losses.append(loss_value(a, x, options.loss_rounding))
        rates.append(h)
        since += 1
        if h > options.h_floor and since >= options.min_since:
            current = np.mean(losses[-options.window:])
            previous = np.mean(losses[-2 * options.window:-options.window])
            plateau = abs(current - previous) <= options.rel_tol * max(current, previous)
            consecutive = consecutive + 1 if plateau else 0
            if consecutive >= options.consecutive:
                cuts.append(k)
                history_note.append((k, h))
                h /= options.factor
                since = 0
                consecutive = 0
        if len(cuts) == options.cuts and since >= options.tail_after_last_cut:
            break
    history = History()
    for k, old in history_note:
        history = history.append(k, "h_before_cut", old)
    return OriginalTrajectoryResult(
        schema="rmsprop-loss-triggered-schedule-v1", state_order=ORIGINAL_STATE_ORDER,
        map_convention="original coordinates: v'=beta v+q g*g, x'=x-h g/(sqrt(v')+eps), g=A x",
        converged=len(cuts) == options.cuts, history=history,
        x=freeze(np.asarray(xs)), loss=freeze(np.asarray(losses)), h=freeze(np.asarray(rates)),
        cuts=tuple(cuts))


def trailing_mean(values, window):
    """Trailing mean of the latest ``window`` values.

    Inputs
    ------
    values : (n,) numbers;  window : int >= 1

    Outputs
    -------
    (n - window + 1,) array; entry k is the mean of values[k .. k+window-1],
    i.e. the trailing mean at iterate k + window - 1 (``np.convolve`` 'valid').
    """
    return np.convolve(np.asarray(values, dtype=float), np.ones(window) / window, mode="valid")

