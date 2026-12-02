"""RMSProp in original coordinates with a fixed or a loss-triggered learning rate (Figures 13, 14).

The step is ``model.maps.rmsprop_step_original`` and the loss is L(x) = x^T A x / 2. The
schedule of Section 8.4 uses the trailing mean Lbar_k of the last N = 300 losses and calls k
a plateau when |Lbar_k - Lbar_{k-N}| <= rel_tol max(Lbar_k, Lbar_{k-N}). After ``consecutive``
plateau updates in a row h is divided by ``factor``; the counter then restarts and
``min_since`` new losses are collected before the next test. No reduction is made once
h <= h_floor, and the run stops ``tail_after_last_cut`` updates after the last reduction.

Arrays have one row per iterate, starting with the initial state. The gradient uses
``maps.matvec`` and reproduces the saved trajectories bit for bit. The loss is either
'explicit' (left-to-right sums, portable, the default) or 'numpy_matmul' (``0.5 * x @ A @ x``,
whose rounding depends on BLAS; on the pinned platform it reproduces the saved loss arrays).
The two differ in the last bit for some iterates but give the same reduction steps.
"""

from dataclasses import dataclass

import numpy as np

from ..errors import require
from ..model.maps import rmsprop_step_original
from ..results import History, ResultBase, freeze

ORIGINAL_STATE_ORDER = ("x1", "x2", "x3")


@dataclass(frozen=True)
class FixedRateOptions:
    """Options of ``fixed_rate_trajectory``; the defaults are those of Figure 13."""

    h: float = 0.1
    steps: int = 50_000  # number of updates
    beta: float = 0.98
    one_minus_beta: float = 0.02
    epsilon: float = 1e-7
    loss_rounding: str = "explicit"  # 'explicit' or 'numpy_matmul' (module docstring)

    def __post_init__(self):
        """Check the learning rate, the number of steps and the way the loss is rounded."""
        require(self.h > 0, "rmsprop_dynamics:adaptive:BadRate", f"h={self.h}")
        require(self.loss_rounding in LOSS_ROUNDINGS, "rmsprop_dynamics:adaptive:BadRounding",
                f"loss_rounding={self.loss_rounding!r}")
        require(self.steps >= 1, "rmsprop_dynamics:adaptive:BadSteps", f"steps={self.steps}")


@dataclass(frozen=True)
class OriginalTrajectoryResult(ResultBase):
    """An RMSProp trajectory in the original coordinates x, with the loss and the learning rate at each iterate."""


    x: np.ndarray = None  # (n+1, d) iterates x_0..x_n
    loss: np.ndarray = None  # (n+1,) L(x_k)
    h: np.ndarray = None  # (n+1,) rate that produced x_k; h[0] is the initial rate
    cuts: tuple = ()  # iterates k at which h was divided (schedule only)


LOSS_ROUNDINGS = ("explicit", "numpy_matmul")


def loss_value(a, x, rounding="explicit"):
    """Return the loss L(x) = x^T A x / 2 as a float, for x of shape (d,).

    'explicit' computes sum_j ((0.5 x) A)_j x_j with left-to-right sums; 'numpy_matmul'
    evaluates ``0.5 * x @ a @ x`` through NumPy and BLAS.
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
    """Iterate RMSProp for options.steps steps at the fixed rate options.h from (x0, v0), each of shape (d,).

    Returns an ``OriginalTrajectoryResult``; a non-finite iterate raises ``RmspropError``.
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
    """Options of ``loss_triggered_schedule``; the defaults are those of Section 8.4."""

    h0: float = 0.1
    factor: float = 10.0  # h is divided by this at each reduction
    window: int = 300  # averaging window N
    rel_tol: float = 0.10  # plateau tolerance
    consecutive: int = 300  # plateau updates in a row needed for a reduction
    min_since: int = 600  # losses collected after a reduction before testing again
    h_floor: float = 1e-5  # no reduction once h <= h_floor
    cuts: int = 4  # number of reductions expected
    tail_after_last_cut: int = 3000  # updates performed after the last reduction
    max_steps: int = 20_000  # at most max_steps - 1 updates
    beta: float = 0.98
    one_minus_beta: float = 0.02
    epsilon: float = 1e-7
    loss_rounding: str = "explicit"

    def __post_init__(self):
        """Check the parameters of the schedule."""
        require(self.loss_rounding in LOSS_ROUNDINGS, "rmsprop_dynamics:adaptive:BadRounding",
                f"loss_rounding={self.loss_rounding!r}")
        require(self.window >= 1 and self.consecutive >= 1 and self.cuts >= 1 and self.max_steps >= 2
                and 0 < self.rel_tol and 0 < self.h_floor < self.h0, "rmsprop_dynamics:adaptive:BadSchedule",
                "window, consecutive, cuts must be >= 1, max_steps >= 2, rel_tol > 0, 0 < h_floor < h0")
        require(self.min_since >= 2 * self.window, "rmsprop_dynamics:adaptive:BadWindow",
                "min_since must cover two windows")
        require(self.factor > 1, "rmsprop_dynamics:adaptive:BadFactor", f"factor={self.factor}")


def loss_triggered_schedule(a, x0, v0, options=ScheduleOptions()):
    """Run RMSProp from (x0, v0), each of shape (d,), and divide h by options.factor at loss plateaus.

    The rule is that of the module docstring. Returns an ``OriginalTrajectoryResult``: its ``cuts`` lists
    the iterates at which h was reduced, and ``converged`` is True when exactly options.cuts reductions
    occurred.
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
    """Return the means of ``window`` consecutive values; entry k is the trailing mean at iterate k + window - 1."""
    return np.convolve(np.asarray(values, dtype=float), np.ones(window) / window, mode="valid")

