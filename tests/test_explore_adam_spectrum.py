"""The Adam orbit explorer: the five QR kernels and the command line.

* each kernel adam_spectrum_d1 ... adam_spectrum_d5 agrees bit for bit with a
  pure-Python twin of the same arithmetic, and contains no fused multiply-add;
* the d = 3 orbit equals the paper's FMA-free Adam kernel
  ``kernels.adam.adam_step9`` bit for bit, and the leading exponent agrees
  with a tangent run of ``adam_step9`` started at the same iterate;
* at beta1 = 0 the X and W components of a step equal the RMSProp step;
* the sum of the exponents equals the mean log|det DG_beta1|;
* beta1 = 0, other dimensions and mismatched shapes are rejected;
* the command line runs for every d and writes its files.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "explore"))

import adam_spectrum_kernels as S  # noqa: E402
import explore_adam_orbit as E  # noqa: E402
import spectrum_kernels as R  # noqa: E402
from rmsprop_dynamics.kernels.adam import adam_step9  # noqa: E402
from rmsprop_dynamics.kernels._jit import fma_instructions  # noqa: E402

BETA2 = 0.98


def _q(q):
    """Return the value of 1 - beta2 to use: ``q``, or 1.0 - 0.98 at run time when q is None."""
    return 1.0 - BETA2 if q is None else q


def _twin(z0, a, beta1, q, c, floor, start, stop, nblocks):
    """Pure-Python version of ``adam_spectrum_core``, with the same operations in the same order.

    Returns the sums of log growth per block (nblocks, 3n), the orbit from ``start`` to ``stop``
    and the final state.
    """
    n = a.shape[0]
    m = 3 * n
    p = 1.0 - beta1
    z = [float(v) for v in z0]
    v = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
    sums = [[0.0] * m for _ in range(nblocks)]
    block = (stop - start) // nblocks
    orbit = []
    for t in range(stop):
        jac = [[0.0] * m for _ in range(m)]
        new = [0.0] * m
        for i in range(n):
            g = 0.0
            for j in range(n):
                g += a[i, j] * z[j]
            mp = beta1 * z[n + i] + p * g
            wi = z[2 * n + i]
            wp = math.sqrt(BETA2 * wi * wi + q * g * g)
            den = wp + c
            wd = floor if wp < floor else wp
            b = q * g / wd
            e = BETA2 * wi / wd
            r = mp / (den * den)
            for j in range(n):
                jac[i][j] = -(p * a[i, j]) / den + r * (b * a[i, j])
                jac[n + i][j] = p * a[i, j]
                jac[2 * n + i][j] = b * a[i, j]
            jac[i][i] += 1.0
            jac[i][n + i] = -beta1 / den
            jac[i][2 * n + i] = r * e
            jac[n + i][n + i] = beta1
            jac[2 * n + i][2 * n + i] = e
            new[i] = z[i] - mp / den
            new[n + i] = mp
            new[2 * n + i] = wp
        if t >= start:
            orbit.append(list(z))
            work = [[0.0] * m for _ in range(m)]
            for i in range(m):
                for j in range(m):
                    acc = 0.0
                    for l in range(m):
                        acc += jac[i][l] * v[l][j]
                    work[i][j] = acc
            v = work
            logs = [0.0] * m
            for j in range(m):
                for _pass in range(2):
                    for k in range(j):
                        dot = 0.0
                        for i in range(m):
                            dot += v[i][k] * v[i][j]
                        for i in range(m):
                            v[i][j] -= dot * v[i][k]
                norm = 0.0
                for i in range(m):
                    norm += v[i][j] * v[i][j]
                norm = math.sqrt(norm)
                logs[j] = math.log(norm)
                for i in range(m):
                    v[i][j] /= norm
            bi = min((t - start) // block, nblocks - 1)
            for j in range(m):
                sums[bi][j] += logs[j]
        z = new
    return np.array(sums), np.array(orbit), np.array(z)


@pytest.mark.parametrize("d", [1, 2, 3, 4, 5])
def test_kernel_matches_twin_and_is_fma_free(d):
    """For each d the kernel equals ``_twin`` bit for bit and contains no FMA instruction."""
    a, h, z0, q, _ = E.adam_paper_setting(d)
    q, c, beta1 = _q(q), 1e-7 / h, 0.01
    start, stop, nblocks = 40, 140, 4
    sums, orbit, final = _twin(z0, a, beta1, q, c, R.MEMORY_FLOOR, start, stop, nblocks)
    z = np.array(z0, dtype=np.float64)
    m = 3 * d
    block_sums, logdet = np.zeros((nblocks, m)), np.zeros(nblocks)
    out = np.empty((stop - start, m))
    kernel = S.adam_spectrum_kernel(d)
    kept, bad = kernel(z, np.ascontiguousarray(a), beta1, BETA2, q, c, R.MEMORY_FLOOR, start, stop, np.eye(m),
                       block_sums, logdet, out, 1)
    assert bad == -1 and kept == stop - start
    assert np.array_equal(block_sums, sums)
    assert np.array_equal(out, orbit)
    assert np.array_equal(z, final)
    assert fma_instructions(kernel) == [], kernel.__name__


def _leading_exponent(z0, beta1, h, a, q, steps):
    """Return the leading exponent per step of G_beta1 from one tangent under ``adam_step9``.

    The tangent is renormalized after every step, and the result is the mean log growth.
    """
    z, t = z0.copy(), np.zeros(9)
    t[0] = 1.0
    total = 0.0
    for _ in range(steps):
        adam_step9(z, t, beta1, h, a, BETA2, q, 1e-7, 1e-300, True)
        norm = math.sqrt(float(np.dot(t, t)))
        t /= norm
        total += math.log(norm)
    assert np.all(np.isfinite(z))
    return total / steps


@pytest.mark.parametrize("beta1", [0.01, 0.3])
def test_d3_orbit_is_the_papers_and_leading_exponent_agrees(beta1):
    """For d = 3 the orbit equals that of ``adam_step9`` bit for bit, and the leading exponents agree to 1e-10."""
    a, h, z0, _, _ = E.adam_paper_setting(3)
    q = 1.0 - BETA2
    z, t = np.array(z0, dtype=np.float64), np.zeros(9)
    for _ in range(1000):
        adam_step9(z, t, beta1, h, a, BETA2, q, 1e-7, 1e-300, False)
    r = S.adam_lyapunov_spectrum(z0, a, h, beta1, 1000, 1001, blocks=1)
    assert np.array_equal(r["orbit"][0], z)
    measure = 20_000
    leading = _leading_exponent(z, beta1, h, a, q, measure)
    mine = S.adam_lyapunov_spectrum(z0, a, h, beta1, 1000, 1000 + measure, blocks=1)
    assert abs(mine["exponents"][0] - leading) <= 1e-10 * abs(leading)


@pytest.mark.parametrize("d", [1, 2, 3, 4, 5])
def test_beta1_zero_step_is_rmsprop(d):
    """At beta1 = 0 the (X, W) part of an Adam step equals an RMSProp step bit for bit, for each d."""
    a, h, z0, q, _ = E.adam_paper_setting(d)
    q, c = _q(q), 1e-7 / h
    z = np.array(z0, dtype=np.float64)
    zr = np.r_[z[:d], z[2 * d:]]
    znew, zrnew = np.empty(3 * d), np.empty(2 * d)
    for _ in range(200):
        S.adam_step(z, np.ascontiguousarray(a), 0.0, BETA2, q, c, znew)
        R.g_step(zr, np.ascontiguousarray(a), BETA2, q, c, zrnew)
        z, zr = znew.copy(), zrnew.copy()
        assert np.array_equal(np.r_[z[:d], z[2 * d:]], zr)


@pytest.mark.parametrize("d", [1, 2, 3, 4, 5])
def test_sum_of_exponents_equals_mean_log_det(d):
    """The sum of the Lyapunov exponents equals the mean of log|det DG_beta1| along the orbit."""
    a, h, z0, q, _ = E.adam_paper_setting(d)
    r = S.adam_lyapunov_spectrum(z0, a, h, 0.05, 1000, 6000, one_minus_beta2=q, blocks=5)
    total, logdet = r["sum_check"]
    assert r["first_bad"] == -1
    assert abs(total - logdet) <= 1e-10 * max(1.0, abs(logdet))


def test_rejects_bad_input():
    """beta1 = 0, d = 6 and a state of the wrong length are rejected."""
    a, h, z0, _, _ = E.adam_paper_setting(3)
    with pytest.raises(ValueError):
        S.adam_lyapunov_spectrum(z0, a, h, 0.0, 0, 10, blocks=1)
    with pytest.raises(ValueError):
        S.adam_spectrum_kernel(6)
    with pytest.raises(ValueError):
        S.adam_lyapunov_spectrum(np.zeros(6), a, h, 0.1, 0, 10, blocks=1)
    with pytest.raises(SystemExit):
        E.main(["--beta1", "0", "--no-show"])


@pytest.mark.parametrize("d", [1, 2, 3, 4, 5])
def test_command_line(d):
    """The command line runs for each d and writes its PNG, PDF and NPZ files."""
    name = f"pytest_adam_d{d}"
    assert E.main(["--d", str(d), "--start", "100", "--end", "2100", "--no-show", "--name", name]) == 0
    out = ROOT / "outputs" / "explore"
    for suffix in (".png", ".pdf", ".npz"):
        path = out / f"{name}{suffix}"
        assert path.is_file()
        path.unlink()
