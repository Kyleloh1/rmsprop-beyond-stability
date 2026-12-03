"""The orbit explorer: the five QR kernels, the Kaplan-Yorke dimension and the command line.

* each kernel spectrum_d1 ... spectrum_d5 agrees bit for bit with a pure-Python
  twin of the same arithmetic, and contains no fused multiply-add;
* the d = 3 orbit equals the paper's kernel ``kernels.lyapunov_qr.g_step``
  bit for bit, and the leading exponent agrees with ``qr_exponents``;
* the sum of the exponents equals the mean log|det DG|;
* the dispatch rejects other dimensions and mismatched shapes;
* the command line runs for every d and writes its files.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "explore"))

import spectrum_kernels as S  # noqa: E402
import explore_orbit as E  # noqa: E402
from rmsprop_dynamics.ensemble.lyapunov_protocols import QRExponentOptions, qr_exponents  # noqa: E402
from rmsprop_dynamics.kernels import lyapunov_qr  # noqa: E402
from rmsprop_dynamics.kernels._jit import fma_instructions  # noqa: E402


def _twin(z0, a, beta, q, c, floor, start, stop, nblocks):
    """Pure-Python version of ``spectrum_core``, with the same operations in the same order.

    Returns the sums of log growth per block (nblocks, 2n), the orbit from ``start`` to ``stop``
    and the final state.
    """
    n = a.shape[0]
    m = 2 * n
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
            wi = z[n + i]
            w = math.sqrt(beta * wi * wi + q * g * g)
            den = w + c
            wd = floor if w < floor else w
            b = q * g / wd
            e = beta * wi / wd
            kappa = 1.0 / den - g * b / (den * den)
            mu = g * e / (den * den)
            for j in range(n):
                jac[i][j] = -kappa * a[i, j]
                jac[n + i][j] = b * a[i, j]
            jac[i][i] += 1.0
            jac[i][n + i] = mu
            jac[n + i][n + i] = e
            new[i] = z[i] - g / den
            new[n + i] = w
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
    a, h, z0, q, _ = E.paper_setting(d)
    q = 1.0 - 0.98 if q is None else q
    c = 1e-7 / h
    start, stop, nblocks = 40, 140, 4
    sums, orbit, final = _twin(z0, a, 0.98, q, c, S.MEMORY_FLOOR, start, stop, nblocks)
    z = np.array(z0, dtype=np.float64)
    m = 2 * d
    v = np.eye(m)
    block_sums = np.zeros((nblocks, m))
    logdet = np.zeros(nblocks)
    out = np.empty((stop - start, m))
    kernel = S.spectrum_kernel(d)
    kept, bad = kernel(z, np.ascontiguousarray(a), 0.98, q, c, S.MEMORY_FLOOR, start, stop, v, block_sums,
                       logdet, out, 1)
    assert bad == -1 and kept == stop - start
    assert np.array_equal(block_sums, sums)
    assert np.array_equal(out, orbit)
    assert np.array_equal(z, final)
    assert fma_instructions(kernel) == [], kernel.__name__


def test_d3_orbit_is_the_papers_and_leading_exponent_agrees():
    """For d = 3 the orbit equals that of ``g_step`` bit for bit, and the leading exponent that of ``qr_exponents``."""
    a, h, z0, _, _ = E.paper_setting(3)
    q = 1.0 - 0.98
    z = np.array(z0, dtype=np.float64)
    for _ in range(1000):
        lyapunov_qr.g_step(z, h, a, 0.98, q, 1e-7)
    r = S.lyapunov_spectrum(z0, a, h, 1000, 1001, blocks=1)
    assert np.array_equal(r["orbit"][0], z)
    burn, measure = 5_000, 20_000
    ref = qr_exponents(np.array([z0]), h, a, QRExponentOptions(burn=burn, warm=0, measure=measure, blocks=1))
    mine = S.lyapunov_spectrum(z0, a, h, 2 * burn, 2 * (burn + measure), blocks=1)
    assert abs(mine["exponents"][0] - ref.exponents[0, 0]) <= 1e-10 * abs(ref.exponents[0, 0])


@pytest.mark.parametrize("d", [1, 2, 3, 4, 5])
def test_sum_of_exponents_equals_mean_log_det(d):
    """The sum of the Lyapunov exponents equals the mean of log|det DG| along the orbit."""
    a, h, z0, q, _ = E.paper_setting(d)
    r = S.lyapunov_spectrum(z0, a, h, 1000, 6000, one_minus_beta=q, blocks=5)
    total, logdet = r["sum_check"]
    assert r["first_bad"] == -1
    assert abs(total - logdet) <= 1e-10 * max(1.0, abs(logdet))


def test_kaplan_yorke():
    """The Kaplan-Yorke dimension of four short spectra equals the value computed by hand."""
    assert S.kaplan_yorke([0.1, 0.0, -0.2]) == pytest.approx(2.5)
    assert S.kaplan_yorke([-0.1, -0.2]) == 0.0
    assert S.kaplan_yorke([0.2, -0.1]) == 2.0
    assert S.kaplan_yorke([-0.4, 0.3, -0.1]) == pytest.approx(2 + (0.3 - 0.1) / 0.4)


def test_dispatch_rejects_bad_dimensions():
    """d = 6, and a state whose length does not fit the matrix, are rejected."""
    with pytest.raises(ValueError):
        S.spectrum_kernel(6)
    with pytest.raises(ValueError):
        S.lyapunov_spectrum(np.zeros(4), np.eye(3), 1e-6, 0, 10)


@pytest.mark.parametrize("d", [1, 2, 3, 4, 5])
def test_command_line(d, tmp_path):
    """The command line runs for each d and writes its PNG, PDF and NPZ files."""
    name = f"pytest_d{d}"
    assert E.main(["--d", str(d), "--start", "100", "--end", "2100", "--no-show", "--name", name]) == 0
    out = ROOT / "outputs" / "explore"
    for suffix in (".png", ".pdf", ".npz"):
        path = out / f"{name}{suffix}"
        assert path.is_file()
        path.unlink()


def test_early_stop_means_use_the_measured_steps():
    """If an orbit becomes non-finite, the exponents are means over the steps before that, whatever the planned end."""
    from spectrum_kernels import spectrum_result
    sums = np.array([[3.0, -6.0], [0.0, 0.0]])
    for end in (100, 1000):
        r = spectrum_result(1, 1e-6, 0, end, sums.copy(), np.array([-3.0, 0.0]), np.zeros((0, 2)), 1,
                            np.zeros(2), first_bad=29)
        assert r["measured_steps"] == 30
        np.testing.assert_allclose(r["exponents"], [0.1, -0.2])
        assert np.isnan(r["block_exponents"][1]).all()


def test_beta_without_matching_weight_and_mixed_starts_are_refused():
    """A value of 1 - beta that does not match beta, and starts in mixed coordinates, are refused.

    Changing beta alone makes 1 - beta evaluated at run time.
    """
    import types
    from explore_orbit import memory_weight, no_mixed_start
    assert memory_weight(0.98, None, 0.02) == 0.02
    assert memory_weight(0.9, None, 0.02) is None
    with pytest.raises(SystemExit):
        memory_weight(0.9, 0.02, None)
    with pytest.raises(SystemExit):
        no_mixed_start(types.SimpleNamespace(x0=None, v0="9e-12", X0="2", W0=None), ("x0", "v0"), ("X0", "W0"))
