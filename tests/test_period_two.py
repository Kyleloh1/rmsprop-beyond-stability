"""Tests of the symmetric period-two library (rmsprop_dynamics.period_two)."""


import numpy as np
import pytest

from rmsprop_dynamics.errors import RmspropError
from rmsprop_dynamics.model.maps import rmsprop_jacobian, rmsprop_step
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.paths import setup_project_paths
from rmsprop_dynamics.period_two import continuation as continuation_module
from rmsprop_dynamics.period_two.continuation import (CrossingOptions, FoldOptions, PalcOptions, analyze_path,
                                                  continue_seed, match_multipliers, palc_correct, physical_y,
                                                  refine_fold, refine_unit_crossing, scaled_y, tangent_at)
from rmsprop_dynamics.period_two.corners import (CornerContinuationOptions, align_representatives,
                                             continue_from_corners, status_runs)
from rmsprop_dynamics.period_two.crossing import (PRIMARY_X0, PrimaryCrossingOptions, PrimaryOrbitOptions,
                                              evaluate_leading_modulus, leading_modulus, primary_crossing,
                                              primary_orbits)
from rmsprop_dynamics.period_two.symmetric import (PeriodTwoProblem, SeedOptions, StabilityOptions, canonicalize,
                                               classify_multipliers, corner_asymptotic, corner_classes,
                                               corner_seeds, evaluate_orbit, gradient_residual,
                                               period_two_multipliers, period_two_nodes, reduced_residual,
                                               solve_gradient_hybr, solve_reduced_least_squares,
                                               solve_reduced_newton)
from rmsprop_dynamics.verification import rounds_to


@pytest.fixture(scope="module")
def spec():
    """The RMSProp map parameters for A, with the run-time value of 1 - beta."""
    paths = setup_project_paths()
    return model_spec(load_exact_model(paths.saved / "model" / "exact_model.json"), "runtime")


@pytest.fixture(scope="module")
def problem(spec):
    """The period-two problem for A."""
    return PeriodTwoProblem(spec)


@pytest.fixture(scope="module")
def orbit_x(spec):
    """The primary period-two orbit at h = 6e-7 (s4 branch) as (x, h)."""
    h = 6.0e-7
    return np.array(solve_gradient_hybr(np.array(PRIMARY_X0), spec.epsilon / h, spec.a).x), h


def _fd(fun, x, step=1e-7):
    """Return the Jacobian of ``fun`` at x by central differences, columns inputs."""
    cols = []
    for k in range(len(x)):
        e = np.zeros(len(x))
        e[k] = step
        cols.append((fun(x + e) - fun(x - e)) / (2 * step))
    return np.array(cols).T


def test_problem_parameters(problem):
    """lambda_max, h_* and the conversions between kappa, c and h have their expected values."""
    assert abs(problem.lambda_max - 1.18) < 1e-14
    assert rounds_to(problem.h_star, "1.6949e-7")
    kappa = 0.3
    assert problem.c_from_kappa(kappa) == 0.5 * kappa * problem.lambda_max
    assert abs(problem.h_from_kappa(kappa) - problem.h_star / kappa) < 1e-20


def test_problem_rejects_inside_placement(spec):
    """A map with the regularizer inside the root is rejected."""
    from rmsprop_dynamics.model.spec import RMSPropMapSpec
    with pytest.raises(RmspropError, match="Placement"):
        PeriodTwoProblem(RMSPropMapSpec(a=spec.a, placement="inside"))


def test_residual_forms_agree_and_jacobians(spec, orbit_x):
    """Both residuals vanish at the orbit, and their Jacobians agree with central differences."""
    x, h = orbit_x
    c = spec.epsilon / h
    assert np.max(np.abs(gradient_residual(x, c, spec.a))) < 1e-14
    assert np.max(np.abs(reduced_residual(x, c, spec.a))) < 1e-14
    y = x + np.array([1e-3, -2e-3, 5e-4])
    _, jx, jp = reduced_residual(y, c, spec.a, jacobian=True, dc=1.0)
    assert np.allclose(jx, _fd(lambda v: reduced_residual(v, c, spec.a), y), atol=1e-7)
    fd_c = (reduced_residual(y, c + 1e-9, spec.a) - reduced_residual(y, c - 1e-9, spec.a)) / 2e-9
    assert np.allclose(jp, fd_c, atol=1e-6)
    _, js = gradient_residual(y, c, spec.a, jacobian=True)
    assert np.allclose(js, _fd(lambda v: gradient_residual(v, c, spec.a), y), atol=1e-6)


def test_nodes_are_exchanged_by_the_map(spec, orbit_x):
    """G maps each of the two points of the orbit to the other."""
    x, h = orbit_x
    z_even, z_odd = period_two_nodes(x, spec.a)
    assert np.max(np.abs(rmsprop_step(z_even, h, spec) - z_odd)) < 1e-14
    assert np.max(np.abs(rmsprop_step(z_odd, h, spec) - z_even)) < 1e-14


def test_multipliers_are_antipodal_and_cyclic(spec, orbit_x):
    """The multipliers are the same for x and -x and for either starting point of the orbit.

    At h = 6e-7, above the Neimark-Sacker point, a complex pair is unstable.
    """
    x, h = orbit_x
    mu, m = period_two_multipliers(x, h, spec)
    mu_neg, _ = period_two_multipliers(-x, h, spec)
    z_even, z_odd = period_two_nodes(x, spec.a)
    other = np.linalg.eigvals(rmsprop_jacobian(z_even, h, spec) @ rmsprop_jacobian(z_odd, h, spec))
    for values in (mu_neg, other):
        assert np.allclose(np.sort_complex(mu), np.sort_complex(values), atol=1e-12)
    assert m.shape == (6, 6)
    orbit = evaluate_orbit(x, h, spec)
    assert orbit.classification["unstable_type"] == "complex_pair"   # h = 6e-7 > h_c


def test_multipliers_undefined_at_zero_memory(spec):
    """At x = 0, where W = 0, the multipliers are NaN and the orbit is classified 'undefined'."""
    mu, m = period_two_multipliers(np.zeros(3), 1e-6, spec)
    assert np.all(np.isnan(mu)) and np.all(np.isnan(m))
    assert classify_multipliers(mu)["status"] == "undefined"


def test_classify_multipliers():
    """Sets of multipliers are classified by kind of instability, and as undefined near the unit circle."""
    opts = StabilityOptions()
    stable = np.array([0.5, 0.9 + 0.1j, 0.9 - 0.1j, 0.2, 0.1, 0.3])
    assert classify_multipliers(stable, opts)["unstable_type"] == "none"
    real = stable.copy()
    real[0] = 1.5
    q = classify_multipliers(real, opts)
    assert (q["unstable_type"], q["unstable_strict"], q["status"]) == ("real", 1, "unstable")
    cplx = stable.copy()
    cplx[1:3] = [1.1 + 0.2j, 1.1 - 0.2j]
    assert classify_multipliers(cplx, opts)["unstable_type"] == "complex_pair"
    mixed = cplx.copy()
    mixed[0] = 2.0
    assert classify_multipliers(mixed, opts)["unstable_type"] == "mixed"
    sensitive = stable.copy()
    sensitive[0] = 1.0 + 1e-5          # between the strict (1e-6) and loose (1e-4) tolerances
    q = classify_multipliers(sensitive, opts)
    assert q["tolerance_sensitive"] and q["unstable_type"] == "undefined" and q["status"] == "undefined"


def test_corner_classes_and_seed_asymptotics(problem):
    """There are four admissible corners up to sign, and the error of the asymptotic formula is of second order."""
    classes = corner_classes(problem.a)
    assert [c.label for c in classes] == ["s1", "s2", "s3", "s4"]
    assert [c.sign_text for c in classes] == ["+++", "++-", "+-+", "+--"]
    assert all(c.status == "admissible" for c in classes)
    seeds = corner_seeds(problem, classes[0])
    assert seeds.converged
    ratios = np.asarray(seeds.asymptotic_error)[:-1] / np.asarray(seeds.asymptotic_error)[1:]
    assert np.all(np.abs(ratios - 4.0) < 0.05)
    # regression value: asymptotic error at kappa = 4e-4
    assert abs(seeds.asymptotic_error[0] - 9.05967493042493e-09) < 1e-15


def test_fixed_parameter_solvers_agree(spec, orbit_x):
    """Least squares and Newton's method give the same orbit at a fixed parameter."""
    x, h = orbit_x
    c = spec.epsilon / h
    guess = x + 1e-4
    lsq = solve_reduced_least_squares(guess, c, spec.a)
    newton = solve_reduced_newton(guess, c, spec.a)
    assert lsq.converged and newton.converged
    assert np.max(np.abs(np.asarray(lsq.x) - canonicalize(x))) < 1e-12
    assert np.max(np.abs(np.asarray(newton.x) - x)) < 1e-12


def test_tangent_and_corrector(problem):
    """The tangent is a unit null vector of the extended Jacobian, and the corrector returns to the branch."""
    classes = corner_classes(problem.a)
    kappa = 0.01
    x0 = corner_asymptotic(classes[3].sign, problem.c_from_kappa(kappa), problem.a)
    x = np.asarray(solve_reduced_least_squares(x0, problem.c_from_kappa(kappa), problem.a).x)
    y = scaled_y(x, kappa)
    t = tangent_at(y, problem)
    _, jx, jk = reduced_residual(x, problem.c_from_kappa(kappa), problem.a, jacobian=True,
                                 dc=0.5 * problem.lambda_max)
    j = np.c_[jx * 0.5, jk]
    assert abs(np.linalg.norm(t) - 1) < 1e-14 and np.max(np.abs(j @ t)) < 1e-12
    y_new, ok, iterations, _ = palc_correct(y + 0.01 * t, t, problem)
    assert ok and iterations <= 4
    xn, kn = physical_y(y_new)
    assert np.max(np.abs(reduced_residual(xn, problem.c_from_kappa(kn), problem.a))) < 2e-11


def test_s4_reaches_origin_and_crosses_unit_circle(problem):
    """The s4 branch ends at h_* and has one stability change, a complex pair at the recorded h_c."""
    result = continue_from_corners(problem, CornerContinuationOptions(corners=("s4",)))
    s4 = result.paths["s4"]
    assert s4.path.reasons == ("kappa_min", "origin_threshold")
    assert s4.endpoint == "threshold" and s4.rho[-1] == 1.0
    assert not s4.analysis.accepted_folds
    changes = [c for c in s4.analysis.stability_changes if c.refined]
    assert len(changes) == 1 and changes[0].kind == "complex_pair"
    assert abs(changes[0].h - 5.52222459685552e-07) < 1e-15
    assert s4.analysis.gates["reduced_pass"] and s4.analysis.gates["full_pass"]
    assert s4.path.near_unit_fallbacks == ()
    with pytest.raises(TypeError):
        s4.analysis.gates["reduced_pass"] = False          # read-only mapping
    assert s4.order.dtype.kind == "i" and s4.sheet.dtype.kind == "i"
    with pytest.raises(TypeError):
        result.paths["s1"] = None


def test_s2_fold_matches_printed_value(problem):
    """The s2 branch has one fold, at the printed rho, with the sheets and markers on either side of it."""
    result = continue_from_corners(problem, CornerContinuationOptions(corners=("s2",), refine_crossings=False))
    s2 = result.paths["s2"]
    folds = s2.analysis.accepted_folds
    assert len(folds) == 1 and rounds_to(folds[0].rho, "13.35115")
    assert s2.markers[0] == (0, "full_corner") and s2.markers[-1][1] == "unresolved"
    assert s2.markers[1] == (s2.fold_index, "fold")
    assert np.all(s2.sheet[:s2.fold_index + 1] == 1) and np.all(s2.sheet[s2.fold_index + 1:] == 2)
    # refinement from the guess node is reproducible
    xf, kf, ok, _ = refine_fold(problem, folds[0].x_guess, folds[0].kappa_guess, FoldOptions())
    assert ok and abs(1 / kf - folds[0].rho) < 1e-12
    # the unstable-count change at the fold is recorded, not refined as a unit-circle crossing
    changes = s2.analysis.stability_changes
    assert changes and all(not c.refined and "fold" in c.reason for c in changes)


def test_default_step_control_stalls_after_s1_fold(problem):
    """The default curvature rule stalls just past the fold of s1 (rho ~ 2.18839, Section 6.4.2).

    With a lower bound on the step size the continuation goes on to its end.
    """
    seeds = corner_seeds(problem, corner_classes(problem.a)[0])
    stalled = continue_seed(problem, np.array(seeds.x[-1]), 1e-4, PalcOptions())
    assert stalled.size == 5002 and stalled.reasons == ("kappa_min", "max_steps")
    assert abs(np.min(1 / np.asarray(stalled.kappa)) - 2.1883978414130585) < 1e-12
    floored = continue_seed(problem, np.array(seeds.x[-1]), 1e-4, PalcOptions(curvature_ds_floor=1e-3))
    assert floored.reasons == ("kappa_min", "kappa_min")
    assert np.array_equal(floored.y[:43], stalled.y[:43])


def test_analyze_path_gates(problem):
    """The residual on a short path is below its bound, and every node has a stability label."""
    seeds = corner_seeds(problem, corner_classes(problem.a)[2])
    path = continue_seed(problem, np.array(seeds.x[-1]), 1e-4, PalcOptions(max_steps=40))
    analysis = analyze_path(problem, path, refine_crossings=False)
    assert analysis.gates["max_reduced_residual"] < 2e-10
    assert len(analysis.unstable_type) == path.size == len(analysis.status)


def test_match_multipliers_recovers_permutation():
    """Multipliers of neighbouring nodes are matched across a permutation, and NaN rows stay NaN."""
    a = np.array([0.1, 0.5 + 0.2j, 0.5 - 0.2j, 0.9, 1.2, 0.3])
    b = a + 1e-3
    perm = np.array([3, 0, 5, 1, 4, 2])
    matched = match_multipliers(np.vstack([a, b[perm], np.full(6, np.nan)]))
    first = matched[0]
    assert np.allclose(matched[1], first + 1e-3)
    assert np.all(np.isnan(matched[2]))


def test_status_runs_and_alignment():
    """Runs of equal status overlap where they join, and x is replaced by -x where that is closer to its neighbour."""
    status = ["unstable", "unstable", "attracting", "attracting", "undefined"]
    assert status_runs(status) == [("unstable", 0, 2), ("attracting", 1, 4), ("undefined", 3, 4)]
    x = np.array([[0.1, 0.2, 0.3], [-0.1, -0.21, -0.3], [-0.1, -0.22, -0.3]])
    aligned = align_representatives(x)
    assert np.allclose(aligned[1], -x[1]) and np.allclose(aligned[2], -x[2])


def test_primary_orbits_and_crossing(spec):
    """The leading multipliers at two panel learning rates of Figure 4 match regression values; h_c has its printed value."""
    orbits = primary_orbits((5.4946134739e-7, 5.579260172307548e-7), spec)
    assert rounds_to(orbits.leading_modulus[0], "0.9991767")
    assert rounds_to(orbits.leading_modulus[1], "1.0016684")
    assert np.max(orbits.exchange_residual) < 2e-14
    assert orbits.solve_converged == (True, True)
    crossing = primary_crossing(spec)
    assert crossing.converged and crossing.failed_evaluations == 0
    assert rounds_to(crossing.h_c, "5.5222246e-7")
    assert abs(crossing.h_c - 5.52222459685552e-07) < 1e-17
    assert abs(leading_modulus(crossing.h_c, spec) - 1.0) < 1e-12


def test_leading_modulus_requires_convergence(spec):
    """A failed orbit solve, and a bracket without a sign change, are reported."""
    ev = evaluate_leading_modulus(5.5e-7, spec, (5.0, 5.0, 5.0))
    assert not ev.converged
    with pytest.raises(RmspropError, match="OrbitNotConverged"):
        leading_modulus(5.5e-7, spec, (5.0, 5.0, 5.0))
    with pytest.raises(RmspropError, match="NoBracket"):
        primary_crossing(spec, PrimaryCrossingOptions(bracket=(5.494, 5.5)))


def test_refine_unit_crossing_failure_paths(problem, spec):
    """The refinement finds h_c from a bracket, and says why it failed without a sign change or a converged solve."""
    orbits = primary_orbits((5.4946134739e-7, 5.579260172307548e-7), spec)
    rho = [h / problem.h_star for h in orbits.h]
    found = refine_unit_crossing(problem, orbits.x[0], rho[0], orbits.x[1], rho[1])
    assert found.refined and abs(found.rho * problem.h_star - 5.52222459685552e-07) < 1e-15
    no_change = refine_unit_crossing(problem, orbits.x[0], rho[0], orbits.x[0], rho[0] * 0.999)
    assert not no_change.refined and "no sign change" in no_change.reason
    starved = CrossingOptions(corrector=SeedOptions(max_nfev=1))
    failed = refine_unit_crossing(problem, orbits.x[0] + 0.05, rho[0], orbits.x[1] + 0.05, rho[1], starved)
    assert not failed.refined and "correction failed" in failed.reason


def test_stability_change_between_nonzero_counts_is_not_refined(problem):
    """A change from two to one unstable multipliers is recorded but not refined."""
    seeds = corner_seeds(problem, corner_classes(problem.a)[3])
    path = continue_seed(problem, np.array(seeds.x[-1]), 1e-4, PalcOptions(max_steps=5))
    analysis = analyze_path(problem, path, refine_crossings=False)
    rows = [evaluate_orbit(analysis.x[i], analysis.h[i], problem.spec) for i in range(2)]
    cls = [dict(unstable_type="real")] * 2
    change = continuation_module._stability_change(problem, rows, path, cls, np.array([2.0, 1.0]),
                                                   np.array([1.0, 1.0]), 0, 1, CrossingOptions(),
                                                   StabilityOptions(), True)
    assert not change.refined and "nonzero" in change.reason


def test_near_unit_fallback_is_recorded_and_narrow(problem, monkeypatch):
    """Only a LinAlgError in the step control is caught and recorded; a TypeError is passed on."""
    seeds = corner_seeds(problem, corner_classes(problem.a)[3])

    def raising(*args, **kwargs):
        """Raise LinAlgError in place of computing multipliers."""
        raise np.linalg.LinAlgError("forced")

    monkeypatch.setattr(continuation_module, "period_two_multipliers", raising)
    path = continue_seed(problem, np.array(seeds.x[-1]), 1e-4, PalcOptions(max_steps=3))
    assert len(path.near_unit_fallbacks) > 0

    def buggy(*args, **kwargs):
        """Raise TypeError in place of computing multipliers."""
        raise TypeError("programming error")

    monkeypatch.setattr(continuation_module, "period_two_multipliers", buggy)
    with pytest.raises(TypeError):
        continue_seed(problem, np.array(seeds.x[-1]), 1e-4, PalcOptions(max_steps=3))


def test_seed_acceptance_rule():
    """``accept_equal`` decides whether a cost equal to the bound is accepted."""
    assert SeedOptions(max_cost=1e-18).accepts(1e-18)
    assert not SeedOptions(max_cost=1e-18, accept_equal=False).accepts(1e-18)
    assert not PalcOptions().landing.accept_equal          # the default landing uses cost < 1e-18


def test_options_validation():
    """Each options class of the period-two library rejects an invalid value."""
    with pytest.raises(RmspropError, match="BadPalcOptions"):
        PalcOptions(ds0=0.1, ds_max=0.05)
    with pytest.raises(RmspropError, match="BadPalcOptions"):
        PalcOptions(max_steps=0)
    with pytest.raises(RmspropError, match="BadFoldOptions"):
        FoldOptions(max_det=-1.0)
    with pytest.raises(RmspropError, match="BadCrossingOptions"):
        CrossingOptions(max_iter=0)
    with pytest.raises(RmspropError, match="BadSeedOptions"):
        SeedOptions(max_nfev=0)
    with pytest.raises(RmspropError, match="BadTolerances"):
        StabilityOptions(real_imag_tol=0.0)
    with pytest.raises(RmspropError, match="BadX0"):
        PrimaryOrbitOptions(x0=(0.1, 0.2))
    with pytest.raises(RmspropError, match="BadCorners"):
        CornerContinuationOptions(corners=("s5",))
    with pytest.raises(RmspropError, match="BadTolerances"):
        StabilityOptions(strict_tol=1e-3, loose_tol=1e-4)
