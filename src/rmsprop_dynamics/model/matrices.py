"""Separately specified Hessians of the parameter survey (Section 8).

None of these matrices is A_sym. Each keeps its own identity:

* the Euler-angle orientation family A(theta) of Figure 9,
* the two-dimensional matrix A_2 of Figure 11,
* the four- and five-dimensional block extensions A_d(eta) of Figure 12
  (which contain the rounded A_sym as their leading 3x3 block).

Every constructor repeats the legacy operation order exactly, because the
figures are reproduced bit for bit and one ulp in a matrix entry changes a
chaotic orbit completely.

Conventions
-----------
Euler angles are integers in degrees; Q = R_z(theta_z) R_y(theta_y) R_x(theta_x)
(ZYX convention); A = Q diag(lambda) Q^T.

Arithmetic
----------
binary64 with Python floats; ``math.sin``/``math.cos``/``math.acos`` call the
platform libm. The legacy C++ (Apple clang -O3) evaluated each sin/cos pair
with ``__sincos_stret``. On the six-degree Euler grid and at theta = 0.84975
that routine and separate ``sin``/``cos`` agree bit for bit (checked in
tests/test_survey.py on macOS); at some other angles (for example +-26 and
+-27 degrees) they differ by one ulp.

Not claimed
-----------
Floating-point construction only.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..errors import require

EULER_SPECTRUM = (0.5, 0.8, 1.18)
A2_THETA = 0.84975


def euler_orientation_matrix(theta_x_deg, theta_y_deg, theta_z_deg, spectrum=EULER_SPECTRUM):
    """Hessian A = Q diag(spectrum) Q^T of the Euler-angle survey (Figure 9).

    Equations
    ---------
        r  = acos(-1)/180
        sx = sin(theta_x r), cx = cos(theta_x r)   (likewise y, z)
        Q  = [[cz cy, cz sy sx - sz cx, cz sy cx + sz sx],
              [sz cy, sz sy sx + cz cx, sz sy cx - cz sx],
              [-sy,   cy sx,            cy cx          ]]
        A_ij = ((0 + (Q_i0 l_0) Q_j0) + (Q_i1 l_1) Q_j1) + (Q_i2 l_2) Q_j2

    Inputs
    ------
    theta_x_deg, theta_y_deg, theta_z_deg : int
        Euler angles in degrees (the legacy code passed C ``int``).
    spectrum : 3-tuple of float
        Eigenvalues (0.5, 0.8, 1.18).

    Outputs
    -------
    (3,3) float64 array (symmetric up to rounding; the legacy matrix is not
    symmetrized and neither is this one).

    Conventions
    -----------
    ZYX: Q = R_z R_y R_x. Products such as ``cz*sy*sx`` are evaluated left to
    right, ``(cz*sy)*sx``.

    Arithmetic
    ----------
    binary64, no FMA (the legacy build used -ffp-contract=off).

    Not claimed
    -----------
    Floating-point construction only.

    Legacy source
    -------------
    a_current_draft_paper/reports/euler_norm_2026-09-11/euler_sweep.cpp:matrix
    (unchanged from reports/advisor_revision_2026-09-05/euler_sweep.cpp).
    """
    require(all(float(v) == int(v) for v in (theta_x_deg, theta_y_deg, theta_z_deg)),
            "rmsprop_dynamics:matrices:NonIntegerAngle", "Euler angles must be integers (degrees)")
    require(len(spectrum) == 3, "rmsprop_dynamics:matrices:WrongSpectrum", "spectrum must have 3 entries")
    r = math.acos(-1.0) / 180
    x, y, z = float(int(theta_x_deg)), float(int(theta_y_deg)), float(int(theta_z_deg))
    sx, cx = math.sin(x * r), math.cos(x * r)
    sy, cy = math.sin(y * r), math.cos(y * r)
    sz, cz = math.sin(z * r), math.cos(z * r)
    q = ((cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
         (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
         (-sy, cy * sx, cy * cx))
    lam = tuple(float(v) for v in spectrum)
    a = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            s = 0.0
            for k in range(3):
                s += q[i][k] * lam[k] * q[j][k]
            a[i, j] = s
    return a


@dataclass(frozen=True)
class EulerGrid:
    """Uniform integer Euler-angle grid of Figure 9 and its index map.

    Fields (defaults = the legacy six-degree grid, 111,600 triples)
    ------
    step_deg        grid spacing in degrees (6)
    x_start, nx     theta_x = x_start + step k_x, k_x = 0..nx-1 (-180, 60)
    y_start, ny     theta_y = y_start + step k_y, k_y = 0..ny-1 (-90, 31)
    z_start, nz     theta_z = z_start + step k_z, k_z = 0..nz-1 (-180, 60)

    Index map (legacy main())
    -------------------------
        k   = k_x + nx (k_y + ny k_z)
        k_x = k mod nx,  k_y = (k div nx) mod ny,  k_z = k div (nx ny)

    theta_x varies fastest, then theta_y, then theta_z.
    """

    step_deg: int = 6
    x_start: int = -180
    nx: int = 60
    y_start: int = -90
    ny: int = 31
    z_start: int = -180
    nz: int = 60

    def __post_init__(self):
        for name in ("step_deg", "x_start", "nx", "y_start", "ny", "z_start", "nz"):
            require(isinstance(getattr(self, name), (int, np.integer)), "rmsprop_dynamics:matrices:BadGrid",
                    f"{name} must be an integer")
        require(self.step_deg > 0 and min(self.nx, self.ny, self.nz) > 0, "rmsprop_dynamics:matrices:BadGrid",
                "step and sizes must be positive")

    @property
    def size(self):
        """Number of angle triples nx ny nz."""
        return self.nx * self.ny * self.nz

    def angles(self, index):
        """(theta_x, theta_y, theta_z) in degrees for a flat index (legacy formula)."""
        k = int(index)
        require(0 <= k < self.size, "rmsprop_dynamics:matrices:BadIndex", f"index {k} outside 0..{self.size - 1}")
        return (self.x_start + self.step_deg * (k % self.nx),
                self.y_start + self.step_deg * ((k // self.nx) % self.ny),
                self.z_start + self.step_deg * (k // (self.nx * self.ny)))

    def all_angles(self):
        """(size, 3) int64 array of the angle triples in index order."""
        k = np.arange(self.size, dtype=np.int64)
        return np.column_stack((self.x_start + self.step_deg * (k % self.nx),
                                self.y_start + self.step_deg * ((k // self.nx) % self.ny),
                                self.z_start + self.step_deg * (k // (self.nx * self.ny))))

    def index_of(self, theta_x, theta_y, theta_z):
        """Flat index of an angle triple on the grid (inverse of ``angles``)."""
        kx, rx = divmod(int(theta_x) - self.x_start, self.step_deg)
        ky, ry = divmod(int(theta_y) - self.y_start, self.step_deg)
        kz, rz = divmod(int(theta_z) - self.z_start, self.step_deg)
        require(rx == ry == rz == 0 and 0 <= kx < self.nx and 0 <= ky < self.ny and 0 <= kz < self.nz,
                "rmsprop_dynamics:matrices:OffGrid", f"({theta_x},{theta_y},{theta_z}) is not a grid point")
        return kx + self.nx * (ky + self.ny * kz)


def euler_grid_matrices(angles, spectrum=EULER_SPECTRUM):
    """Stack ``euler_orientation_matrix`` over an angle array.

    Inputs
    ------
    angles : (n,3) integer array of (theta_x, theta_y, theta_z) in degrees
             (e.g. ``EulerGrid().all_angles()``)
    spectrum : eigenvalues (0.5, 0.8, 1.18)

    Outputs
    -------
    (n,3,3) float64, entry k = euler_orientation_matrix(*angles[k]).
    """
    angles = np.asarray(angles)
    require(angles.ndim == 2 and angles.shape[1] == 3, "rmsprop_dynamics:matrices:WrongShape",
            "angles must be (n,3)")
    out = np.empty((angles.shape[0], 3, 3))
    for k, (tx, ty, tz) in enumerate(angles.tolist()):
        out[k] = euler_orientation_matrix(tx, ty, tz, spectrum)
    return out


def a2_matrix(theta=A2_THETA, lam1=0.5, lam2=0.8, off_coefficient=-0.3):
    """The two-dimensional Hessian A_2 of Figure 11 (legacy C++ literal form).

    Equations
    ---------
        c = cos(theta), s = sin(theta)
        A_2 = [[(lam1 c) c + (lam2 s) s, (off c) s],
               [(off c) s,               (lam1 s) s + (lam2 c) c]]

    This equals Q(theta) diag(lam1, lam2) Q(theta)^T with the off-diagonal
    coefficient written as the literal -0.3 (not the binary64 value of
    0.5 - 0.8, which is -0.30000000000000004).

    Inputs
    ------
    theta : float, radians (0.84975)
    lam1, lam2 : float eigenvalues (0.5, 0.8)
    off_coefficient : float, the literal used off the diagonal (-0.3)

    Outputs
    -------
    (2,2) float64, exactly symmetric.

    Arithmetic
    ----------
    binary64, no FMA (low_dimensional_xw.cpp was built with
    -ffp-contract=off). The numpy construction Q @ diag @ Q.T used in the
    legacy audit.json gives a different, unsymmetric rounding; it is not used.

    Legacy source
    -------------
    a_current_draft_paper/reports/advisor_revision_2026-09-05/low_dimensional_xw.cpp:main
    and reports/figure14_coexistence_2026-09-12/period2.cpp:main.
    """
    c, s = math.cos(theta), math.sin(theta)
    diag0 = lam1 * c * c + lam2 * s * s
    off = off_coefficient * c * s
    diag1 = lam1 * s * s + lam2 * c * c
    return np.array([[diag0, off], [off, diag1]])


def block_extension_matrix(a3, d, eta=0.1, d4_column=(0.40, -0.70, 0.55), d4_block=(0.15,),
                           d5_columns=((0.50, -0.35, 0.60), (-0.20, 0.75, 0.45)), d5_block=(0.15, 0.12)):
    """Coupled extension A_d(eta) = [[A_3, eta B_d], [eta B_d^T, D_d]] of Figure 12.

    Equations
    ---------
        d = 4:  B_4 = b / ||b||_2,  b = (0.40, -0.70, 0.55)^T,  D_4 = [0.15]
        d = 5:  B_5 columns b_k / ||b_k||_2 with b_1 = (0.50,-0.35,0.60),
                b_2 = (-0.20,0.75,0.45);  D_5 = diag(0.15, 0.12)
        coupling entries: eta * (b_i / ||b||)

    Inputs
    ------
    a3 : (3,3) float64, the rounded A_sym (the leading block)
    d : 4 or 5
    eta : coupling strength (0.1)
    d4_column, d4_block, d5_columns, d5_block : legacy literals

    Outputs
    -------
    (d,d) float64 symmetric matrix.

    Arithmetic
    ----------
    ||b||_2 = sqrt((b_0 b_0 + b_1 b_1) + b_2 b_2), evaluated left to right.
    The legacy script used ``np.linalg.norm``; for these vectors its value is
    identical (checked against the legacy matrices, whose hex entries are in
    reference/printed_values/fig12_d4_d5.json).

    Legacy source
    -------------
    investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_d4_d5.py:matrix
    """
    a3 = np.asarray(a3, dtype=np.float64)
    require(a3.shape == (3, 3), "rmsprop_dynamics:matrices:WrongShape", "a3 must be 3x3")
    require(d in (4, 5), "rmsprop_dynamics:matrices:BadDimension", f"d={d}; only 4 and 5 are defined")
    if d == 4:
        columns = [tuple(float(v) for v in d4_column)]
        block = np.array([[float(d4_block[0])]])
    else:
        columns = [tuple(float(v) for v in c) for c in d5_columns]
        block = np.diag([float(v) for v in d5_block])
    b = np.empty((3, len(columns)))
    for k, column in enumerate(columns):
        require(len(column) == 3, "rmsprop_dynamics:matrices:WrongShape", "coupling columns must have 3 entries")
        norm = math.sqrt((column[0] * column[0] + column[1] * column[1]) + column[2] * column[2])
        for i in range(3):
            b[i, k] = column[i] / norm
    a = np.zeros((d, d))
    a[:3, :3] = a3
    a[:3, 3:] = eta * b
    a[3:, :3] = eta * b.T
    a[3:, 3:] = block
    return a


def stability_threshold(a, epsilon=1e-7):
    """Matrix-specific threshold h_* = 2 eps / lambda_max(A).

    Inputs
    ------
    a : (d,d) symmetric float64; epsilon : 1e-7

    Outputs
    -------
    float. lambda_max comes from ``numpy.linalg.eigvalsh`` (LAPACK), as in
    plot_asym_d4_d5.py; the value is the legacy one on this platform but is
    not claimed to be correctly rounded.
    """
    return 2 * epsilon / np.linalg.eigvalsh(np.asarray(a, dtype=np.float64))[-1]
