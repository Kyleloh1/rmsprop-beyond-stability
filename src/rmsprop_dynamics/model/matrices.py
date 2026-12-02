"""The other Hessians of the parameter survey (Section 8); none of them is A.

They are the Euler-angle family A(theta) of Figure 9, the 2x2 matrix A_2 of Figure 11, and
the block extensions A_d(eta) of Figure 12, whose leading 3x3 block is the rounded A.
Each constructor fixes the order of its operations, because one ulp in an entry changes a
chaotic orbit completely. Binary64 without FMA. The matrices behind Figure 9 used the macOS
``__sincos_stret`` for each sin/cos pair; on the six-degree Euler grid and at theta = 0.84975 it
agrees bit for bit with separate ``math.sin``/``math.cos`` (tests/test_survey.py, macOS), but at
some other angles, for example +-26 and +-27 degrees, they differ by one ulp.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..errors import require

EULER_SPECTRUM = (0.5, 0.8, 1.18)
A2_THETA = 0.84975


def euler_orientation_matrix(theta_x_deg, theta_y_deg, theta_z_deg, spectrum=EULER_SPECTRUM):
    """Return the (3, 3) Hessian A = Q diag(spectrum) Q^T of Figure 9 for Euler angles in integer degrees.

    With r = acos(-1)/180, sx = sin(theta_x r), cx = cos(theta_x r) and likewise for y and z,
        Q = [[cz cy, cz sy sx - sz cx, cz sy cx + sz sx],
             [sz cy, sz sy sx + cz cx, sz sy cx - cz sx],
             [-sy,   cy sx,            cy cx          ]]      (Q = R_z R_y R_x),
        A_ij = ((0 + (Q_i0 l_0) Q_j0) + (Q_i1 l_1) Q_j1) + (Q_i2 l_2) Q_j2,
    where l = spectrum and products are evaluated left to right. As in Figure 9, A is not symmetrized.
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
    """The uniform grid of integer Euler angles of Figure 9, with a single index for its points.

    The defaults give the six-degree grid of 111,600 triples. theta_x = x_start + step_deg k_x
    for k_x = 0..nx-1, and likewise for y and z. Point (k_x, k_y, k_z) has the index
    k = k_x + nx (k_y + ny k_z), so theta_x varies fastest and theta_z slowest.
    """

    step_deg: int = 6
    x_start: int = -180
    nx: int = 60
    y_start: int = -90
    ny: int = 31
    z_start: int = -180
    nz: int = 60

    def __post_init__(self):
        """Check that all fields are integers and that the step and the sizes are positive."""
        for name in ("step_deg", "x_start", "nx", "y_start", "ny", "z_start", "nz"):
            require(isinstance(getattr(self, name), (int, np.integer)), "rmsprop_dynamics:matrices:BadGrid",
                    f"{name} must be an integer")
        require(self.step_deg > 0 and min(self.nx, self.ny, self.nz) > 0, "rmsprop_dynamics:matrices:BadGrid",
                "step and sizes must be positive")

    @property
    def size(self):
        """Number of grid points, nx ny nz."""
        return self.nx * self.ny * self.nz

    def angles(self, index):
        """Return the angles (theta_x, theta_y, theta_z) in degrees of the grid point with index ``index``."""
        k = int(index)
        require(0 <= k < self.size, "rmsprop_dynamics:matrices:BadIndex", f"index {k} outside 0..{self.size - 1}")
        return (self.x_start + self.step_deg * (k % self.nx),
                self.y_start + self.step_deg * ((k // self.nx) % self.ny),
                self.z_start + self.step_deg * (k // (self.nx * self.ny)))

    def all_angles(self):
        """Return the angle triples of all grid points, in degrees and in index order, as a (size, 3) int64 array."""
        k = np.arange(self.size, dtype=np.int64)
        return np.column_stack((self.x_start + self.step_deg * (k % self.nx),
                                self.y_start + self.step_deg * ((k // self.nx) % self.ny),
                                self.z_start + self.step_deg * (k // (self.nx * self.ny))))

    def index_of(self, theta_x, theta_y, theta_z):
        """Return the index of the grid point with the given angles in degrees; the inverse of ``angles``.

        Angles that are not on the grid raise ``RmspropError``.
        """
        kx, rx = divmod(int(theta_x) - self.x_start, self.step_deg)
        ky, ry = divmod(int(theta_y) - self.y_start, self.step_deg)
        kz, rz = divmod(int(theta_z) - self.z_start, self.step_deg)
        require(rx == ry == rz == 0 and 0 <= kx < self.nx and 0 <= ky < self.ny and 0 <= kz < self.nz,
                "rmsprop_dynamics:matrices:OffGrid", f"({theta_x},{theta_y},{theta_z}) is not a grid point")
        return kx + self.nx * (ky + self.ny * kz)


def euler_grid_matrices(angles, spectrum=EULER_SPECTRUM):
    """Return the Hessians ``euler_orientation_matrix`` of n angle triples, as an (n, 3, 3) array.

    ``angles`` is an (n, 3) array of integer degrees.
    """
    angles = np.asarray(angles)
    require(angles.ndim == 2 and angles.shape[1] == 3, "rmsprop_dynamics:matrices:WrongShape",
            "angles must be (n,3)")
    out = np.empty((angles.shape[0], 3, 3))
    for k, (tx, ty, tz) in enumerate(angles.tolist()):
        out[k] = euler_orientation_matrix(tx, ty, tz, spectrum)
    return out


def a2_matrix(theta=A2_THETA, lam1=0.5, lam2=0.8, off_coefficient=-0.3):
    """Return the 2x2 Hessian A_2 of Figure 11, evaluated in the form used for the figure.

    With c = cos(theta), s = sin(theta),
        A_2 = [[(lam1 c) c + (lam2 s) s, (off c) s], [(off c) s, (lam1 s) s + (lam2 c) c]].
    This is Q(theta) diag(lam1, lam2) Q(theta)^T with the off-diagonal coefficient ``off`` written as
    the literal -0.3, not the binary64 value -0.30000000000000004 of 0.5 - 0.8. The result is
    exactly symmetric; Q @ diag @ Q.T would round differently and is not used.
    """
    c, s = math.cos(theta), math.sin(theta)
    diag0 = lam1 * c * c + lam2 * s * s
    off = off_coefficient * c * s
    diag1 = lam1 * s * s + lam2 * c * c
    return np.array([[diag0, off], [off, diag1]])


def block_extension_matrix(a3, d, eta=0.1, d4_column=(0.40, -0.70, 0.55), d4_block=(0.15,),
                           d5_columns=((0.50, -0.35, 0.60), (-0.20, 0.75, 0.45)), d5_block=(0.15, 0.12)):
    """Return the d x d Hessian A_d(eta) = [[A_3, eta B_d], [eta B_d^T, D_d]] of Figure 12, d = 4 or 5.

    ``a3`` is the (3, 3) leading block A_3 and ``eta`` the coupling strength.
    For d = 4, B_4 = b/||b||_2 with b = (0.40, -0.70, 0.55)^T and D_4 = [0.15]. For d = 5 the
    columns of B_5 are b_k/||b_k||_2 with b_1 = (0.50, -0.35, 0.60), b_2 = (-0.20, 0.75, 0.45),
    and D_5 = diag(0.15, 0.12). The norm is sqrt((b_0 b_0 + b_1 b_1) + b_2 b_2), which equals
    ``np.linalg.norm`` for these vectors (checked against the hex entries in
    reference/printed_values/fig12_d4_d5.json).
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
    """Return the learning rate h_* = 2 eps/lambda_max(A) beyond which the origin loses linear stability.

    lambda_max comes from ``numpy.linalg.eigvalsh``, as in the figure, and is not
    claimed to be correctly rounded.
    """
    return 2 * epsilon / np.linalg.eigvalsh(np.asarray(a, dtype=np.float64))[-1]
