"""rbdl-compatible algorithm entry points backed by the numba kernels."""

import numpy as np

from . import _kernels
from .model import Model, SpatialTransform

_EMPTY_FEXT = np.zeros((1, 6))


def _vec(x, size, name):
    arr = np.ascontiguousarray(x, dtype=np.float64).reshape(-1)
    if arr.shape[0] != size:
        raise ValueError(f"{name} must have length {size}, got {arr.shape[0]}")
    return arr


def InverseDynamics(model, q, qdot, qddot, tau, f_ext=None):
    """tau = ID(q, qdot, qddot) via RNEA; writes into tau in place.

    f_ext: optional (n_bodies+1, 6) array of external [moment; force] spatial
    vectors in base coordinates, one row per body id (row 0 = root, ignored).
    """
    lam, is_rev, S, XT_E, XT_r, I6, virt = model.flat()
    n = lam.shape[0] - 1
    qv = _vec(q, n, "q")
    qdv = _vec(qdot, n, "qdot")
    qddv = _vec(qddot, n, "qddot")
    if f_ext is None:
        fext, has_fext = _EMPTY_FEXT, False
    else:
        fext = np.ascontiguousarray(f_ext, dtype=np.float64)
        if fext.ndim != 2 or fext.shape[1] != 6 or fext.shape[0] < n + 1:
            raise ValueError(
                f"f_ext must have shape (>= {n + 1}, 6), got {fext.shape}")
        has_fext = True
    out = np.empty(n)
    _kernels.rnea(lam, is_rev, S, XT_E, XT_r, I6, virt,
                  np.ascontiguousarray(model.gravity, dtype=np.float64),
                  qv, qdv, qddv, fext, has_fext, out)
    tau[:] = out


def NonlinearEffects(model, q, qdot, tau):
    """Coriolis, centrifugal and gravity torques; writes into tau in place."""
    lam, is_rev, S, XT_E, XT_r, I6, virt = model.flat()
    n = lam.shape[0] - 1
    qv = _vec(q, n, "q")
    qdv = _vec(qdot, n, "qdot")
    out = np.empty(n)
    _kernels.rnea(lam, is_rev, S, XT_E, XT_r, I6, virt,
                  np.ascontiguousarray(model.gravity, dtype=np.float64),
                  qv, qdv, np.zeros(n), _EMPTY_FEXT, False, out)
    tau[:] = out


def CompositeRigidBodyAlgorithm(model, q, H, update_kinematics=True):
    """Joint-space inertia matrix; writes into H in place."""
    lam, is_rev, S, XT_E, XT_r, I6, virt = model.flat()
    n = lam.shape[0] - 1
    qv = _vec(q, n, "q")
    if H.shape != (n, n):
        raise ValueError(f"H must have shape ({n}, {n}), got {H.shape}")
    out = np.empty((n, n))
    _kernels.crba(lam, is_rev, S, XT_E, XT_r, I6, qv, out)
    H[:, :] = out


def UpdateKinematics(model, q, qdot, qddot):
    """Computes body kinematics; results readable as model.X_base[i].E/.r,
    model.v[i] and model.a[i] (spatial vectors in body coordinates)."""
    lam, is_rev, S, XT_E, XT_r, I6, virt = model.flat()
    n = lam.shape[0] - 1
    qv = _vec(q, n, "q")
    qdv = _vec(qdot, n, "qdot")
    qddv = _vec(qddot, n, "qddot")
    # Reuse output arrays and the SpatialTransform views wrapping them:
    # the kernel overwrites them in place, so model.X_base[i].E/.r and
    # model.v[i] always reflect the latest call without per-call allocation.
    ws = getattr(model, "_kin_ws", None)
    if ws is None or ws[0].shape[0] != n + 1:
        Xb_E = np.empty((n + 1, 3, 3))
        Xb_r = np.empty((n + 1, 3))
        v = np.empty((n + 1, 6))
        a = np.empty((n + 1, 6))
        x_base = []
        for i in range(n + 1):
            st = SpatialTransform.__new__(SpatialTransform)
            st._E = Xb_E[i]
            st._r = Xb_r[i]
            x_base.append(st)
        ws = (Xb_E, Xb_r, v, a, x_base)
        model._kin_ws = ws
    Xb_E, Xb_r, v, a, x_base = ws
    _kernels.update_kinematics(lam, is_rev, S, XT_E, XT_r, qv, qdv, qddv,
                               Xb_E, Xb_r, v, a)
    model.X_base = x_base
    model.v = v
    model.a = a
