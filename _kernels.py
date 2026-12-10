"""Numba kernels: RNEA, CRBA and forward kinematics on flattened model arrays.

The math replicates RBDL's conventions exactly (see rbdl's
SpatialAlgebraOperators.h, Joint.cc, Dynamics.cc, Kinematics.cc):

- spatial vectors are ordered [angular(3); linear(3)]
- a SpatialTransform {E, r} maps base->local motion:
      apply(v)          = [E*w;  E*(v - r x w)]
      applyTranspose(f) = [E^T*n + r x (E^T*f);  E^T*f]
      applyAdjoint(f)   = [E*(n - r x f);  E*f]
      X1 * X2           = {E1*E2,  r2 + E2^T*r1}
- spatial rigid-body inertia at the body origin:
      [[I_C + m*cx*cx^T,  m*cx], [m*cx^T,  m*1]]   (cx = skew(com))

Flattened model arrays (n = num bodies incl. root at index 0):
    lam    (n,)  int64   parent body index (lam[0] = 0)
    is_rev (n,)  int8    1 = revolute, 0 = prismatic (entry 0 unused)
    S      (n,6) float64 joint motion subspace axis (entry 0 unused)
    XT_E   (n,3,3), XT_r (n,3)  fixed joint-frame transform X_T
    I6     (n,6,6)  spatial inertia per body (zeros for root/virtual)
    virt   (n,)  int8   1 = virtual body (f_i forced to zero, as in RBDL)

Joint i drives body i and uses q[i-1] (single-DoF joints only, so
q_index == body_id - 1, matching RBDL's sequential assignment).
"""

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def _jcalc(is_rev, S, XT_E, XT_r, qi, XL_E, XL_r):
    """X_lambda = X_J * X_T for one 1-DoF joint (writes XL_E, XL_r)."""
    if is_rev == 1:
        ax, ay, az = S[0], S[1], S[2]
        c = np.cos(qi)
        s = np.sin(qi)
        d = 1.0 - c
        # E_J = Xrot(qi, axis).E  (RBDL row-major listing)
        e00 = ax * ax * d + c
        e01 = ay * ax * d + az * s
        e02 = ax * az * d - ay * s
        e10 = ax * ay * d - az * s
        e11 = ay * ay * d + c
        e12 = ay * az * d + ax * s
        e20 = ax * az * d + ay * s
        e21 = ay * az * d - ax * s
        e22 = az * az * d + c
        # X_J * X_T with r_J = 0:  E = E_J @ XT_E,  r = XT_r
        for j in range(3):
            XL_E[0, j] = e00 * XT_E[0, j] + e01 * XT_E[1, j] + e02 * XT_E[2, j]
            XL_E[1, j] = e10 * XT_E[0, j] + e11 * XT_E[1, j] + e12 * XT_E[2, j]
            XL_E[2, j] = e20 * XT_E[0, j] + e21 * XT_E[1, j] + e22 * XT_E[2, j]
            XL_r[j] = XT_r[j]
    else:
        # prismatic: X_J = Xtrans(qi*axis):  E = XT_E,  r = XT_r + XT_E^T @ (qi*axis_t)
        tx = qi * S[3]
        ty = qi * S[4]
        tz = qi * S[5]
        for j in range(3):
            XL_E[0, j] = XT_E[0, j]
            XL_E[1, j] = XT_E[1, j]
            XL_E[2, j] = XT_E[2, j]
            XL_r[j] = XT_r[j] + XT_E[0, j] * tx + XT_E[1, j] * ty + XT_E[2, j] * tz


@njit(cache=True, inline="always")
def _x_apply(E, r, vin, out):
    """out = X * v  (motion): [E*w; E*(v - r x w)]. out must not alias vin."""
    w0, w1, w2 = vin[0], vin[1], vin[2]
    u0 = vin[3] - r[1] * w2 + r[2] * w1
    u1 = vin[4] - r[2] * w0 + r[0] * w2
    u2 = vin[5] - r[0] * w1 + r[1] * w0
    out[0] = E[0, 0] * w0 + E[0, 1] * w1 + E[0, 2] * w2
    out[1] = E[1, 0] * w0 + E[1, 1] * w1 + E[1, 2] * w2
    out[2] = E[2, 0] * w0 + E[2, 1] * w1 + E[2, 2] * w2
    out[3] = E[0, 0] * u0 + E[0, 1] * u1 + E[0, 2] * u2
    out[4] = E[1, 0] * u0 + E[1, 1] * u1 + E[1, 2] * u2
    out[5] = E[2, 0] * u0 + E[2, 1] * u1 + E[2, 2] * u2


@njit(cache=True, inline="always")
def _x_applyT_force(E, r, fin, out):
    """out = X^T * f  (force): [E^T*n + r x (E^T*f); E^T*f]. out must not alias fin."""
    g0 = E[0, 0] * fin[3] + E[1, 0] * fin[4] + E[2, 0] * fin[5]
    g1 = E[0, 1] * fin[3] + E[1, 1] * fin[4] + E[2, 1] * fin[5]
    g2 = E[0, 2] * fin[3] + E[1, 2] * fin[4] + E[2, 2] * fin[5]
    out[0] = E[0, 0] * fin[0] + E[1, 0] * fin[1] + E[2, 0] * fin[2] - r[2] * g1 + r[1] * g2
    out[1] = E[0, 1] * fin[0] + E[1, 1] * fin[1] + E[2, 1] * fin[2] + r[2] * g0 - r[0] * g2
    out[2] = E[0, 2] * fin[0] + E[1, 2] * fin[1] + E[2, 2] * fin[2] - r[1] * g0 + r[0] * g1
    out[3] = g0
    out[4] = g1
    out[5] = g2


@njit(cache=True, inline="always")
def _x_apply_adjoint(E, r, fin, out):
    """out = X^* f: [E*(n - r x f); E*f] (RBDL toMatrixAdjoint * f)."""
    n0 = fin[0] - r[1] * fin[5] + r[2] * fin[4]
    n1 = fin[1] - r[2] * fin[3] + r[0] * fin[5]
    n2 = fin[2] - r[0] * fin[4] + r[1] * fin[3]
    out[0] = E[0, 0] * n0 + E[0, 1] * n1 + E[0, 2] * n2
    out[1] = E[1, 0] * n0 + E[1, 1] * n1 + E[1, 2] * n2
    out[2] = E[2, 0] * n0 + E[2, 1] * n1 + E[2, 2] * n2
    out[3] = E[0, 0] * fin[3] + E[0, 1] * fin[4] + E[0, 2] * fin[5]
    out[4] = E[1, 0] * fin[3] + E[1, 1] * fin[4] + E[1, 2] * fin[5]
    out[5] = E[2, 0] * fin[3] + E[2, 1] * fin[4] + E[2, 2] * fin[5]


@njit(cache=True, inline="always")
def _x_compose_base(XL_E, XL_r, XbE_p, Xbr_p, outE, outr):
    """X_base_i = X_lambda_i * X_base_parent: E = XL_E @ XbE_p, r = Xbr_p + XbE_p^T @ XL_r."""
    for j in range(3):
        outE[0, j] = XL_E[0, 0] * XbE_p[0, j] + XL_E[0, 1] * XbE_p[1, j] + XL_E[0, 2] * XbE_p[2, j]
        outE[1, j] = XL_E[1, 0] * XbE_p[0, j] + XL_E[1, 1] * XbE_p[1, j] + XL_E[1, 2] * XbE_p[2, j]
        outE[2, j] = XL_E[2, 0] * XbE_p[0, j] + XL_E[2, 1] * XbE_p[1, j] + XL_E[2, 2] * XbE_p[2, j]
        outr[j] = Xbr_p[j] + XbE_p[0, j] * XL_r[0] + XbE_p[1, j] * XL_r[1] + XbE_p[2, j] * XL_r[2]


@njit(cache=True, inline="always")
def _crossm(v1, v2, out):
    out[0] = -v1[2] * v2[1] + v1[1] * v2[2]
    out[1] = v1[2] * v2[0] - v1[0] * v2[2]
    out[2] = -v1[1] * v2[0] + v1[0] * v2[1]
    out[3] = -v1[5] * v2[1] + v1[4] * v2[2] - v1[2] * v2[4] + v1[1] * v2[5]
    out[4] = v1[5] * v2[0] - v1[3] * v2[2] + v1[2] * v2[3] - v1[0] * v2[5]
    out[5] = -v1[4] * v2[0] + v1[3] * v2[1] - v1[1] * v2[3] + v1[0] * v2[4]


@njit(cache=True, inline="always")
def _crossf(v1, v2, out):
    out[0] = -v1[2] * v2[1] + v1[1] * v2[2] - v1[5] * v2[4] + v1[4] * v2[5]
    out[1] = v1[2] * v2[0] - v1[0] * v2[2] + v1[5] * v2[3] - v1[3] * v2[5]
    out[2] = -v1[1] * v2[0] + v1[0] * v2[1] - v1[4] * v2[3] + v1[3] * v2[4]
    out[3] = -v1[2] * v2[4] + v1[1] * v2[5]
    out[4] = v1[2] * v2[3] - v1[0] * v2[5]
    out[5] = -v1[1] * v2[3] + v1[0] * v2[4]


@njit(cache=True, inline="always")
def _mat66_vec(M, vin, out):
    for i in range(6):
        s = 0.0
        for j in range(6):
            s += M[i, j] * vin[j]
        out[i] = s


@njit(cache=True, inline="always")
def _x_to_matrix(E, r, out):
    """Motion transform as 6x6: [[E, 0], [-E*skew(r), E]]."""
    for i in range(3):
        for j in range(3):
            out[i, j] = E[i, j]
            out[i, j + 3] = 0.0
            out[i + 3, j + 3] = E[i, j]
    # B = E @ skew(r); lower-left = -B
    for i in range(3):
        b0 = E[i, 1] * r[2] - E[i, 2] * r[1]
        b1 = -E[i, 0] * r[2] + E[i, 2] * r[0]
        b2 = E[i, 0] * r[1] - E[i, 1] * r[0]
        out[i + 3, 0] = -b0
        out[i + 3, 1] = -b1
        out[i + 3, 2] = -b2


@njit(cache=True)
def rnea(lam, is_rev, S, XT_E, XT_r, I6, virt, gravity, q, qdot, qddot,
         fext, has_fext, tau):
    """InverseDynamics per RBDL Dynamics.cc; writes joint torques into tau."""
    n = lam.shape[0]
    XL_E = np.empty((n, 3, 3))
    XL_r = np.empty((n, 3))
    v = np.zeros((n, 6))
    a = np.zeros((n, 6))
    f = np.zeros((n, 6))
    vJ = np.empty(6)
    t1 = np.empty(6)
    t2 = np.empty(6)

    a[0, 3] = -gravity[0]
    a[0, 4] = -gravity[1]
    a[0, 5] = -gravity[2]

    for i in range(1, n):
        p = lam[i]
        _jcalc(is_rev[i], S[i], XT_E[i], XT_r[i], q[i - 1], XL_E[i], XL_r[i])
        for k in range(6):
            vJ[k] = S[i, k] * qdot[i - 1]
        _x_apply(XL_E[i], XL_r[i], v[p], t1)
        for k in range(6):
            v[i, k] = t1[k] + vJ[k]
        _crossm(v[i], vJ, t2)  # c_i (c_J = 0 for these joints)
        _x_apply(XL_E[i], XL_r[i], a[p], t1)
        for k in range(6):
            a[i, k] = t1[k] + t2[k] + S[i, k] * qddot[i - 1]
        if virt[i] == 0:
            _mat66_vec(I6[i], v[i], t1)
            _crossf(v[i], t1, t2)
            _mat66_vec(I6[i], a[i], t1)
            for k in range(6):
                f[i, k] = t1[k] + t2[k]

    if has_fext:
        Xb_E = np.empty((n, 3, 3))
        Xb_r = np.zeros((n, 3))
        for i in range(3):
            for j in range(3):
                Xb_E[0, i, j] = 1.0 if i == j else 0.0
        for i in range(1, n):
            p = lam[i]
            _x_compose_base(XL_E[i], XL_r[i], Xb_E[p], Xb_r[p], Xb_E[i], Xb_r[i])
            _x_apply_adjoint(Xb_E[i], Xb_r[i], fext[i], t1)
            for k in range(6):
                f[i, k] -= t1[k]

    for i in range(n - 1, 0, -1):
        s = 0.0
        for k in range(6):
            s += S[i, k] * f[i, k]
        tau[i - 1] = s
        p = lam[i]
        if p != 0:
            _x_applyT_force(XL_E[i], XL_r[i], f[i], t1)
            for k in range(6):
                f[p, k] += t1[k]


@njit(cache=True)
def crba(lam, is_rev, S, XT_E, XT_r, I6, q, H):
    """CompositeRigidBodyAlgorithm per RBDL; writes the joint-space inertia into H."""
    n = lam.shape[0]
    XL_E = np.empty((n, 3, 3))
    XL_r = np.empty((n, 3))
    for i in range(1, n):
        _jcalc(is_rev[i], S[i], XT_E[i], XT_r[i], q[i - 1], XL_E[i], XL_r[i])

    Ic = I6.copy()
    X66 = np.empty((6, 6))
    T66 = np.empty((6, 6))
    F = np.empty(6)
    Ft = np.empty(6)

    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            H[i, j] = 0.0

    for i in range(n - 1, 0, -1):
        p = lam[i]
        if p != 0:
            _x_to_matrix(XL_E[i], XL_r[i], X66)
            # Ic[p] += X66^T @ Ic[i] @ X66
            for a_ in range(6):
                for b_ in range(6):
                    s = 0.0
                    for k in range(6):
                        s += Ic[i, a_, k] * X66[k, b_]
                    T66[a_, b_] = s
            for a_ in range(6):
                for b_ in range(6):
                    s = 0.0
                    for k in range(6):
                        s += X66[k, a_] * T66[k, b_]
                    Ic[p, a_, b_] += s

        _mat66_vec(Ic[i], S[i], F)
        s = 0.0
        for k in range(6):
            s += S[i, k] * F[k]
        H[i - 1, i - 1] = s

        j = i
        while lam[j] != 0:
            _x_applyT_force(XL_E[j], XL_r[j], F, Ft)
            for k in range(6):
                F[k] = Ft[k]
            j = lam[j]
            s = 0.0
            for k in range(6):
                s += F[k] * S[j, k]
            H[i - 1, j - 1] = s
            H[j - 1, i - 1] = s


@njit(cache=True)
def update_kinematics(lam, is_rev, S, XT_E, XT_r, q, qdot, qddot,
                      Xb_E, Xb_r, v, a):
    """UpdateKinematics per RBDL Kinematics.cc (no gravity in a[0]).

    Writes base transforms Xb_E/Xb_r, spatial velocities v and accelerations a
    for all bodies (index 0 = root: identity / zero).
    """
    n = lam.shape[0]
    XL_E = np.empty((n, 3, 3))
    XL_r = np.empty((n, 3))
    vJ = np.empty(6)
    t1 = np.empty(6)
    t2 = np.empty(6)

    for i in range(3):
        for j in range(3):
            Xb_E[0, i, j] = 1.0 if i == j else 0.0
        Xb_r[0, i] = 0.0
    for k in range(6):
        v[0, k] = 0.0
        a[0, k] = 0.0

    for i in range(1, n):
        p = lam[i]
        _jcalc(is_rev[i], S[i], XT_E[i], XT_r[i], q[i - 1], XL_E[i], XL_r[i])
        _x_compose_base(XL_E[i], XL_r[i], Xb_E[p], Xb_r[p], Xb_E[i], Xb_r[i])
        for k in range(6):
            vJ[k] = S[i, k] * qdot[i - 1]
        _x_apply(XL_E[i], XL_r[i], v[p], t1)
        for k in range(6):
            v[i, k] = t1[k] + vJ[k]
        _crossm(v[i], vJ, t2)
        _x_apply(XL_E[i], XL_r[i], a[p], t1)
        for k in range(6):
            a[i, k] = t1[k] + t2[k] + S[i, k] * qddot[i - 1]
