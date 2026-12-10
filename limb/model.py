"""rbdl-compatible model-building objects: SpatialTransform, Body, Joint, Model.

Only the subset of the RBDL python API needed by our code is implemented
(KISS/YAGNI): single-DoF revolute/prismatic joints, Model.AddBody/AppendBody,
gravity, q_size/qdot_size, and read access to X_base/v/a after
UpdateKinematics.
"""

import numpy as np


def _mat3(value, name):
    m = np.array(value, dtype=np.float64)
    if m.shape != (3, 3):
        raise ValueError(f"{name} must be a 3x3 matrix, got shape {m.shape}")
    return m


def _vec3(value, name):
    v = np.array(value, dtype=np.float64).reshape(-1)
    if v.shape != (3,):
        raise ValueError(f"{name} must be a 3-vector, got shape {v.shape}")
    return v


class SpatialTransform:
    """Transform {E, r}: E rotates base->local, r is the local origin in base frame."""

    __slots__ = ("_E", "_r")

    def __init__(self, E=None, r=None):
        self._E = np.eye(3) if E is None else _mat3(E, "E")
        self._r = np.zeros(3) if r is None else _vec3(r, "r")

    @property
    def E(self):
        return self._E

    @E.setter
    def E(self, value):
        self._E = _mat3(value, "E")

    @property
    def r(self):
        return self._r

    @r.setter
    def r(self, value):
        self._r = _vec3(value, "r")

    def __repr__(self):
        return f"SpatialTransform(E={self._E.tolist()}, r={self._r.tolist()})"


class Body:
    """Rigid body defined by mass, center of mass and inertia at the COM."""

    __slots__ = ("mMass", "mCenterOfMass", "mInertia", "mIsVirtual")

    def __init__(self):
        self.mMass = 0.0
        self.mCenterOfMass = np.zeros(3)
        self.mInertia = np.zeros((3, 3))
        self.mIsVirtual = False

    @classmethod
    def fromMassComInertia(cls, mass, com, inertia):
        body = cls()
        body.mMass = float(mass)
        body.mCenterOfMass = _vec3(com, "com")
        body.mInertia = _mat3(inertia, "inertia")
        return body

    def spatial_inertia(self):
        """6x6 spatial inertia at the body origin, RBDL layout ([ang; lin])."""
        m = self.mMass
        c = self.mCenterOfMass
        cx = np.array([
            [0.0, -c[2], c[1]],
            [c[2], 0.0, -c[0]],
            [-c[1], c[0], 0.0],
        ])
        h = m * c
        hx = np.array([
            [0.0, -h[2], h[1]],
            [h[2], 0.0, -h[0]],
            [-h[1], h[0], 0.0],
        ])
        I6 = np.zeros((6, 6))
        I6[:3, :3] = self.mInertia + m * (cx @ cx.T)
        I6[:3, 3:] = hx
        I6[3:, :3] = -hx
        I6[3:, 3:] = m * np.eye(3)
        return I6


class Joint:
    """Single-DoF joint defined by one spatial axis (rx, ry, rz, tx, ty, tz)."""

    __slots__ = ("axis", "is_revolute")

    def __init__(self, axis, is_revolute):
        self.axis = axis
        self.is_revolute = is_revolute

    @classmethod
    def fromJointAxes(cls, axes):
        axes = np.array(axes, dtype=np.float64)
        if axes.shape != (1, 6):
            raise NotImplementedError(
                "limb only supports single-DoF joints: axes must have shape "
                f"(1, 6), got {axes.shape}")
        axis = axes[0]
        rot, trans = axis[:3], axis[3:]
        rot_nz = np.any(rot != 0.0)
        trans_nz = np.any(trans != 0.0)
        if rot_nz and trans_nz:
            raise NotImplementedError("helical joint axes are not supported")
        if not rot_nz and not trans_nz:
            raise ValueError("joint axis is zero")
        part = rot if rot_nz else trans
        if abs(np.linalg.norm(part) - 1.0) > 1e-12:
            raise ValueError(f"joint axis must be a unit vector, got {axis}")
        return cls(axis.copy(), bool(rot_nz))


class Model:
    """Kinematic tree of single-DoF joints; body 0 is the fixed root."""

    def __init__(self):
        self.gravity = np.array([0.0, -9.81, 0.0])
        # Per-body storage, index 0 = root. Body data is snapshotted at
        # AddBody time (RBDL copies by value).
        self._lambda = [0]
        self._joints = [None]
        self._xt = [(np.eye(3), np.zeros(3))]
        self._I6 = [np.zeros((6, 6))]
        self._virtual = [True]
        self._names = [b"ROOT"]
        self._prev_body_id = 0
        self._flat = None
        # Populated by UpdateKinematics.
        self.X_base = [SpatialTransform()]
        self.v = np.zeros((1, 6))
        self.a = np.zeros((1, 6))

    @property
    def q_size(self):
        return len(self._lambda) - 1

    @property
    def qdot_size(self):
        return len(self._lambda) - 1

    @property
    def dof_count(self):
        return len(self._lambda) - 1

    def AddBody(self, parent_id, joint_frame, joint, body, body_name=b""):
        parent_id = int(parent_id)
        if not 0 <= parent_id < len(self._lambda):
            raise ValueError(f"invalid parent_id {parent_id}")
        if not isinstance(joint, Joint):
            raise TypeError("joint must be a limb.Joint")
        self._lambda.append(parent_id)
        self._joints.append(joint)
        self._xt.append((joint_frame.E.copy(), joint_frame.r.copy()))
        self._I6.append(body.spatial_inertia())
        self._virtual.append(bool(body.mIsVirtual))
        self._names.append(body_name)
        self._flat = None
        self._prev_body_id = len(self._lambda) - 1
        return self._prev_body_id

    def AppendBody(self, joint_frame, joint, body, body_name=b""):
        return self.AddBody(self._prev_body_id, joint_frame, joint, body,
                            body_name)

    def flat(self):
        """Contiguous arrays for the numba kernels (cached until AddBody)."""
        if self._flat is None:
            n = len(self._lambda)
            lam = np.array(self._lambda, dtype=np.int64)
            is_rev = np.zeros(n, dtype=np.int8)
            S = np.zeros((n, 6))
            XT_E = np.zeros((n, 3, 3))
            XT_r = np.zeros((n, 3))
            I6 = np.zeros((n, 6, 6))
            virt = np.zeros(n, dtype=np.int8)
            XT_E[0] = np.eye(3)
            virt[0] = 1
            for i in range(1, n):
                joint = self._joints[i]
                is_rev[i] = 1 if joint.is_revolute else 0
                S[i] = joint.axis
                XT_E[i], XT_r[i] = self._xt[i]
                I6[i] = self._I6[i]
                virt[i] = 1 if self._virtual[i] else 0
            self._flat = (lam, is_rev, S, XT_E, XT_r, I6, virt)
        return self._flat
