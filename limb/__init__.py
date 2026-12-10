"""limb — lightweight inverse-dynamics for multibody trees.

A minimal, numpy/numba reimplementation of the subset of RBDL's python API
used by our code. Drop-in usage: ``import limb as rbdl``.
"""

from .algorithms import (
    CompositeRigidBodyAlgorithm,
    InverseDynamics,
    NonlinearEffects,
    UpdateKinematics,
)
from .model import Body, Joint, Model, SpatialTransform

__version__ = "0.1.0"

__all__ = [
    "Body",
    "CompositeRigidBodyAlgorithm",
    "InverseDynamics",
    "Joint",
    "Model",
    "NonlinearEffects",
    "SpatialTransform",
    "UpdateKinematics",
]
