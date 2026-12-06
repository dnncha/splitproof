__version__ = "0.2.0"

from .errors import (
    BackendFailed,
    BackendUnavailable,
    CertificateMismatch,
    ConstraintViolated,
    SplitproofError,
    DataError,
    GiantUnit,
    InfeasibleSplit,
    PolicyError,
    VacuousConstraint,
)
from .sim import TooManyPairs
from .policy import Policy

from .dataset import Dataset, from_table
from .api import Outcome as Outcome, SplitproofCV, audit, make_split, split, verify

__all__ = [
    "__version__",
    "Dataset",
    "Policy",
    "SplitproofCV",
    "SplitproofError",
    "PolicyError",
    "DataError",
    "BackendUnavailable",
    "InfeasibleSplit",
    "GiantUnit",
    "CertificateMismatch",
    "ConstraintViolated",
    "VacuousConstraint",
    "BackendFailed",
    "TooManyPairs",
    "audit",
    "from_table",
    "make_split",
    "split",
    "verify",
]
