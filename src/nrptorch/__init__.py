"""PyTorch-native nonreversible parallel tempering."""

from .exchange import deo_kernel, pair_lower_indices, permute_slots, update_round_trips
from .ensemble import DEMove, StretchMove
from .explorers import HMC, MALA, RandomWalkMH, hmc_kernel, mala_kernel, rwm_kernel
from .mixture import Cycle, Mixture
from .paths import DiagNormalReference, GeometricPath, MultivariateNormalReference, ShapeError
from .sampler import NRPT, NonFiniteError, SampleResult, SweepRandomness, sweep_kernel
from .state import Diagnostics, NRPTState
from .untempered import Untempered, UntemperedState

__all__ = [
    "NRPT", "GeometricPath", "RandomWalkMH", "DiagNormalReference", "MultivariateNormalReference", "NRPTState", "Diagnostics",
    "SampleResult", "SweepRandomness", "ShapeError", "NonFiniteError", "sweep_kernel",
    "MALA", "HMC", "StretchMove", "DEMove", "Mixture", "Cycle", "Untempered", "UntemperedState", "mala_kernel", "hmc_kernel", "deo_kernel", "pair_lower_indices", "permute_slots", "update_round_trips", "rwm_kernel",
]
__version__ = "0.3.0.dev0"

from .adaptation import AdaptationConfig, ScheduleError, schedule_from_barrier  # noqa: E402
__all__ += ["AdaptationConfig", "ScheduleError", "schedule_from_barrier"]

from .api import Result, TorchDistributionReference, sample  # noqa: E402
from . import evidence  # noqa: E402,F401
__all__ += ["sample", "Result", "TorchDistributionReference"]
