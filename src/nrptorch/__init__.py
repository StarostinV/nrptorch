"""PyTorch-native nonreversible parallel tempering."""

from .exchange import deo_kernel, pair_lower_indices, permute_slots, update_round_trips
from .explorers import HMC, MALA, RandomWalkMH, hmc_kernel, mala_kernel, rwm_kernel
from .paths import DiagNormalReference, GeometricPath, ShapeError
from .sampler import NRPT, NonFiniteError, SampleResult, SweepRandomness, sweep_kernel
from .state import Diagnostics, NRPTState

__all__ = [
    "NRPT", "GeometricPath", "RandomWalkMH", "DiagNormalReference", "NRPTState", "Diagnostics",
    "SampleResult", "SweepRandomness", "ShapeError", "NonFiniteError", "sweep_kernel",
    "MALA", "HMC", "mala_kernel", "hmc_kernel", "deo_kernel", "pair_lower_indices", "permute_slots", "update_round_trips", "rwm_kernel",
]
__version__ = "0.0.1"

from .adaptation import AdaptationConfig, ScheduleError, schedule_from_barrier  # noqa: E402
__all__ += ["AdaptationConfig", "ScheduleError", "schedule_from_barrier"]
