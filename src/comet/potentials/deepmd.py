"""DeePMD model backend using the optional DeePMD-kit ASE calculator."""

import logging

from comet.config.potentials import DeepMDConfig
from comet.potentials.ase_backend import ase_energy_backend
from comet.potentials.backends import EnergyBackend

logger = logging.getLogger(__name__)


def build_deepmd_backend(config: DeepMDConfig) -> EnergyBackend:
    """Load a DeePMD model once and expose its energies and forces to COMET."""
    if not config.model_path.is_file():
        raise FileNotFoundError(f"DeePMD model not found: {config.model_path}")
    try:
        from deepmd.calculator import DP
    except ImportError as exc:
        raise ImportError(
            "DeePMD backend unavailable. Install DeePMD-kit with pip install "
            "'comet[deepmd]' (or install a compatible DeePMD-kit build separately). "
            f"Original error: {exc}"
        ) from exc

    options = {"model": str(config.model_path)}
    if config.device is not None:
        options["device"] = config.device
    logger.info("Loading DeePMD model %s%s", config.model_path,
                f" on {config.device}" if config.device else "")
    try:
        calculator = DP(**options)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot load DeePMD model {config.model_path}: {exc}"
        ) from exc
    # DeePMD energies are extensive; the empty gas configuration has zero energy.
    return ase_energy_backend("deepmd", calculator, empty_energy=0.0)
