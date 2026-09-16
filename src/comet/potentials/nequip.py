"""NequIP/Allegro compiled-model backend."""

import logging

from comet.config.potentials import NequIPConfig
from comet.potentials.ase_backend import ase_energy_backend
from comet.potentials.backends import EnergyBackend

logger = logging.getLogger(__name__)


def build_nequip_backend(config: NequIPConfig) -> EnergyBackend:
    """Load one compiled model per backend; optional imports stay local."""
    if not config.model_path.is_file():
        raise FileNotFoundError(f"NequIP compiled model not found: {config.model_path}")
    try:
        from nequip.integrations.ase import NequIPCalculator
    except ImportError as exc:
        raise ImportError(
            "NequIP backend unavailable. Install COMET with pip install 'comet[nequip]' "
            f"and any model-specific dependencies. Original error: {exc}"
        ) from exc
    logger.info("Loading NequIP model %s on %s", config.model_path, config.device)
    options = config.model_dump(exclude={"model_path"}, exclude_none=True)
    try:
        calc = NequIPCalculator.from_compiled_model(
            compile_path=str(config.model_path), **options
        )
    except Exception as exc:
        raise RuntimeError(
            f"Cannot load NequIP model {config.model_path} on {config.device}. "
            "Use an ASE-target compiled model and a compatible PyTorch runtime/device. "
            f"Original error: {exc}"
        ) from exc
    # NequIP total energy is a sum of atomic energies. The empty sum is zero;
    # graph construction itself may not accept a zero-atom structure.
    return ase_energy_backend("nequip", calc, empty_energy=0.0)
