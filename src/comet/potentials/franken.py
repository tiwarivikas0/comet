"""Franken checkpoint backend using its ASE calculator."""

import logging

from comet.config.potentials import FrankenConfig
from comet.potentials.ase_backend import ase_energy_backend
from comet.potentials.backends import EnergyBackend

logger = logging.getLogger(__name__)


def build_franken_backend(config: FrankenConfig) -> EnergyBackend:
    """Load a run-owned checkpoint; import Franken only when selected."""
    if not config.model_path.is_file():
        raise FileNotFoundError(f"Franken checkpoint not found: {config.model_path}")
    try:
        from franken.calculators.ase_calc import FrankenCalculator
    except ImportError as exc:
        raise ImportError(
            "Franken backend unavailable. Install with pip install 'comet[franken]' "
            f"and the checkpoint's backbone dependencies. Original error: {exc}"
        ) from exc
    class RunFrankenCalculator(FrankenCalculator):
        """Discard temporary inference structures retained by Franken 0.5."""

        def calculate(self, *args, **kwargs):
            try:
                return super().calculate(*args, **kwargs)
            finally:
                # The upstream calculator appends each evaluated structure to
                # its inference dataset. No history is needed after calculate;
                # ASE's current atoms/results cache is independent of this list.
                dataset = getattr(self, "dataset", None)
                history = getattr(dataset, "ase_atoms", None)
                if isinstance(history, list):
                    history.clear()

    logger.info("Loading Franken checkpoint %s on %s", config.model_path, config.device)
    try:
        calculator = RunFrankenCalculator(
            franken_ckpt=str(config.model_path),
            **config.model_dump(exclude={"model_path"}, exclude_none=True),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Cannot load Franken checkpoint {config.model_path} on {config.device}. "
            "Use a compatible checkpoint with embedded backbone configuration and "
            f"install its backbone dependencies. Original error: {exc}"
        ) from exc
    # Franken scales the learned per-atom energy by atom count and adds
    # atomic reference energies; the empty gas box therefore has zero energy.
    return ase_energy_backend("franken", calculator, empty_energy=0.0)
