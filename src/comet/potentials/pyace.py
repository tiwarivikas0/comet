"""CPU ACE evaluation through the optional ICAMS PyACE calculator."""

import logging

from comet.config.potentials import PyACEConfig
from comet.potentials.ase_backend import ase_energy_backend
from comet.potentials.backends import EnergyBackend

logger = logging.getLogger(__name__)


def build_pyace_backend(config: PyACEConfig) -> EnergyBackend:
    """Load one ACE basis per run, preserving native ASE energy/force units."""
    if not config.basis_set.is_file():
        raise FileNotFoundError(f"PyACE basis file not found: {config.basis_set}")
    try:
        from pyace import PyACECalculator
    except ImportError as exc:
        raise ImportError(
            "PyACE backend unavailable. Install ICAMS/python-ace in a compatible "
            "environment; see https://pacemaker.readthedocs.io/en/latest/pacemaker/install/. "
            f"Original error: {exc}"
        ) from exc
    logger.info("Loading PyACE basis %s on CPU", config.basis_set)
    try:
        calculator = PyACECalculator(
            basis_set=str(config.basis_set),
            **config.model_dump(exclude={"basis_set"}),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Cannot load PyACE basis {config.basis_set}: {exc}"
        ) from exc
    # ACE total energy is the sum of atomic energies. Avoid native neighbor
    # construction for a zero-atom gas box after deleting its final molecule.
    return ase_energy_backend("pyace", calculator, empty_energy=0.0)
