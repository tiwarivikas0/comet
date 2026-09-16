"""Adapt a run-owned ASE calculator to COMET's energy interface."""

import logging
import math

from comet.potentials.backends import EnergyBackend

logger = logging.getLogger(__name__)


def ase_energy_backend(name, calculator, *, empty_energy=None):
    """Reuse a calculator sequentially without attaching it to MC structures."""
    if "energy" not in calculator.implemented_properties:
        raise ValueError(f"{name} calculator does not provide energy")

    def energy(atoms, label):
        if len(atoms) == 0 and empty_energy is not None:
            return float(empty_energy)
        try:
            # A copy also protects callers from calculator-specific mutations.
            value = float(calculator.get_potential_energy(atoms.copy()))
            if not math.isfinite(value):
                raise ValueError(f"non-finite energy: {value}")
            return value
        except Exception as exc:
            raise RuntimeError(f"{name} energy evaluation failed for {label}: {exc}") from exc

    def gas_energies(templates):
        values = {gas: energy(atoms, f"gas_{gas}") for gas, atoms in templates.items()}
        for gas, value in values.items():
            logger.info("Gas energy %s: %.6f eV", gas, value)
        return values

    return EnergyBackend(
        name=name,
        energy=energy,
        gas_energies=gas_energies,
        calculator_factory=(lambda: calculator) if "forces" in calculator.implemented_properties else None,
    )
