"""Typed options for optional potential calculators (no ML imports)."""

from pathlib import Path
from typing import Dict, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class NequIPConfig(BaseModel):
    """An ASE-target compiled NequIP or Allegro model.

    Paths are relative to the working directory, as with other COMET paths.
    The device must match the device used to compile the artifact.
    """

    model_config = ConfigDict(extra="forbid")

    model_path: Path
    device: str = Field(default="cpu", pattern=r"^(cpu|cuda(?::[0-9]+)?)$")
    chemical_species_to_atom_type_map: Optional[Union[Dict[str, str], bool]] = None
    energy_units_to_eV: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    length_units_to_A: float = Field(default=1.0, gt=0, allow_inf_nan=False)


class DeepMDConfig(BaseModel):
    """DeePMD model evaluated through its ASE calculator."""

    model_config = ConfigDict(extra="forbid")

    model_path: Path
    device: Optional[str] = None


class FrankenConfig(BaseModel):
    """Franken checkpoint with embedded backbone metadata (ASE units)."""

    model_config = ConfigDict(extra="forbid")

    model_path: Path
    device: str = Field(default="cpu", pattern=r"^(cpu|cuda(?::[0-9]+)?)$")
    rf_weight_id: Optional[int] = Field(default=None, ge=0, strict=True)


class PyACEConfig(BaseModel):
    """File-based ACE basis evaluated on CPU in ASE units."""

    model_config = ConfigDict(extra="forbid")

    basis_set: Path
    recursive_evaluator: bool = False
    recursive: bool = False
    # Native PyACE neighbor lists reject the mixed PBC used by COMET slabs.
    fast_nl: bool = False

    @model_validator(mode="after")
    def _check_basis_options(self):
        if self.basis_set.suffix not in {".yaml", ".ace", ".yace"}:
            raise ValueError("PyACE basis file must use .yaml, .ace, or .yace")
        if self.recursive and not self.recursive_evaluator:
            raise ValueError("PyACE 'recursive' requires 'recursive_evaluator: true'")
        if self.recursive_evaluator and self.basis_set.suffix == ".yaml":
            raise ValueError("PyACE recursive evaluator requires a .ace or .yace basis")
        return self
