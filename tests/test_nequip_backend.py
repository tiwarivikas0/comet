"""NequIP wiring tests; do not require NequIP, PyTorch, or a GPU."""
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from comet.config.potentials import NequIPConfig
from comet.config.schema import RunConfig
from comet.potentials.ase_backend import ase_energy_backend
from comet.potentials.backends import build_energy_backend
from comet.potentials.nequip import build_nequip_backend


class Dummy(Calculator):
    implemented_properties = ['energy', 'forces']

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {'energy': float(len(atoms)), 'forces': np.zeros((len(atoms), 3))}


def base(**kwargs):
    return dict(restart_path='seed', gas_template_dir='templates', elements=['H'],
                gas_list=['H2'], z_cutoff=1, temperature=300, pressure=1, steps=1, **kwargs)


def test_config_contract():
    with pytest.raises(ValidationError):
        RunConfig(**base(energy_backend='nequip'))
    with pytest.raises(ValidationError):
        RunConfig(**base(energy_backend='orca', nequip={'model_path': 'm'}))
    for options in ({'device': 'auto'}, {'energy_units_to_eV': 0},
                    {'length_units_to_A': float('nan')}, {'typo': 1}):
        with pytest.raises(ValidationError):
            NequIPConfig(model_path='m', **options)


def test_loader_and_dispatch(tmp_path, monkeypatch):
    model = tmp_path / 'model.nequip.pt2'
    model.touch()
    calls = []
    class Loader:
        @classmethod
        def from_compiled_model(cls, **kwargs):
            calls.append(kwargs)
            return Dummy()
    for name in ['nequip', 'nequip.integrations', 'nequip.integrations.ase']:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules['nequip.integrations.ase'].NequIPCalculator = Loader
    config = RunConfig(**base(energy_backend='nequip', nequip=dict(
        model_path=model, device='cuda:0', chemical_species_to_atom_type_map={'H': 'hydrogen'},
        energy_units_to_eV=2, length_units_to_A=3)))
    backend = build_energy_backend(config)
    assert backend.energy(Atoms(), 'empty') == 0
    assert backend.energy(Atoms('H2'), 'trial') == 2
    assert backend.gas_energies({'H2': Atoms('H2')}) == {'H2': 2}
    assert backend.calculator_factory() is backend.calculator_factory()
    assert calls == [dict(compile_path=str(model), device='cuda:0',
                          chemical_species_to_atom_type_map={'H': 'hydrogen'},
                          energy_units_to_eV=2, length_units_to_A=3)]


def test_variable_sizes_and_attachment():
    calc = Dummy()
    backend = ase_energy_backend('test', calc)
    atoms = Atoms('H2')
    original = Dummy()
    atoms.calc = original
    assert backend.energy(atoms, 'original') == 2
    assert backend.energy(Atoms('H3'), 'insertion') == 3
    assert backend.energy(atoms, 'rejected') == 2
    assert atoms.calc is original
    assert calc.get_forces(atoms).shape == (2, 3)


def test_bad_energy_and_capabilities():
    class Bad(Dummy):
        implemented_properties = ['energy']
        def get_potential_energy(self, atoms):
            return float('nan')
    backend = ase_energy_backend('bad', Bad())
    assert backend.calculator_factory is None
    with pytest.raises(RuntimeError, match='gas_H2.*non-finite'):
        backend.gas_energies({'H2': Atoms('H2')})


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match='NequIP compiled model'):
        build_nequip_backend(NequIPConfig(model_path=tmp_path / 'absent'))


def test_missing_dependency(tmp_path, monkeypatch):
    model = tmp_path / 'm'; model.touch()
    monkeypatch.setitem(sys.modules, 'nequip', None)
    with pytest.raises(ImportError, match=r'comet\[nequip\]'):
        build_nequip_backend(NequIPConfig(model_path=model))


def test_example_config():
    from comet.config.schema import load_run_config
    path = Path(__file__).resolve().parents[1] / 'examples/nequip/config.yaml'
    config = load_run_config(str(path))
    assert config.energy_backend == 'nequip'
    assert config.nequip.device == 'cuda'


def test_model_failure_keeps_cause(tmp_path, monkeypatch):
    model = tmp_path / 'm'; model.touch()
    class Loader:
        @classmethod
        def from_compiled_model(cls, **kwargs):
            raise ValueError('incompatible artifact')
    for name in ['nequip', 'nequip.integrations', 'nequip.integrations.ase']:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules['nequip.integrations.ase'].NequIPCalculator = Loader
    with pytest.raises(RuntimeError, match='compatible PyTorch') as error:
        build_nequip_backend(NequIPConfig(model_path=model))
    assert isinstance(error.value.__cause__, ValueError)
