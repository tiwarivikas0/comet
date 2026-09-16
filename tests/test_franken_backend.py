"""Franken configuration and adapter tests without optional ML dependencies."""
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from comet.config.potentials import FrankenConfig
from comet.config.schema import RunConfig, load_run_config
from comet.potentials.backends import build_energy_backend
from comet.potentials.franken import build_franken_backend


def base(**kwargs):
    return dict(restart_path='seed', gas_template_dir='templates', elements=['H'],
                gas_list=['H2'], z_cutoff=1, temperature=300, pressure=1, steps=1, **kwargs)


def install_fake(monkeypatch, cls):
    for name in ['franken', 'franken.calculators', 'franken.calculators.ase_calc']:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules['franken.calculators.ase_calc'].FrankenCalculator = cls


class DummyFranken(Calculator):
    implemented_properties = ['energy', 'forces']
    def __init__(self, **kwargs):
        super().__init__()
        self.options = kwargs
        self.dataset = SimpleNamespace(ase_atoms=[])
        self.fail = False
    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.dataset.ase_atoms.append(atoms)
        if self.fail:
            raise ValueError('evaluation failed')
        self.results = {'energy': float(len(atoms)), 'forces': np.zeros((len(atoms), 3))}


def test_config_contract():
    with pytest.raises(ValidationError):
        RunConfig(**base(energy_backend='franken'))
    with pytest.raises(ValidationError):
        RunConfig(**base(energy_backend='orca', franken={'model_path': 'm'}))
    for options in [{'device': 'auto'}, {'rf_weight_id': -1}, {'rf_weight_id': 1.5}, {'typo': 1}]:
        with pytest.raises(ValidationError):
            FrankenConfig(model_path='m', **options)
    c = load_run_config(str(Path(__file__).resolve().parents[1] / 'examples/franken/config.yaml'))
    assert c.energy_backend == 'franken'


def test_dispatch_reuse_and_memory(tmp_path, monkeypatch):
    model = tmp_path / 'm.pt'; model.touch()
    install_fake(monkeypatch, DummyFranken)
    config = RunConfig(**base(energy_backend='franken', franken=dict(
        model_path=model, device='cuda:0', rf_weight_id=2)))
    backend = build_energy_backend(config)
    calc = backend.calculator_factory()
    assert calc is backend.calculator_factory()
    assert calc.options == dict(franken_ckpt=str(model), device='cuda:0', rf_weight_id=2)
    original = Atoms('H2'); original.calc = DummyFranken()
    assert backend.energy(original, 'initial') == 2
    assert backend.energy(Atoms('H3'), 'insertion') == 3
    assert backend.energy(original, 'rejected') == 2
    assert backend.energy(Atoms(), 'empty') == 0
    assert backend.gas_energies({'H2': original}) == {'H2': 2}
    assert original.calc is not calc
    assert calc.get_forces(original).shape == (2, 3)
    assert calc.dataset.ase_atoms == []
    calc.fail = True
    with pytest.raises(RuntimeError, match='franken.*trial.*evaluation failed'):
        backend.energy(Atoms('H4'), 'trial')
    assert calc.dataset.ase_atoms == []


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match='Franken checkpoint'):
        build_franken_backend(FrankenConfig(model_path=tmp_path / 'absent'))


def test_missing_dependency(tmp_path, monkeypatch):
    p = tmp_path / 'm'; p.touch()
    monkeypatch.setitem(sys.modules, 'franken', None)
    with pytest.raises(ImportError, match=r'comet\[franken\]'):
        build_franken_backend(FrankenConfig(model_path=p))


def test_checkpoint_failure_keeps_cause(tmp_path, monkeypatch):
    p = tmp_path / 'm'; p.touch()
    class Bad:
        def __init__(self, **kwargs):
            raise ValueError('incompatible checkpoint')
    install_fake(monkeypatch, Bad)
    with pytest.raises(RuntimeError, match='compatible checkpoint') as error:
        build_franken_backend(FrankenConfig(model_path=p))
    assert isinstance(error.value.__cause__, ValueError)
