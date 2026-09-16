"""PyACE adapter tests without the optional compiled dependency."""
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from comet.config.potentials import PyACEConfig
from comet.config.schema import RunConfig, load_run_config
from comet.potentials.backends import build_energy_backend
from comet.potentials.pyace import build_pyace_backend


def base(**kwargs):
    return dict(restart_path='seed', gas_template_dir='templates', elements=['H'],
                gas_list=['H2'], z_cutoff=1, temperature=300, pressure=1, steps=1, **kwargs)


class DummyACE(Calculator):
    implemented_properties = ['energy', 'forces']
    def __init__(self, **kwargs):
        super().__init__()
        self.options = kwargs
        self.evaluations = 0
    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.evaluations += 1
        self.results = {'energy': float(len(atoms)), 'forces': np.zeros((len(atoms), 3))}


def install_fake(monkeypatch, cls):
    module = ModuleType('pyace')
    module.PyACECalculator = cls
    monkeypatch.setitem(sys.modules, 'pyace', module)


def test_config_contract():
    with pytest.raises(ValidationError):
        RunConfig(**base(energy_backend='pyace'))
    with pytest.raises(ValidationError):
        RunConfig(**base(energy_backend='orca', pyace={'basis_set': 'm.yaml'}))
    for options in [{'device': 'cuda'}, {'recursive': True},
                    {'recursive_evaluator': True}, {'typo': 1}]:
        with pytest.raises(ValidationError):
            PyACEConfig(basis_set='m.yaml', **options)
    with pytest.raises(ValidationError):
        PyACEConfig(basis_set='m.pt')
    assert PyACEConfig(basis_set='m.yace', recursive=True, recursive_evaluator=True).recursive
    c = load_run_config(str(Path(__file__).resolve().parents[1] / 'examples/pyace/config.yaml'))
    assert c.energy_backend == 'pyace'
    assert c.pyace.fast_nl is False
    assert PyACEConfig(basis_set='m.yaml').fast_nl is False


@pytest.mark.parametrize('suffix', ['.yaml', '.ace', '.yace'])
def test_dispatch_reuse_and_options(tmp_path, monkeypatch, suffix):
    model = tmp_path / ('basis' + suffix); model.touch()
    install_fake(monkeypatch, DummyACE)
    recursive = suffix != '.yaml'
    config = RunConfig(**base(energy_backend='pyace', pyace=dict(
        basis_set=model, fast_nl=False, recursive_evaluator=recursive, recursive=recursive)))
    backend = build_energy_backend(config)
    calc = backend.calculator_factory()
    assert calc is backend.calculator_factory()
    assert calc.options == dict(basis_set=str(model), fast_nl=False,
                                recursive_evaluator=recursive, recursive=recursive)
    original = Atoms('H2'); original.calc = DummyACE()
    assert backend.energy(original, 'initial') == 2
    assert backend.energy(Atoms('H3'), 'insertion') == 3
    assert backend.energy(original, 'rejected') == 2
    calls = calc.evaluations
    assert backend.energy(Atoms(), 'empty') == 0
    assert calc.evaluations == calls
    assert backend.gas_energies({'H2': original}) == {'H2': 2}
    assert original.calc is not calc
    assert calc.get_forces(original).shape == (2, 3)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match='PyACE basis'):
        build_pyace_backend(PyACEConfig(basis_set=tmp_path / 'absent.yaml'))


def test_missing_dependency(tmp_path, monkeypatch):
    p = tmp_path / 'm.yaml'; p.touch()
    monkeypatch.setitem(sys.modules, 'pyace', None)
    with pytest.raises(ImportError, match='ICAMS/python-ace'):
        build_pyace_backend(PyACEConfig(basis_set=p))


def test_basis_failure_keeps_cause(tmp_path, monkeypatch):
    p = tmp_path / 'm.yaml'; p.touch()
    class Bad:
        def __init__(self, **kwargs):
            raise ValueError('invalid basis')
    install_fake(monkeypatch, Bad)
    with pytest.raises(RuntimeError, match='Cannot load PyACE basis') as error:
        build_pyace_backend(PyACEConfig(basis_set=p))
    assert isinstance(error.value.__cause__, ValueError)
