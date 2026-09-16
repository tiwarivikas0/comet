"""Compare COMET with direct Franken inference, including changing atom counts.

Run with: python validate_model.py MODEL STRUCTURE --device cuda
"""
import argparse
import json
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.build import molecule
from ase.io import read
from ase.md.verlet import VelocityVerlet
from franken.calculators.ase_calc import FrankenCalculator

from comet.config.potentials import FrankenConfig
from comet.potentials.franken import build_franken_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('structure', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--rf-weight-id', type=int)
    args = parser.parse_args()
    config = FrankenConfig(model_path=args.model, device=args.device,
                          rf_weight_id=args.rf_weight_id)
    backend = build_franken_backend(config)
    direct = FrankenCalculator(
        franken_ckpt=str(args.model), device=args.device, rf_weight_id=args.rf_weight_id)
    atoms = read(args.structure)
    atoms.calc = None
    report = {}
    templates = {}
    for species in ('H2', 'N2'):
        gas = molecule(species)
        gas.set_cell([20, 20, 20]); gas.center(); gas.pbc = False
        templates[species] = gas
    report['gas_energies_eV'] = backend.gas_energies(templates)
    for species, gas in templates.items():
        np.testing.assert_allclose(report['gas_energies_eV'][species],
                                   direct.get_potential_energy(gas), rtol=0, atol=1e-4)
    configurations = {'original': atoms, 'deletion': atoms[:-1]}
    gas = templates['H2'].copy()
    gas.translate(atoms.cell[2] * 0.8 - gas.get_center_of_mass())
    configurations['insertion'] = atoms + gas
    configurations['after_rejection'] = atoms.copy()
    for name, structure in configurations.items():
        actual = backend.energy(structure, name)
        expected = float(direct.get_potential_energy(structure))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)
        forces = backend.calculator_factory().get_forces(structure)
        np.testing.assert_allclose(forces, direct.get_forces(structure), rtol=1e-5, atol=1e-4)
        assert forces.shape == (len(structure), 3) and np.isfinite(forces).all()
        assert structure.calc is None
        report[name] = {'atoms': len(structure), 'energy_eV': actual, 'direct_energy_difference_eV': actual - expected,
                        'max_force_eV_A': float(np.abs(forces).max())}
    moving = atoms.copy(); moving.calc = backend.calculator_factory()
    moving.set_velocities(np.zeros((len(moving), 3)))
    VelocityVerlet(moving, timestep=0.1 * units.fs).run(2)
    assert np.isfinite(moving.get_positions()).all()
    report['post_md_energy_eV'] = backend.energy(moving, 'post_md')
    # Empty sum of atomic energies; the upstream graph builder needs atoms.
    report['empty_energy_eV'] = backend.energy(Atoms(cell=atoms.cell, pbc=atoms.pbc), 'empty')
    assert report['empty_energy_eV'] == 0.0
    calc = backend.calculator_factory()
    for i in range(20):
        trial = templates['H2'].copy()
        trial.positions[0, 0] += i * 0.0001
        backend.energy(trial, f'repeated_{i}')
    report['retained_structures'] = len(calc.dataset.ase_atoms)
    assert report['retained_structures'] == 0
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + '\n')


if __name__ == '__main__':
    main()
