# ACE / PyACE

Select `energy_backend: pyace` to use `PyACECalculator` from the ICAMS
`python-ace` project. This is a CPU calculator; no CUDA/device option is exposed.

## Installation

Use an environment with ICAMS PyACE installed. From the COMET repository root:

```bash
conda activate ace
python -m pip install -e .
```

Use `python -m pip` so installation targets the active environment rather than
system Python. For a new environment, first follow the
[ICAMS installation instructions](https://pacemaker.readthedocs.io/en/latest/pacemaker/install/).
PyACE includes compiled extensions and is installed separately from COMET; there
is no `comet[pyace]` extra resolving an unverified package of the same name.
The runtime integration does not invoke training or TensorFlow.

Tested with PyACE `0.2.7+172.gd1c213a`, ASE 3.26.0, NumPy 1.26.4, and Python 3.9
in the local `ace` environment. COMET supports Python >=3.9; optional ML packages
may require a newer Python. No PyACE rebuild or Python upgrade was needed.

## Configuration

```yaml
energy_backend: pyace
pyace:
  basis_set: models/pyace_output_potential.yaml
  fast_nl: false
```

Supported file suffixes are `.yaml`, `.ace`, and `.yace`. File-based potentials
are supported, not serialized Python basis objects. Paths resolve from the
working directory. `model_dir` is not used for PyACE.

Advanced options `recursive_evaluator` and `recursive` default to false. The
recursive evaluator requires a `.ace` or `.yace` basis; `recursive: true` also
requires `recursive_evaluator: true`. `fast_nl` defaults to false, using ASE neighbor lists to support the mixed
periodic boundaries of COMET gas boxes and slabs. PyACE's native neighbor list
(`fast_nl: true`) accepts only fully periodic or fully nonperiodic structures;
leave it disabled for COMET's slab workflow. Boundary conditions are preserved.

Models must use ASE units (energy eV, length Å, force eV/Å) and support the
configured elements and molecular environments. Atomic reference conventions
may differ across models: compare COMET to the same model, not absolute energies
from different potentials. Gas references and trial structures use one calculator.
An empty gas box has zero energy, the empty sum of atomic energies; other failed
or non-finite evaluations raise errors with the calculation label.

Edit `config.yaml`, which reuses the H2/Fe example seed and templates, and run
`comet run config.yaml` from this folder. Uncomment the `md` block and run
`comet cycle config.yaml` for ASE MD. Both commands use `comet_run.log`.
GCMC evaluates the gas region; MD evaluates slab plus gas.

## Numerical validation

From the repository root:

```bash
python examples/pyace/validate_model.py MODEL.yaml test.xyz --output pyace_validation.json
```

The script assumes H/N support in addition to the input structure. It compares
energies and forces with direct PyACE calls for the original structure, an atom
deletion, inserted H2, and the original structure again. It also checks H2/N2
references, an empty gas box, and two 0.1 fs MD steps. Atom deletion here tests
neighbor-list rebuilding; actual GCMC deletes whole molecules.
Energy tolerance is 1e-8 eV; force tolerance is 1e-8 eV/Å plus 1e-8 relative.

These are integration checks, not validation of potential accuracy or production
sampling. The supplied local model and XYZ remain unchanged during testing.
