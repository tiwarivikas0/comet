# Franken

Use `energy_backend: franken` with `FrankenCalculator` from
`franken.calculators.ase_calc`. Install COMET from the repository root:

```bash
pip install -e '.[franken]'
```

The extra targets the Franken 0.5 API series. A checkpoint may require a specific
Franken checkout and backbone packages; a package version alone does not establish
checkpoint compatibility. MACE-backed checkpoints need the corresponding MACE
runtime and the backbone model referenced in the checkpoint.

## Configuration

```yaml
energy_backend: franken
franken:
  model_path: models/franken_best_ckpt.pt
  device: cuda
  # rf_weight_id: 0  # required if the checkpoint contains multiple fitted weights
```

`device` defaults to `cpu`; `cuda` and indexed devices such as `cuda:0` are also
accepted. COMET does not silently fall back to CPU. `rf_weight_id` must be a
nonnegative integer. Paths resolve from the working directory. Use a checkpoint
with embedded backbone configuration and energies/forces in ASE units (eV, eV/Å).
Scripted models requiring a separate backbone configuration object are not
supported by the YAML interface. Checkpoint loading failures retain the original
exception; COMET does not drop unknown model weights or rewrite checkpoints.

Edit `config.yaml`, which reuses the H2/Fe example seed and templates, then run
`comet run config.yaml` from this folder. Uncomment `md` for
`comet cycle config.yaml`. Both commands write `comet_run.log` in the working
directory. The model must support gas configurations, and the slab elements for MD.

The calculator is reused throughout the run. Temporary inference dataset history
is cleared after evaluations, including MD force calls and failed calculations.
An empty gas box has energy zero, consistent with Franken's atom-count-scaled
energy and atomic reference sum. Other failed/non-finite evaluations are errors.

## Numerical validation

```bash
python examples/franken/validate_model.py MODEL.pt test.xyz --device cuda \
  --output franken_validation.json
```

Run from the COMET root. The script assumes H/N support in addition to the input
structure. It compares COMET with direct Franken energies and forces, evaluates
H2/N2 references, tests changed atom counts and an empty gas box, runs two MD
steps, and checks that repeated calls do not retain structures. An atom deletion
is an adapter check, not a molecular GCMC deletion. Energy comparison tolerance
is 1e-4 eV; force tolerance is 1e-4 eV/Å plus 1e-5 relative.

### Local checkpoint used during development

The supplied `franken_best_ckpt.pt` contains an `rf_species` field and a `species`
buffer. The checkout initially installed in the `franken` conda environment
rejected it with `Unexpected key(s) in state_dict: "species"`.
The existing local checkout at
`/home/vtiwari-iit.local/Downloads/softwares_related/franken` understands this
format. Validation used it through `PYTHONPATH`, without changing that checkout,
the original checkpoint, or the environment's Franken installation:

```bash
conda activate franken
PYTHONPATH=/home/vtiwari-iit.local/Downloads/softwares_related/franken \
  python examples/franken/validate_model.py \
  /home/vtiwari-iit.local/work/mlip_models_for_testing/franken_best_ckpt.pt \
  /home/vtiwari-iit.local/work/mlip_models_for_testing/test.xyz --device cuda
```

Tested with that local Franken 0.5.0 checkout, PyTorch 2.10.0, ASE 3.28.0,
Python 3.12, and CUDA. This is an integration check, not a potential-accuracy or
production-sampling validation.
