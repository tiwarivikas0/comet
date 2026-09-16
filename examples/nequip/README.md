# NequIP / Allegro

Both model families use `energy_backend: nequip` and the NequIP ASE integration.

Install COMET into your model's compatible environment:

```bash
pip install -e '.[nequip]'  # from the COMET repository root
```

The integration is tested with NequIP 0.19.1, Allegro 0.8.3, PyTorch 2.13.0,
Python 3.12, ASE 3.29.0 and CUDA on a Quadro RTX 4000. The optional extra limits
NequIP to the tested 0.19 API series. PyTorch/CUDA and any custom model operators
must match your compiled artifact; the extra cannot guarantee artifact portability.
Keep any Allegro or acceleration packages needed by your model in that environment.

## GCMC and MD

From this folder, edit `config.yaml` to point to your compiled model, then run
`comet run config.yaml`. The configuration reuses the existing H2/Fe example
structure and templates. Uncomment `md` and use `comet cycle config.yaml` for
ASE MD. The model must support H2 gas configurations and Fe/H for full-system MD.
All relative paths are relative to the working directory.

`model_path` must be an ASE-target compiled artifact, not a raw training
checkpoint. For example, compile in the environment and on the device that
will run inference:

```bash
nequip-compile model.ckpt model.nequip.pt2 --device cuda --mode aotinductor --target ase
```

Use `device: cpu` only with a CPU-compatible artifact. The default is CPU;
COMET does not silently select a different device. Species mapping maps chemical
symbols to model type names; it does not replace the LAMMPS `elements` ordering.
Omitting the mapping delegates to NequIP's default identity assumption and warning.
Unit conversion factors must be positive and finite; defaults assume eV and Å.

## Validate a supplied model

From the repository root, after installing COMET:

```bash
python examples/nequip/validate_model.py /path/to/model.nequip.pt2 /path/to/test.xyz \
  --device cuda --output /path/to/validation.json
```

This compares direct and COMET energies/forces for the original structure,
a removed atom, inserted H2, and the original structure again; evaluates H2/N2
references; and runs two small MD steps. It assumes the model supports Fe/N/H.
Tolerance is 1e-4 eV for energy and 1e-4 eV/Å plus 1e-5 relative for forces,
allowing float32 GPU reduction variation. The empty NequIP gas box has energy zero (the empty sum of atomic energies),
without invoking graph construction. Other failed evaluations raise contextual
errors rather than substituting an energy.

This is a numerical integration check, not validation of the potential's physical
accuracy or an equilibrated production simulation. COMET GCMC evaluates the gas
region while its MD stage evaluates slab plus gas.

Upstream: https://nequip.readthedocs.io/en/latest/integrations/ase.html
