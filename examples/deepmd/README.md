# DeePMD example

Install COMET with its DeePMD-kit extra (or a DeePMD-kit build compatible
with your CPU/GPU environment):

```bash
pip install -e ".[deepmd]"
```

Set `deepmd.model_path` in `config.yaml` to your frozen DeePMD model and run
from this directory:

```bash
comet run config.yaml
```

The model must cover all system and gas-template elements. COMET uses the
DeePMD ASE calculator for GCMC energies and uses its forces for `comet cycle`
when supported by the installed DeePMD-kit version. Validate the model on the
slab, representative adsorbate structures, and each isolated gas template
before production runs.
