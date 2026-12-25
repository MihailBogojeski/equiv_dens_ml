# Repository layout

`src/equiv_dens/` contains the reusable model, training, inference and MD code.
`equiv-dens`, `python -m equiv_dens` and `python run.py` use the same CLI.
Existing commands, configuration arguments and output paths remain supported.

```text
run.py / equiv-dens / python -m equiv_dens
  -> equiv_dens.cli
       -> package command -> training workflow / inference / MD
old direct Python paths under scripts/ -> the same canonical implementation
```

The four training modes remain `density`, `joint`, `multiphase` and `energy`. Their
canonical implementations live in `src/equiv_dens/training/workflows/`; existing
training scripts under `scripts/training/` are forwarding entry points. Importing
a workflow does not start a run.

```bash
python run.py train --mode density @config/training/h2o_small_all_001.txt
python scripts/training/train_dens.py @config/training/h2o_small_all_001.txt
```

Shared configurations remain in `config/`, and evaluation utilities remain in
`experiments_scripts/` (`eval_mbd.py`, `eval_overlaps.py`, `eval_sapt0.py`).
