# Tipo project layout

This layout separates the public command interface from the existing scientific
implementation without rewriting the model or k-mer algorithm.

```text
Tipo.py                 Compatibility launcher: python Tipo.py <command>
tipo/                   Stable CLI package and release metadata
pre.py                  Existing inference implementation
download_models.py      Existing Zenodo download implementation
cal.py, cal_utils.py    Existing k-mer feature implementation
network.py, BaseModel/  Existing DCiPatho model implementation
main.py, tool.py        Training and historical research utilities
Test/                   Historical S111 regression scripts and baselines
tests/                  Fast tests that do not require a model download
docs/                   Maintainer documentation
```

## Public commands

Run these commands from the repository root after installing dependencies:

```bash
python Tipo.py download
python Tipo.py predict -i genome.fna -o prediction.json
python Tipo.py doctor
```

After `pip install -e .`, the equivalent commands are:

```bash
tipo download
tipo predict -i genome.fna -o prediction.json
tipo doctor
```

`tipo` is the preferred interface; `Tipo` is installed as a compatibility alias
for existing case-sensitive shell workflows. `pre.py` and `download_models.py` remain
supported for existing users. The model defaults to `result/` when a command is
run in the source repository; outside the repository it defaults to
`~/.tipo/models`. Set `TIPO_MODEL_DIR` or pass `--model-dir` to choose another
location.

## Research code boundary

`main.py` and `tool.py` retain the original cross-validation training,
traditional-model, SHAP, and feature-selection experiments. They are not part
of the supported command-line interface in V1.0.0: training arrays and some
optional dependencies are unavailable in this repository. Do not change their
behaviour as part of CLI or packaging work.

## Validation policy

The fast tests in `tests/` never download or load the 1.1 GB model. Before a
release, a maintainer with the local model and PyTorch installed should run the
existing S111 regression command manually:

```bash
python Test/run_s111_test.py
```
