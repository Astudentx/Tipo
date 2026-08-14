# Tipo

English | [中文](README_CN.md)

Tipo is a deep-learning tool for bacterial functional identification. It represents a
genome using 3–7-mer frequency features and applies a pretrained DCiPatho model to
assign the genome to one of four classes:

| Class ID | Class |
| --- | --- |
| 0 | Beneficial bacterium |
| 1 | Bacterial pathogen |
| 2 | Ordinary microorganism |
| 3 | Dual-role bacterium |

The current software release is **V1.0.0**. The V0.0.0 pretrained model and scaler are hosted on
[Zenodo (DOI: 10.5281/zenodo.21926671)](https://doi.org/10.5281/zenodo.21926671)
and are intentionally excluded from the GitHub repository.

## Workflow

Tipo treats one input `.fna` file as one genome sample. All FASTA records (contigs)
in that file are concatenated, matching the historical preprocessing used to build
the training data. Tipo then calculates one 10,952-dimensional k-mer vector and
returns one four-class prediction. Contigs from the same genome are not classified
independently.

## Installation

Python 3.10 in an isolated Conda environment is recommended:

```bash
conda create -n Tipo python=3.10 -y
conda activate Tipo
pip install -r requirements.txt
```

Install a PyTorch build compatible with your CPU/CUDA environment by following the
[official PyTorch instructions](https://pytorch.org/get-started/locally/). For a
CPU-only installation, for example:

```bash
pip install torch
```

## Download pretrained resources

The downloader places the model and scaler in `result/` and verifies both file size
and MD5 checksum:

```bash
python download_models.py
```

List the pinned resources without downloading them:

```bash
python download_models.py --list
```

Alternatively, download the following files manually from the
[Zenodo record](https://doi.org/10.5281/zenodo.21926671) and place them in `result/`:

```text
result/TiPo_fold_5_best_model.pt
result/TiPo_fold_5_best_model.pt_scaler.pkl
```

## Inference

Write JSON output:

```bash
python pre.py -i S111.fna -o resultdata/resultdata.json
```

Write a four-class CSV table:

```bash
python pre.py -i S111.fna -o resultdata/resultdata.csv
```

Both formats contain the sample name, predicted class ID and label, four softmax
probabilities, and the maximum probability. Missing output directories are created
automatically.

## Training

The repository retains the default five-fold cross-validation training entry point,
but the large training arrays are not distributed through GitHub. Place these files
in `data/` before training:

```text
data/pro_final.npy
data/pa_final.npy
data/no.npy
data/pa_pro.npy
```

Then run:

```bash
python main.py
```

These training arrays are not part of the V0.0.0 Zenodo inference resources. A full
retraining run still requires validation against the local GPU memory, runtime, and
dependency versions.

## Testing

The repository includes an end-to-end four-class regression test for `S111.fna`:

```bash
python Test/run_s111_test.py
python Test/analyze_s111_result.py
```

It verifies that an FNA containing two FASTA records produces one genome prediction,
then checks the four probabilities, class mapping, and JSON/CSV outputs. See
[Test/README.md](Test/README.md) for scripts, reference outputs, metrics, and
the full test method.

## Repository layout

- `pre.py`: command-line FNA inference.
- `download_models.py`: Zenodo model/scaler downloader and verifier.
- `cal.py`, `cal_utils.py`: 3–7-mer feature calculation.
- `network.py`, `BaseModel/`: DCiPatho model architecture.
- `main.py`, `trainer.py`, `tool.py`: training and evaluation code.
- `Test/`: S111 end-to-end test, analysis script, and reference outputs.
- `ISSUES.md`: known issues and differences from the historical version.
- `CHANGES.md`: dated, versioned change history.

## Citation and data

Pretrained resources:

> Gao, M., Zhang, Y., Jiang, G. & Xu, W. TiPo: Pretrained Models and Inference
> Resources for Bacterial Functional Identification. Zenodo, V0.0.0 (2026).
> https://doi.org/10.5281/zenodo.21926671

The Zenodo record identifies the resource license as GPL-3.0-or-later.

## Current limitations

- The scaler was serialized with scikit-learn 1.6.1; using the same version is recommended.
- `main.py` retains historical experimental and interpretation functions that have not
  yet been fully refactored.
- See [ISSUES.md](ISSUES.md) for label provenance and other tracked items.

## Unified command interface

V1.0.0 adds a lightweight command interface without changing the model, k-mer
calculation, or prediction semantics:

```bash
python Tipo.py download
python Tipo.py predict -i S111.fna -o resultdata/result.json
python Tipo.py doctor
```

After `pip install -e .`, the same commands are available as `tipo download`,
`tipo predict`, and `tipo doctor`. Existing `pre.py` and `download_models.py`
commands remain supported; `Tipo` is also installed as a compatibility command.
See [docs/PROJECT_LAYOUT.md](docs/PROJECT_LAYOUT.md)
for the maintained layout and local-model rules.
