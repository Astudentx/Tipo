# S111 four-class test

English | [中文](README_CN.md)

This directory contains the end-to-end regression test and reference outputs for
the Tipo fold-5 inference pipeline. The input is `S111.fna` in the repository root,
and the pinned pretrained resources are from Zenodo V0.0.0:
https://doi.org/10.5281/zenodo.21926671.

## Layout

```text
Test/
├── run_s111_test.py          # Runs inference, writes JSON/CSV, and checks assertions
├── analyze_s111_result.py    # Ranks and summarizes the four-class probabilities
├── README.md
├── README.md
├── README_CN.md
└── outputs/
    ├── S111_result.json      # Reference JSON result
    ├── S111_result.csv       # Reference four-class table
    └── S111_analysis.json    # Probability-distribution summary
```

## Prerequisites

From the repository root, run:

```bash
conda activate Tipo
python download_models.py
```

The fold-5 model and scaler should then be present in `result/`.

## Run the end-to-end test

From the repository root:

```bash
python Test/run_s111_test.py
```

The script performs inference once and writes both JSON and CSV from the same
probability result. It verifies that:

1. `S111.fna` contains two FASTA records;
2. both records are treated as one genome and produce one prediction;
3. all four classes are present and their probabilities sum to approximately one;
4. `predict_idx`, `predict_label`, and the maximum probability are consistent;
5. V0.0.0 fold-5 resources retain regression class `1 (bacterial pathogen)`;
6. machine-readable JSON and tabular CSV outputs are both produced.

This is a software regression test for preprocessing, model loading, and the output
interface. It is not an independent biological validation of the sample label.
Small last-decimal differences can occur between CPU/GPU and numerical-library
versions, so exact floating-point equality with the committed output is not required.

## Analyze the result

Run:

```bash
python Test/analyze_s111_result.py
```

The analysis reads `outputs/S111_result.json` and reports:

- descending probability ranks;
- the probability difference between the first and second classes (top-two margin);
- normalized entropy as a description of probability concentration;
- a check that all four probabilities sum to one.

In the reference output, S111 is predicted as class 1 (bacterial pathogen), with a
maximum probability of approximately 0.9624. The runner-up is ordinary microorganism,
and the top-two margin is approximately 0.9271. These numbers describe model output;
they should not be interpreted alone as probability calibration or biological proof.

## Custom paths

```bash
python Test/run_s111_test.py \
  --input /path/to/S111.fna \
  --output-dir /path/to/test_outputs

python Test/analyze_s111_result.py \
  --input /path/to/test_outputs/S111_result.json \
  --output /path/to/test_outputs/S111_analysis.json
```
