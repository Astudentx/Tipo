#!/usr/bin/env python3
"""Run the end-to-end Tipo regression test for S111.fna."""

import argparse
import math
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cal_utils import readfq  # noqa: E402
from pre import CLASS_NAMES, Predictor, save_results  # noqa: E402


EXPECTED_FASTA_RECORDS = 2
EXPECTED_CLASS_ID = 1
EXPECTED_CLASS_LABEL = "致病菌"


def count_fasta_records(path):
    with path.open(encoding="utf-8") as handle:
        return sum(1 for _ in readfq(handle))


def validate_result(results, input_path, fasta_record_count):
    if fasta_record_count != EXPECTED_FASTA_RECORDS:
        raise AssertionError(
            f"S111 FASTA record count changed: expected {EXPECTED_FASTA_RECORDS}, "
            f"got {fasta_record_count}"
        )
    if len(results) != 1:
        raise AssertionError(f"one FNA must produce one result, got {len(results)}")

    result = results[0]
    if result["sample_name"] != input_path.name:
        raise AssertionError("sample_name does not match the input file name")
    if result["sample_index"] != 0:
        raise AssertionError("the single genome result must have sample_index=0")
    if list(result["probabilities"]) != CLASS_NAMES:
        raise AssertionError("probability labels or their order do not match CLASS_NAMES")

    probabilities = result["probabilities"]
    probability_sum = sum(probabilities.values())
    if not math.isclose(probability_sum, 1.0, rel_tol=0.0, abs_tol=1e-5):
        raise AssertionError(f"softmax probabilities sum to {probability_sum}, not 1")

    predicted_index = max(
        range(len(CLASS_NAMES)), key=lambda index: probabilities[CLASS_NAMES[index]]
    )
    if result["predict_idx"] != predicted_index:
        raise AssertionError("predict_idx is not the class with maximum probability")
    if result["predict_label"] != CLASS_NAMES[predicted_index]:
        raise AssertionError("predict_label does not match predict_idx")
    if not math.isclose(
        result["max_probability"],
        probabilities[result["predict_label"]],
        rel_tol=0.0,
        abs_tol=1e-7,
    ):
        raise AssertionError("max_probability does not match the predicted class")

    if result["predict_idx"] != EXPECTED_CLASS_ID:
        raise AssertionError(
            f"S111 regression class changed: expected {EXPECTED_CLASS_ID} "
            f"({EXPECTED_CLASS_LABEL}), got {result['predict_idx']} "
            f"({result['predict_label']})"
        )


def main():
    parser = argparse.ArgumentParser(description="Run the Tipo S111 end-to-end test")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "S111.fna",
        help="S111 FNA path (default: <project>/S111.fna)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="test output directory (default: Test/outputs)",
    )
    args = parser.parse_args()

    input_path = args.input.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "S111_result.json"
    csv_path = args.output_dir / "S111_result.csv"

    fasta_record_count = count_fasta_records(input_path)
    predictor = Predictor()
    results = predictor.predict_from_fna(str(input_path), str(json_path))
    save_results(results, str(csv_path))
    validate_result(results, input_path, fasta_record_count)

    result = results[0]
    print("\nS111 Tipo regression test: PASS")
    print(f"FASTA records: {fasta_record_count}")
    print(f"Genome predictions: {len(results)}")
    print(f"Predicted class: {result['predict_idx']} ({result['predict_label']})")
    print(f"Maximum probability: {result['max_probability']:.6f}")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")


if __name__ == "__main__":
    main()
