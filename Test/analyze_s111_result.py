#!/usr/bin/env python3
"""Summarize and validate the committed S111 Tipo probability distribution."""

import argparse
import json
import math
from pathlib import Path


TEST_DIR = Path(__file__).resolve().parent


def analyze(result):
    probabilities = result["probabilities"]
    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    probability_sum = sum(probabilities.values())
    entropy = -sum(value * math.log(value) for value in probabilities.values() if value > 0)
    normalized_entropy = entropy / math.log(len(probabilities))

    return {
        "sample_name": result["sample_name"],
        "predicted_class_id": result["predict_idx"],
        "predicted_class_label": result["predict_label"],
        "top_probability": ranked[0][1],
        "runner_up_label": ranked[1][0],
        "runner_up_probability": ranked[1][1],
        "top_two_margin": ranked[0][1] - ranked[1][1],
        "probability_sum": probability_sum,
        "normalized_entropy": normalized_entropy,
        "ranked_probabilities": [
            {"label": label, "probability": value} for label, value in ranked
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze the Tipo S111 test result")
    parser.add_argument(
        "--input",
        type=Path,
        default=TEST_DIR / "outputs" / "S111_result.json",
        help="Tipo JSON result",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=TEST_DIR / "outputs" / "S111_analysis.json",
        help="analysis JSON output",
    )
    args = parser.parse_args()

    with args.input.open(encoding="utf-8") as handle:
        results = json.load(handle)
    if len(results) != 1:
        raise ValueError(f"expected one genome result, got {len(results)}")

    summary = analyze(results[0])
    if not math.isclose(summary["probability_sum"], 1.0, abs_tol=1e-5):
        raise ValueError("the four probabilities do not sum to 1")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"Sample: {summary['sample_name']}")
    print(
        f"Prediction: {summary['predicted_class_id']} "
        f"({summary['predicted_class_label']})"
    )
    print(f"Top probability: {summary['top_probability']:.6f}")
    print(f"Runner-up: {summary['runner_up_label']} "
          f"({summary['runner_up_probability']:.6f})")
    print(f"Top-two margin: {summary['top_two_margin']:.6f}")
    print(f"Normalized entropy: {summary['normalized_entropy']:.6f}")
    print(f"Analysis saved: {args.output}")


if __name__ == "__main__":
    main()
