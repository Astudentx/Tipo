import argparse
import csv
import json
import os
import tempfile

import joblib
import pandas as pd
import torch

import cal
from cal_utils import readfq
from network import DCiPatho


# 类别编号沿用训练数据在 tool.py 中的构造顺序：pro、pa、no、pa_pro。
CLASS_NAMES = ["有益菌", "致病菌", "普通微生物", "双角色菌"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "result")
TEMP_DIR = os.path.join(BASE_DIR, "data")

PT_NAME = "TiPo_fold_5_best_model.pt"
SCALER_NAME = "TiPo_fold_5_best_model.pt_scaler.pkl"


def combine_fasta_records(input_fna, output_fna):
    """将一个 FNA 内的所有记录拼接为一个基因组样本。"""
    sequences = []
    with open(input_fna, encoding="utf-8") as handle:
        for _, sequence, _ in readfq(handle):
            if sequence:
                sequences.append(sequence)

    if not sequences:
        raise ValueError(f"输入文件不包含有效 FASTA 序列: {input_fna}")

    with open(output_fna, "w", encoding="utf-8") as handle:
        handle.write(f">{os.path.basename(input_fna)}\n")
        handle.write("".join(sequences))
        handle.write("\n")

    return len(sequences)


def save_results(results, output_path):
    """根据输出文件后缀保存 JSON 或四分类 CSV。"""
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    suffix = os.path.splitext(output_path)[1].lower()

    if suffix == ".json":
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)
    elif suffix == ".csv":
        fieldnames = [
            "sample_name",
            "predict_idx",
            "predict_label",
            *[f"probability_{name}" for name in CLASS_NAMES],
            "max_probability",
        ]
        with open(output_path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=fieldnames, lineterminator="\n"
            )
            writer.writeheader()
            for result in results:
                row = {
                    "sample_name": result["sample_name"],
                    "predict_idx": result["predict_idx"],
                    "predict_label": result["predict_label"],
                    "max_probability": result["max_probability"],
                }
                row.update({
                    f"probability_{name}": result["probabilities"][name]
                    for name in CLASS_NAMES
                })
                writer.writerow(row)
    else:
        raise ValueError("输出文件必须使用 .json 或 .csv 后缀")


class Predictor:
    def __init__(self, model_dir=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_dir = os.fspath(model_dir or MODEL_DIR)
        model_path = os.path.join(self.model_dir, PT_NAME)
        scaler_path = os.path.join(self.model_dir, SCALER_NAME)

        missing_files = [path for path in (model_path, scaler_path) if not os.path.isfile(path)]
        if missing_files:
            missing_text = "\n".join(f"- {path}" for path in missing_files)
            raise FileNotFoundError(
                "未找到 Tipo 推理资源：\n"
                f"{missing_text}\n"
                "请运行 `tipo download`，或通过 --model-dir 指定模型目录。"
            )

        self.model = DCiPatho().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        self.scaler = joblib.load(scaler_path)
        print(f"模型加载成功 | device={self.device}")

    def predict_from_fna(self, input_fna, output_path=None):
        os.makedirs(TEMP_DIR, exist_ok=True)
        combined_fna = None
        features_csv = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".fna", dir=TEMP_DIR, delete=False
            ) as handle:
                combined_fna = handle.name
            record_count = combine_fasta_records(input_fna, combined_fna)
            print(f"已将 {record_count} 条 FASTA 记录合并为 1 个基因组样本")

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".csv", dir=TEMP_DIR, delete=False
            ) as handle:
                features_csv = handle.name

            cal.cal_main({
                "combined_file": combined_fna,
                "num_procs": 4,
                "ks": [3, 4, 5, 6, 7],
                "freqs_file": features_csv,
            })

            features = pd.read_csv(features_csv, header=None).values
            if features.shape[0] != 1:
                raise RuntimeError(f"预期生成 1 个特征向量，实际为 {features.shape[0]} 个")
            if features.shape[1] != self.scaler.n_features_in_:
                raise RuntimeError(
                    f"特征维度不匹配：模型需要 {self.scaler.n_features_in_}，"
                    f"实际生成 {features.shape[1]}"
                )

            x_scaled = self.scaler.transform(features)
            x_tensor = torch.as_tensor(x_scaled, dtype=torch.float32, device=self.device)

            with torch.no_grad():
                probabilities = torch.softmax(self.model(x_tensor), dim=1)[0].cpu().numpy()

            predict_idx = int(probabilities.argmax())
            result = {
                "sample_name": os.path.basename(input_fna),
                "sample_index": 0,
                "predict_idx": predict_idx,
                "predict_label": CLASS_NAMES[predict_idx],
                "probabilities": {
                    name: float(probabilities[index])
                    for index, name in enumerate(CLASS_NAMES)
                },
                "max_probability": float(probabilities[predict_idx]),
            }
            results = [result]

            if output_path:
                save_results(results, output_path)
                print(f"结果已保存: {output_path}")

            return results
        finally:
            for temporary_file in (combined_fna, features_csv):
                if temporary_file and os.path.exists(temporary_file):
                    os.remove(temporary_file)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tipo 本地四分类推理脚本")
    parser.add_argument("--input", "-i", required=True, help="输入 .fna 文件路径")
    parser.add_argument(
        "--output", "-o", default=None, help="输出路径，支持 .json 或 .csv"
    )
    parser.add_argument(
        "--model-dir", default=MODEL_DIR,
        help="模型和 scaler 所在目录（默认：项目 result/ 目录）",
    )
    args = parser.parse_args(argv)

    if not os.path.isfile(args.input):
        raise FileNotFoundError(args.input)

    predictor = Predictor(model_dir=args.model_dir)
    predictor.predict_from_fna(args.input, args.output)


if __name__ == "__main__":
    main()
