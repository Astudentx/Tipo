# S111 四分类测试

[English](README.md) | 中文

本目录提供 Tipo fold-5 推理链路的端到端回归测试及参考输出。测试样本为项目根目录中的
`S111.fna`，预训练资源固定为 Zenodo V0.0.0：
https://doi.org/10.5281/zenodo.21926671。

## 目录结构

```text
Test/
├── run_s111_test.py          # 运行模型、写出 JSON/CSV 并执行断言
├── analyze_s111_result.py    # 对四类概率进行排序和摘要分析
├── README.md
├── README.md
├── README_CN.md
└── outputs/
    ├── S111_result.json      # 标准 JSON 结果
    ├── S111_result.csv       # 标准四分类表格
    └── S111_analysis.json    # 概率分布摘要
```

## 前置条件

在项目根目录执行：

```bash
conda activate Tipo
python download_models.py
```

下载完成后，`result/` 应包含 fold-5 模型和 scaler。

## 运行端到端测试

在项目根目录运行：

```bash
python Test/run_s111_test.py
```

脚本只执行一次模型推理，再用同一份概率结果分别生成 JSON 和 CSV，避免两次计算引入不必要
的开销。测试检查：

1. `S111.fna` 包含 2 条 FASTA 记录；
2. 两条记录被视为同一个基因组，只生成 1 个预测；
3. 输出完整包含四个类别，且概率和接近 1；
4. `predict_idx`、`predict_label` 和最大概率相互一致；
5. 使用 V0.0.0 fold-5 资源时，回归类别保持为 `1（致病菌）`；
6. 同时生成可供程序读取的 JSON 和可直接查看的 CSV。

这是一项软件回归测试，用于确认预处理、模型加载和输出接口没有发生意外变化。它不是对
样本类别进行独立生物学验证。不同 CPU/GPU 和数值库可能造成末位小数差异，因此脚本不要求
概率与参考文件逐位完全相同，而是检查分类结果和结构性约束。

## 分析测试结果

运行：

```bash
python Test/analyze_s111_result.py
```

分析脚本读取 `outputs/S111_result.json`，输出：

- 四类概率从高到低的排序；
- 第一类别和第二类别的概率差（top-two margin）；
- 归一化熵，用于描述概率分布的集中程度；
- 四类概率之和的完整性检查。

参考结果中，S111 被预测为类别 1（致病菌），最大概率约为 0.9624；第二类别为普通微生物，
top-two margin 约为 0.9271。上述数值仅描述模型输出，不能单独作为概率校准或生物学结论。

## 自定义路径

```bash
python Test/run_s111_test.py \
  --input /path/to/S111.fna \
  --output-dir /path/to/test_outputs

python Test/analyze_s111_result.py \
  --input /path/to/test_outputs/S111_result.json \
  --output /path/to/test_outputs/S111_analysis.json
```
