# Tipo

[English](README.md) | 中文

Tipo 是一个面向细菌功能类别识别的深度学习工具。程序基于基因组的 3–7-mer 频率特征，
使用预训练 DCiPatho 模型将一个细菌基因组预测为以下四类之一：

| 类别编号 | 类别 |
| --- | --- |
| 0 | 有益菌 |
| 1 | 致病菌 |
| 2 | 普通微生物 |
| 3 | 双角色菌 |

当前软件版本为 **V1.0.0**。V0.0.0 预训练模型和 scaler 托管于
[Zenodo（DOI: 10.5281/zenodo.21926671）](https://doi.org/10.5281/zenodo.21926671)，
不直接存放在 GitHub 仓库中。

## 工作流程

Tipo 将一个输入 `.fna` 文件视为一个基因组样本。文件内的全部 FASTA 记录（contig）
会按照训练数据的历史处理方式拼接，然后生成一个 10,952 维 k-mer 特征向量，最终输出
一行四分类结果。它不会把同一个基因组中的 contig 分别分类。

## 安装

推荐使用 Python 3.10 和独立 Conda 环境：

```bash
conda create -n Tipo python=3.10 -y
conda activate Tipo
pip install -r requirements.txt
```

PyTorch 的安装方式取决于 CPU/CUDA 环境，请按照
[PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)安装兼容版本。例如仅使用 CPU：

```bash
pip install torch
```

## 下载预训练资源

运行下载脚本，模型和 scaler 会保存到项目的 `result/` 目录。脚本会校验文件大小和 MD5：

```bash
python download_models.py
```

只查看文件清单：

```bash
python download_models.py --list
```

也可以从 [Zenodo 记录](https://doi.org/10.5281/zenodo.21926671)手动下载以下文件到
`result/`：

```text
result/TiPo_fold_5_best_model.pt
result/TiPo_fold_5_best_model.pt_scaler.pkl
```

## 推理

JSON 输出：

```bash
python pre.py -i S111.fna -o resultdata/resultdata.json
```

CSV 四分类表格：

```bash
python pre.py -i S111.fna -o resultdata/resultdata.csv
```

JSON 和 CSV 均包含样本名、预测编号、预测类别、四类 softmax 概率和最大概率。
输出文件的父目录不存在时会自动创建。

## 训练

仓库保留了默认的五折交叉验证训练入口，但大型训练数组没有纳入 GitHub。训练前需要将
以下文件放入 `data/`：

```text
data/pro_final.npy
data/pa_final.npy
data/no.npy
data/pa_pro.npy
```

随后运行：

```bash
python main.py
```

这些训练数组不属于 V0.0.0 Zenodo 推理资源。完整重训练还需要根据本机显存、运行时间和
依赖版本进行验证。

## 测试

仓库提供 `S111.fna` 的端到端四分类回归测试：

```bash
python Test/run_s111_test.py
python Test/analyze_s111_result.py
```

测试会验证一个包含 2 条 FASTA 记录的 FNA 只生成 1 个基因组预测，并检查四类概率、类别
映射及 JSON/CSV 输出。测试脚本、参考结果、分析指标和方法说明见
[Test/README_CN.md](Test/README_CN.md)。

## 项目文件

- `pre.py`：FNA 四分类推理入口。
- `download_models.py`：Zenodo 模型和 scaler 下载、校验工具。
- `cal.py`、`cal_utils.py`：3–7-mer 特征计算。
- `network.py`、`BaseModel/`：DCiPatho 网络结构。
- `main.py`、`trainer.py`、`tool.py`：训练和评估代码。
- `Test/`：S111 端到端测试、结果分析脚本和参考输出。
- `ISSUES.md`：已知问题和旧版本差异。
- `CHANGES.md`：按版本和日期维护的修改记录。

## 引用与数据

预训练资源：

> Gao, M., Zhang, Y., Jiang, G. & Xu, W. TiPo: Pretrained Models and Inference
> Resources for Bacterial Functional Identification. Zenodo, V0.0.0 (2026).
> https://doi.org/10.5281/zenodo.21926671

Zenodo 记录将资源许可标注为 GPL-3.0-or-later。

## 当前限制

- scaler 由 scikit-learn 1.6.1 保存，建议使用相同版本。
- `main.py` 中仍保留部分历史实验和解释性分析代码，尚未全面重构。
- 类别编号来源及其他待处理事项见 [ISSUES.md](ISSUES.md)。

## 统一命令入口

V1.0.0 新增了轻量的命令入口，不改变模型、k-mer 计算或预测语义：

```bash
python Tipo.py download
python Tipo.py predict -i S111.fna -o resultdata/result.json
python Tipo.py doctor
```

执行 `pip install -e .` 后，也可使用 `tipo download`、`tipo predict` 和
`tipo doctor`。为兼容原先的大小写命令习惯，也会安装 `Tipo` 命令。原有的 `pre.py` 与
`download_models.py` 命令仍保持可用。目录职责和本地模型目录规则见
[docs/PROJECT_LAYOUT.md](docs/PROJECT_LAYOUT.md)。
