# Tipo 代码与工作流程说明

本文档面向接手 Tipo 项目的开发者，说明当前版本各脚本的职责、调用关系，以及旧版训练代码的保留情况。

适用软件版本：**V0.0.1**；更新日期：**2026-08-14**。

## 一、项目当前结论

当前版本包含两条流程：

1. **推理流程：可以直接运行**。输入一个 `.fna` 基因组，输出四分类 JSON 或 CSV。
2. **训练流程：代码存在，但数据不完整**。训练代码可以从准备好的四个 `.npy` 数组开始训练，但这些数组没有放入当前 GitHub 仓库。

因此，当前项目不是“只有预测功能”，而是“推理可直接使用，训练需要先准备训练数组”。

## 二、整体数据流

### 推理流程

```text
输入 .fna
  ↓
pre.py：合并同一文件中的全部 FASTA/contig
  ↓
cal.py / cal_utils.py：计算 3–7-mer 频率
  ↓
10,952 维特征向量
  ↓
fold-5 StandardScaler
  ↓
network.py：DCiPatho
  ↓
4 个 logits → softmax 概率
  ↓
JSON 或 CSV
```

当前约定是：一个 `.fna` 文件代表一个基因组，文件内的多个 contig 会先拼接，最终只输出一条预测结果。

### 训练流程

```text
pro_final.npy / pa_final.npy / no.npy / pa_pro.npy
  ↓
tool.py：合并数据并构造 0–3 标签
  ↓
main.py：五折交叉验证
  ↓
每个 fold 只用训练集拟合 StandardScaler
  ↓
trainer.py：Adam + CrossEntropyLoss
  ↓
network.py：训练 DCiPatho
  ↓
保存每个 fold 的模型和 scaler
```

## 三、正式推理链路

### `pre.py`：命令行推理入口

这是当前最重要的运行脚本。

主要功能：

- 接收 `-i` 输入 FNA 和 `-o` 输出路径；
- 将一个 FNA 中的全部 FASTA 记录拼接为一个样本；
- 调用 k-mer 特征计算；
- 加载 fold-5 模型和 scaler；
- 计算四类 softmax 概率；
- 输出 JSON 或 CSV；
- 自动清理临时文件。

运行示例：

```bash
conda activate Tipo

python pre.py \
  -i S111.fna \
  -o resultdata/resultdata.json

python pre.py \
  -i S111.fna \
  -o resultdata/resultdata.csv
```

类别映射为：

| 类别编号 | 类别 |
| ---: | --- |
| 0 | 有益菌 |
| 1 | 致病菌 |
| 2 | 普通微生物 |
| 3 | 双角色菌 |

### `cal.py`：k-mer 特征计算调度

`cal.py` 负责读取序列并调用多进程计算 k-mer 频率。

当前使用 k=3、4、5、6、7：

| k | canonical k-mer 数量 |
|---:|---:|
| 3 | 32 |
| 4 | 136 |
| 5 | 512 |
| 6 | 2,080 |
| 7 | 8,192 |
| 合计 | 10,952 |

主要函数：

- `compute_kmer_inds()`：建立 k-mer 编码索引；
- `get_seq_lengths()`：读取 FASTA 记录和序列长度；
- `cal_kmer_freqs()`：并行计算每条序列的 k-mer 频率；
- `cal_main()`：保存最终特征 CSV。

### `cal_utils.py`：底层序列和 k-mer 工具

主要函数：

- `readfq()`：读取 FASTA/FASTQ；
- `get_rc()`：计算反向互补序列；
- `mer2bits()`：把 k-mer 编码为整数；
- `count_kmers()`：统计并归一化 k-mer 频率；
- `compute_kmer_inds()`：构建 canonical k-mer 索引。

正向序列和反向互补序列会被视为同一个 canonical k-mer，因此实际特征数小于完整的 `4^k`。

## 四、模型结构

### `network.py`：DCiPatho 网络

模型输入为：

```text
batch_size × 10,952
```

DCiPatho 包含三条主要分支：

1. `SENetAttention + ResidualBlock`；
2. `Deep` 多层全连接网络；
3. `Cross` 特征交叉网络。

三条分支各产生 1,024 维特征，拼接后得到 3,072 维表示，再经过 `AgentAttention5` 和全连接层，最终输出 4 个 logits。

文件中的 `MyNet` 和 `AgentAttention` 没有被当前 `DCiPatho.forward()` 使用，属于早期实验结构。

### `BaseModel/basemodel.py`：模型保存和加载基础类

提供：

- `saveModel()`：保存模型 `state_dict`；
- `loadModel()`：加载模型参数。

当前推理脚本 `pre.py` 直接调用 `torch.load()`，训练流程通过模型的 `saveModel()` 保存权重。

### `config.py`：统一配置

保存以下内容：

- 训练数组路径；
- 输入维度 10,952；
- 隐藏层结构；
- batch size、学习率、Dropout、权重衰减；
- CUDA 设置；
- 模型和 scaler 输出目录。

## 五、训练相关脚本

### `main.py`：训练、评估和历史实验总脚本

默认入口位于文件末尾，调用：

```python
train_and_eval_with_cv()
```

默认训练流程：

1. 加载四类 `.npy` 数据；
2. 执行五折 KFold；
3. 每个 fold 使用训练集拟合 scaler；
4. 创建 DCiPatho；
5. 使用 `Trainer` 训练 80 个 epoch；
6. 从第 60 个 epoch 开始验证；
7. 验证准确率超过阈值时保存模型。

`main.py` 同时保留了大量旧实验函数，包括随机森林、SVM、AdaBoost、XGBoost、特征选择、SHAP 和中间层分析。部分函数依赖已经注释掉的第三方 import，阅读时应优先关注 `train_and_eval_with_cv()`。

### `trainer.py`：基础训练循环

主要功能：

- 初始化 Adam 优化器；
- 使用 `CrossEntropyLoss`；
- 执行单批次训练；
- 执行单个 epoch；
- 兼容 CUDA 和 CPU；
- 保存训练后的模型。

### `tool.py`：训练数据和评价工具

当前主训练使用 `data_reprocess_return_xy()`：

| 输入数组 | 标签 |
|---|---:|
| `pro_final.npy` | 0 |
| `pa_final.npy` | 1 |
| `no.npy` | 2 |
| `pa_pro.npy` | 3 |

文件中还保留了旧版三分类、二分类、SVM、特征选择和评价指标函数。它们不是当前推理流程的依赖。

## 六、训练数据现状

当前仓库缺少以下文件：

```text
data/pro_final.npy
data/pa_final.npy
data/no.npy
data/pa_pro.npy
```

旧版目录中这些数组总计约 6.5 GB，因此没有随代码迁移到 GitHub。

| 能力 | 状态 |
|---|---|
| 使用现有 fold-5 模型推理 | 可以 |
| 从现成 `.npy` 训练数组重新训练 | 代码具备，数据准备后可以尝试 |
| 仅凭原始 FNA 自动生成完整训练数组 | 当前项目没有完整自动流程 |
| 从空仓库直接执行 `python main.py` | 不可以，会提示缺少训练数组 |

## 七、旧版和遗留脚本

### `combine_fna.py`

旧版批量 FASTA 合并工具：

- 遍历目录中的 FASTA 文件；
- 拼接每个文件内部的 contig；
- 将结果追加到一个总 FASTA 文件。

当前 `pre.py` 已实现更适合单个输入文件的拼接逻辑，因此正式推理不再依赖它。

### `main1.py`

旧版批量特征生成入口，路径写死为 `../Download_iPo/no3` 等历史目录。它主要用于生成旧训练数据，不属于当前正式推理入口。

### `a.py`

早期 Windows/fold-3 调试脚本：

- 使用 fold-3 模型；
- 假定 2,560 维特征；
- 尝试截断或补零解决维度问题；
- 包含 Windows 路径。

它与当前 10,952 维 fold-5 推理流程不一致，不应作为正式代码使用。

### `predict_tipo.py`

早期“对已经生成的特征向量进行预测”的草稿：

- 不负责从 FNA 生成特征；
- 使用旧 fold-3 文件名；
- 缺少完整 import；
- 与当前模型加载接口不完全匹配。

当前应使用 `pre.py`，不要使用这个脚本。

## 八、资源和文档文件

| 文件 | 功能 |
|---|---|
| `README.md` | 默认英文安装、模型下载、推理、训练和测试说明 |
| `README_CN.md` | 中文说明 |
| `ISSUES.md` | 已知问题和版本差异 |
| `CHANGES.md` | 修改记录 |
| `VERSION` | 当前版本号 |
| `requirements.txt` | 基础 Python 依赖 |
| `.gitignore` | 排除模型、训练数组、缓存和输出 |
| `download_models.py` | 从 Zenodo 下载并校验模型资源 |
| `S111.fna` | 推理示例输入 |
| `Test/` | S111 端到端测试、结果分析脚本和参考输出 |

模型文件约 1.1 GB，训练数组约 6.5 GB，均不适合直接作为普通 GitHub 文件提交。

## 九、推荐阅读顺序

1. `README.md` 或 `README_CN.md`：了解输入输出和项目目标；
2. `pre.py`：掌握当前真实可运行的推理链路；
3. `cal_utils.py`：理解底层 k-mer 统计；
4. `cal.py`：理解特征计算调度；
5. `network.py`：理解 DCiPatho 模型；
6. `tool.py`：理解训练数组和标签；
7. `trainer.py`：理解单轮训练；
8. `main.py`：最后阅读五折训练入口；
9. `a.py`、`main1.py`、`predict_tipo.py`：只作为历史参考。

## 十、常用命令

### 查看模型资源

```bash
python download_models.py --list
```

### 下载模型资源

```bash
python download_models.py
```

### 执行推理

```bash
python pre.py -i S111.fna -o resultdata/resultdata.json
```

### 执行 S111 回归测试和结果分析

```bash
python Test/run_s111_test.py
python Test/analyze_s111_result.py
```

### 训练

先准备四个训练数组，再执行：

```bash
python main.py
```

## 十一、当前开发重点

1. 确认四个训练数组的来源、标签定义和版本；
2. 固定 PyTorch、scikit-learn 和 CUDA 版本；
3. 用一个小数据子集验证训练入口；
4. 整理 `main.py` 中的历史实验代码；
5. 确认类别 0/1 的真实业务含义；
6. 再考虑重新训练或扩展模型，而不是直接修改模型结构。
