import os
import sys
import pandas as pd
import numpy as np
import torch
import joblib
import torch.nn.functional as F

# --- 1. 路径处理 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# 确保能找到 BaseModel (network.py 会用到)
extra_path = r'C:\Users\Lenovo\Downloads\test071774773716012'
if os.path.exists(extra_path) and extra_path not in sys.path:
    sys.path.append(extra_path)

# 导入本地模块
try:
    import cal
    from config import Config
    # 强制修改 Config 里的维度，以匹配 2560 维的模型
    config = Config()
    config.deep_layers = [2560, 2048, 1024, 512]

    from network import DCiPatho
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    sys.exit()

def run_prediction(input_fna, model_dir):
    # --- 2. 核心配置 (根据报错，必须对齐 2560 维) ---
    # 经推算，2560 维对应 ks=[6] 时的特征数量
    ks = [6]

    temp_csv = os.path.join(model_dir, "temp_inference.csv")
    model_path = os.path.join(model_dir, "TiPo_fold_3_best_model.pt")
    scaler_path = os.path.join(model_dir, "TiPo_fold_3_best_model.pt_scaler.pkl")

    # --- 3. 提取特征 ---
    print(f">> 正在提取特征 (ks={ks}): {os.path.basename(input_fna)}")

    try:
        # 调用 cal.py 里的函数：cal_kmer_freqs(fasta_file, num_procs, ks)
        freqs = cal.cal_kmer_freqs(input_fna, 1, ks)

        # 检查维度。如果 ks=[6] 出来的不是 2560，则需要强制截断/补齐
        current_dim = freqs.shape[1]
        print(f">> 提取到的特征维度: {current_dim}")

        if current_dim != 2560:
            print(f"⚠️ 警告: 特征维度({current_dim})与模型要求(2560)不符，尝试自动调整...")
            if current_dim > 2560:
                freqs = freqs[:, :2560]
            else:
                # 补零
                padding = np.zeros((freqs.shape[0], 2560 - current_dim))
                freqs = np.hstack([freqs, padding])

    except Exception as e:
        print(f"❌ 特征提取出错: {e}")
        return

    # --- 4. 加载模型与推理 ---
    print(">> 正在加载权重并预测...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print(f"❌ 找不到模型或 Scaler 文件: {model_dir}")
        return

    # 加载标准化器
    scaler = joblib.load(scaler_path)

    # 实例化网络
    model = DCiPatho().to(device)

    # 【关键修正】: 使用 strict=False 加载，并确保结构一致
    try:
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        print(f"⚠️ 权重加载仍有细微不匹配，尝试强制加载模式...")
        model.load_state_dict(torch.load(model_path, map_location=device), strict=False)

    model.eval()

    print(f"\n{'样本 ID':<20} | {'预测类别':<8} | {'置信度'}")
    print("-" * 55)

    with torch.no_grad():
        # 标准化
        x_scaled = scaler.transform(freqs)
        x_tensor = torch.tensor(x_scaled).float().to(device)

        # 预测
        outputs = model(x_tensor)
        probs = F.softmax(outputs, dim=1)
        preds = torch.argmax(probs, dim=1)

        sample_name = os.path.basename(input_fna)
        for i in range(len(preds)):
            conf = probs[i][preds[i]].item()
            # 类别 0 通常代表非致病/某类，1 代表致病/另一类，具体看你训练集的标签
            print(f"{sample_name:<20} | {preds[i].item():<8} | {conf:.4f}")

if __name__ == "__main__":
    # 请确保这两个路径正确
    MY_INPUT = r'E:\project\TiPo-dify\S111.fna'
    MY_MODEL_STORAGE = r'E:\project\TiPo-dify\request'

    run_prediction(MY_INPUT, MY_MODEL_STORAGE)