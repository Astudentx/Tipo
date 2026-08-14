import os
import joblib
import numpy as np
import torch
import torch.nn.functional as F

def predict_one_sample(sample, class_names=None):
    """
    用 TiPo_fold_3_best_model.pt_scaler.pkl 和 TiPo_fold_3_best_model.pt
    对单个样本进行预测
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scaler_path = os.path.join(config.output_base_path, "TiPo_fold_3_best_model.pt_scaler.pkl")
    model_path  = os.path.join(config.output_base_path, "TiPo_fold_3_best_model.pt")

    scaler = joblib.load(scaler_path)

    sample = np.array(sample, dtype=np.float32).reshape(1, -1)
    sample_scaled = scaler.transform(sample)
    sample_tensor = torch.tensor(sample_scaled).float().to(device)

    model = DCiPatho().to(device)

    if hasattr(model, "loadModel"):
        model.loadModel(model_path)
    else:
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)

    model.eval()

    with torch.no_grad():
        outputs = model(sample_tensor)
        probs = F.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        pred_prob = probs.squeeze(0).cpu().numpy()

    print("\n===== 单样本预测结果 =====")
    print(f"预测类别索引: {pred_class}")

    if class_names is not None:
        print(f"预测类别名称: {class_names[pred_class]}")

    print("各类别概率:")
    for i, p in enumerate(pred_prob):
        if class_names is not None:
            print(f"  Class {i} ({class_names[i]}): {p:.6f}")
        else:
            print(f"  Class {i}: {p:.6f}")

    return pred_class, pred_prob
