import os

import numpy as np
import pandas as pd
from joblib import parallel_backend
import torch.utils.data as Data
#from captum.attr import IntegratedGradients
#from matplotlib import pyplot as plt
#from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
#from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
#from sklearn.svm import SVC
from torch.utils.data import DataLoader
# from sklearn import svm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, matthews_corrcoef, precision_recall_fscore_support, \
    confusion_matrix, precision_score, recall_score, classification_report
#from xgboost import XGBClassifier

from config import Config
# import seaborn as sns
from network import DCiPatho
# from NFM import Transformer
# from AFM import AFM
from trainer import Trainer
from tool import roc, acc, F1, mcc, data_reprocess_return_xy, DataPreprocess, DataPreprocess_svm, DataPreprocess_1
# from network_1 import FiBiNET
# from FiBiNET_2 import FiBiNET
#from combine_fna import combine
# from flask import Flask, request, jsonify
# from XLNet import XLNet
config = Config()



def save_res(test_acc, test_roc, test_f1, test_mcc):
    # pd.DataFrame(test_acc)

    print('ACC:')
    print(pd.DataFrame(test_acc).describe())
    print('ROC:')
    print(pd.DataFrame(test_roc).describe())
    print('F1 SCORE:')
    print(pd.DataFrame(test_f1).describe())
    print('MCC:')
    print(pd.DataFrame(test_mcc).describe())


import torch
from sklearn.model_selection import KFold, train_test_split, cross_val_score


def train_and_eval_with_cv_captum():
    n_splits = 5
    X, y = data_reprocess_return_xy()
    kf = KFold(n_splits=n_splits, shuffle=True)
    val_roc, val_acc, val_f1, val_mcc = [], [], [], []

    # 保存每个类别的特征重要性和索引
    all_feature_importances = {i: [] for i in range(3)}
    top_k = 1000  # 选择前1000个特征

    for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        print(f'fold_{fold} train nums:', len(X_train))
        print(f'fold_{fold}X_val nums:', len(X_val))
        print(f'fold_{fold}y nums:', len(y_train))

        train_dataset = torch.utils.data.TensorDataset(torch.tensor(X_train).float(), torch.tensor(y_train).float())
        val_dataset = torch.utils.data.TensorDataset(torch.tensor(X_val).float(), torch.tensor(y_val).float())

        model = DCiPatho()
        model.cuda()

        trainer = Trainer(model=model)
        trainer.use_cuda()

        train_loader = DataLoader(dataset=train_dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(dataset=val_dataset, batch_size=config.batch_size, shuffle=False, drop_last=True)

        best_acc = 0.7
        train_loss = []
        val_data, y_val = torch.tensor(X_val).cuda(), torch.tensor(y_val).cuda()

        for epoch in range(config.num_epoch):
            print('-' * 20 + f' Fold {fold} Epoch {epoch} starts ' + '-' * 20)
            trainer._train_an_epoch(train_loader, epoch, train_loss)

            if epoch >= 150:
                model.eval()
                torch.cuda.empty_cache()
                y_true = []
                y_predict = []
                with torch.no_grad():
                    for i, (inputs, targets) in enumerate(val_loader):
                        # 将数据移到GPU上
                        inputs, targets = inputs.cuda(), targets.cuda()
                        y_pred_probs = model(inputs.float())
                        _, y_pred = y_pred_probs.topk(1, dim=1)

                        y_true.append(targets.cpu().numpy())
                        y_predict.append(y_pred.cpu().numpy())

                    # 将列表转换为numpy数组
                    y_true = np.concatenate(y_true)
                    y_predict = np.concatenate(y_predict)

                    # 计算准确率
                    this_acc = accuracy_score(y_true, y_predict)
                    val_acc.append(this_acc)

                    # 计算其他指标
                    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_predict, average='macro',
                                                                               zero_division=1)

                    if this_acc > best_acc:
                        print(f'fold_{fold} best metrics on validation set: ')
                        print(f'acc:{this_acc}')
                        print(f'precision:{precision}')
                        print(f'recall:{recall}')
                        print(f'f1:{f1}')
                        best_acc = this_acc
                        this_fold_best_model = f"{config.output_base_path}/fold_{fold}_{config.best_model_name}"
                        model.saveModel(this_fold_best_model)

        # 计算每个类别的特征重要性
        ig = IntegratedGradients(model)
        baseline = torch.zeros_like(val_data[0])

        for target_class in range(3):
            # 计算积分梯度
            attributions = ig.attribute(inputs=val_data, baselines=baseline, target=target_class).mean(
                dim=0).cpu().detach().numpy()

            # 将结果保存到字典中
            top_k_indices = np.argsort(-np.abs(attributions))[:top_k]
            all_feature_importances[target_class].append(top_k_indices)

    # 将特征重要性索引保存到CSV文件中
    df = pd.DataFrame({k: np.concatenate(v) for k, v in all_feature_importances.items()})
    df.to_csv('feature_importances_top_k.csv', index=False)
    print("特征重要性索引已保存到 feature_importances_top_k.csv")
from sklearn.preprocessing import StandardScaler
import joblib
import torch
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def train_and_eval_with_cv():
    n_splits = 5
    X, y = data_reprocess_return_xy()   # 注意：X 此时是原始数据，未标准化
    kf = KFold(n_splits=n_splits, shuffle=True)
    os.makedirs(config.output_base_path, exist_ok=True)
    device = torch.device(
        f"cuda:{config.device_id}"
        if config.use_cuda and torch.cuda.is_available()
        else "cpu"
    )

    val_acc = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        print(f"\n===== Fold {fold} 开始训练 =====")

        # 1️⃣ 获取本 fold 的训练和验证数据（未标准化的原始数据）
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        print(f'fold_{fold} train samples:', len(X_train))
        print(f'fold_{fold} val samples:', len(X_val))

        # 2️⃣ 在训练集上 fit scaler（非常关键‼️）
        scaler = StandardScaler().fit(X_train)

        # 3️⃣ 用同一个 scaler 标准化训练集和验证集
        X_train_scaled = scaler.transform(X_train)
        X_val_scaled   = scaler.transform(X_val)

        # 4️⃣ 保存本 fold 的 scaler（名称与模型匹配）
        scaler_path = f"{config.output_base_path}/TiPo_fold_{fold}_{config.best_model_name}_scaler.pkl"
        joblib.dump(scaler, scaler_path)
        print(f"⭐ Scaler saved to {scaler_path}")

        # 5️⃣ 构建 Dataset & DataLoader
        train_dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_train_scaled).float(),
            torch.tensor(y_train).long()
        )
        val_dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_val_scaled).float(),
            torch.tensor(y_val).long()
        )

        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)
        val_loader   = torch.utils.data.DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, drop_last=True)

        # 6️⃣ 初始化模型
        model = DCiPatho()    # 你自己的模型类
        model.to(device)
        trainer = Trainer(model=model)
        trainer.use_cuda()

        best_acc = 0.80   # 初始验证准确率阈值（可以调整）

        # 7️⃣ 训练循环
        for epoch in range(config.num_epoch):
            print('-' * 20 + f' Fold {fold} Epoch {epoch} ' + '-' * 20)
            trainer._train_an_epoch(train_loader, epoch, [])

            if epoch >= 60:
                model.eval()
                torch.cuda.empty_cache()

                y_true, y_predict = [], []
                with torch.no_grad():
                    for inputs, targets in val_loader:
                        inputs, targets = inputs.to(device), targets.to(device)
                        outputs = model(inputs.float())
                        _, y_pred = outputs.topk(1, dim=1)

                        y_true.append(targets.cpu().numpy())
                        y_predict.append(y_pred.cpu().numpy())

                y_true = np.concatenate(y_true)
                y_predict = np.concatenate(y_predict)

                this_acc = accuracy_score(y_true, y_predict)
                val_acc.append(this_acc)

                precision, recall, f1, _ = precision_recall_fscore_support(
                    y_true, y_predict, average='macro', zero_division=1
                )

                if this_acc > best_acc:   # 保存本 fold 最优模型
                    print(f'\n🎯 Fold_{fold} best metrics:')
                    print(f'Acc: {this_acc:.4f}')
                    print(f'Precision: {precision:.4f}')
                    print(f'Recall: {recall:.4f}')
                    print(f'F1: {f1:.4f}')

                    best_acc = this_acc
                    model_path = f"{config.output_base_path}/TiPo_fold_{fold}_{config.best_model_name}"
                    model.saveModel(model_path)
                    print(f"💾 Model saved to {model_path}")

    print(f"\n===== 交叉验证结束，所有 fold 的验证准确率 =====")
    print(val_acc)
    print(f"平均准确率: {np.mean(val_acc):.4f}")

def train_and_eval_with_cv1():
    n_splits = 5
    X, y = data_reprocess_return_xy()
    kf = KFold(n_splits=n_splits, shuffle=True)
    val_roc, val_acc, val_f1, val_mcc = [], [], [], []
    for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        print(f'fold_{fold} train nums:', len(X_train))
        print(f'fold_{fold}X_val nums:', len(X_val))
        print(f'fold_{fold}y nums:', len(y_train))
        train_dataset = torch.utils.data.TensorDataset(torch.tensor(X_train).float(), torch.tensor(y_train).float())
        val_dataset = torch.utils.data.TensorDataset(torch.tensor(X_val).float(), torch.tensor(y_val).float())
        # model = linear_senet()
        model = DCiPatho()
        # model = DPCNN()
        model.cuda()


        trainer = Trainer(model=model)
        trainer.use_cuda()
        #ig = IntegratedGradients(model)
        #attributions = ig.attribute(torch.tensor(X_train))
        #print(attributions)
        train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=config.batch_size, shuffle=True,drop_last=True)
        val_loader = torch.utils.data.DataLoader(dataset=val_dataset, batch_size=config.batch_size, shuffle=False, drop_last=True)

        best_acc = 0.8
        train_loss = []
        val_data, y_val = torch.tensor(X_val).cuda(), torch.tensor(y_val).cuda()

        for epoch in range(config.num_epoch):
            print('-' * 20 + f' Fold {fold} Epoch {epoch} starts ' + '-' * 20)
            trainer._train_an_epoch(train_loader, epoch, train_loss)

            if epoch >= 100:
                model.eval()
                torch.cuda.empty_cache()
                y_true = []
                y_predict = []
                with torch.no_grad():
                    for i, (inputs, targets) in enumerate(val_loader):
                        # 将数据移到GPU上
                        inputs, targets = inputs.cuda(), targets.cuda()
                        y_pred_probs = model(inputs.float())
                        _, y_pred = y_pred_probs.topk(1, dim=1)

                        y_true.append(targets.cpu().numpy())
                        y_predict.append(y_pred.cpu().numpy())

                        # 将列表转换为numpy数组
                    y_true = np.concatenate(y_true)
                    y_predict = np.concatenate(y_predict)
                    #print(np.array(y_true).shape)
                    #print(np.array(y_predict).shape)
                    # 计算准确率
                    this_acc = accuracy_score(y_true, y_predict)
                    val_acc.append(this_acc)

                    # 计算其他指标
                    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_predict, average='macro', zero_division = 1)

                    # this_f1 = F1(y_val, y_pred)
                    # val_f1.append(f1)
                    # this_mcc = mcc(y_val, y_pred)
                    # val_mcc.append(this_mcc)
                    if this_acc > best_acc:
                        print(f'fold_{fold} best metrics on validation set: ')
                        print(f'acc:{this_acc}')
                        print(f'precision:{precision}')
                        print(f'recall:{recall}')
                        # print(f'auc:{this_roc}')
                        print(f'f1:{f1} ')
                        # print(f'mcc:{this_mcc} ')
                        best_acc = this_acc
                        # model.save(model_name)
                        this_fold_best_model = f"{config.output_base_path}/TiPo_fold_{fold}_{config.best_model_name}"
                        model.saveModel(this_fold_best_model)
        # all_y_true.append(np.concatenate(y_true))
        # all_y_pred.append(np.concatenate(y_pred))
        # # 计算整体混淆矩阵
        # all_y_true = np.concatenate(all_y_true)
        # all_y_pred = np.concatenate(all_y_pred)
        # conf_matrix = confusion_matrix(all_y_true, all_y_pred)
        # print(conf_matrix)
        # # 可视化混淆矩阵
        # plt.figure(figsize=(8, 6))
        # sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
        # plt.xlabel('Predicted Label')
        # plt.ylabel('True Label')
        # plt.title('DCiPatho')
        # plt.show()
                        #############captum###############
                #         input = torch.tensor(X_val).cuda()
                #         ig = IntegratedGradients(model)
                #         best_att1 = []
                #         best_top1 = []
                #
                #         for i in range(input.shape[0]):
                #             temp1 = input[i, :10952]
                #             temp1 = temp1.unsqueeze(0)
                #             #                         print(temp1.shape)
                #             #                         print(temp2.shape)
                #             att1 = ig.attribute(inputs=temp1.float(), target=0, n_steps=1,
                #                                       return_convergence_delta=False)
                #
                #             #                         print(att1.max())
                #             #                         print(att1.shape)
                #
                #             top1, index1 = torch.topk(att1, 10, largest=True, sorted=True, out=None)
                #
                #             print(top1)
                #             print(index1)
                #             att1 = att1.squeeze(0).tolist()
                #             best_att1.append(att1)
                #             index1 = index1.squeeze(0).tolist()
                #             print(index1)
                #             best_top1.append(index1)
                #         best_att1 = np.array(best_att1)
                #         best_top1 = np.array(best_top1)
                #         print(best_att1.shape)
                #         print(best_top1.shape)
                #
                # np.savetxt('att1.csv', best_att1, delimiter=",")
                # np.savetxt('top1.csv', best_top1, delimiter=",")
    # print(this_fold_best_model)
    # test_best_model(X_test, y_test, this_fold_best_model)
    # print(f"Validation Results:")
    # print(f"ROC: {sum(val_roc) / n_splits:.4f}")
    # print(f"ACC: {sum(val_acc) / n_splits:.4f}")
    # print(f"F1: {sum(val_f1) / n_splits:.4f}")
    # print(f"MCC: {sum(val_mcc) / n_splits:.4f}")


def train_and_eval(X_train, X_val, y_train, y_val):
    print('use cuda?', torch.cuda.is_available())
    best_acc = 0
    val_acc = []
    # early_stopping = EarlyStopping(patience=patience, verbose=True)
    train_dataset = Data.TensorDataset(torch.tensor(X_train).float(), torch.tensor(y_train).float())
    model = DCiPatho()
    # model = FiBiNET(d_numerical=config.fibi_nums, categories=None,
    #         d_embed=config.demd_s, mlp_layers=[128, 64, 32], mlp_dropout=0.25,
    #         reduction_ratio=3,
    #         bilinear_type="field_all",
    #         n_classes=1)
    # model = DCiPatho2()
    # model = svm.SVC(gamma='scale', C=1.0, decision_function_shape='ovr', kernel='rbf')
    model = model.cuda()
    print(model)
    # ig = IntegratedGradients(model)

    ####################################################################################
    # train model
    ####################################################################################

    trainer = Trainer(model=model)
    trainer.use_cuda()
    val_data, y_val = torch.tensor(X_val).cuda(), torch.tensor(y_val).cuda()
    data_loader = DataLoader(dataset=train_dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)

    train_loss = []
    for epoch in range(config.num_epoch):
        print('-' * 20 + ' Epoch {} starts '.format(epoch) + '-' * 20)
        trainer._train_an_epoch(data_loader, epoch, train_loss)

        ####################################################################################
        # test
        ###################################################################################
        if epoch >= 150:
            model.eval()
            torch.cuda.empty_cache()
            # y_pred_probs = (torch.tensor(test_data).float())
            print('model on validation set...')

            with torch.no_grad():
                # y_pred_probs = model(val_data.float())
                # # y_pred_probs = y_pred_probs[0]
                # y_pred = torch.where(y_pred_probs > 0.5, torch.ones_like(y_pred_probs), torch.zeros_like(y_pred_probs))
                y_pred_probs = model(val_data.float())
                inde, y_pred = y_pred_probs.topk(1, dim=1)
                this_acc = acc(y_val, y_pred)
                val_acc.append(this_acc)
                precision, recall, f1 = precision_recall_fscore_support(y_val.cpu(), y_pred.cpu(), average='macro')[:-1]
                if this_acc > best_acc:
                    print('best ACC on validation set:', this_acc)
                    best_acc = this_acc
                    best_precision=precision
                    best_f1=f1
                    best_recall=recall
                    # model.save(model_name)
                    #model.saveModel(config.output_base_path + str(this_acc)[:5] + config.best_model_name)
                    model.saveModel(config.output_base_path + config.best_model_name)
    # save
    # if config.save_model:
    #     trainer.save()
    # show
    # save_res(test_acc, test_roc, test_f1, test_mcc)
    print('acc:', best_acc)
    print('f1:', best_f1)
    print('auc:', best_precision)
    print('mcc:', best_recall)
    return model
    # attributions = ig.attribute(torch.tensor(X_train).to(config.device_id))
    #
    # print(attributions)
def metaipo(X_train, X_test, y_train, y_test, output_file):
    # 初始化并训练模型
    ec_dfr = RandomForestClassifier(n_estimators=512, random_state=128)
    ec_dfr.fit(X_train, y_train)

    # 预测并评估
    y_pred = ec_dfr.predict(X_test)
    y_pred_proba = ec_dfr.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, average='weighted')
    precision = precision_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"EC-DFR - 准确率: {acc}, 召回率: {recall}, 精确率: {precision}, F1值: {f1}")

    # 保存真实标签和预测分数到CSV
    result_df = pd.DataFrame(y_pred_proba, columns=[f'Class_{i}_Score' for i in range(y_pred_proba.shape[1])])
    result_df['True_Label'] = y_test
    result_df['Predicted_Label'] = y_pred

    result_df.to_csv(output_file, index=False)
    print(f"结果已保存到 {output_file}")
def EC_DFR(X_train, X_test, y_train, y_test, output_file):
    # 初始化并训练模型
    ec_dfr = RandomForestClassifier(n_estimators=500, random_state=42)
    ec_dfr.fit(X_train, y_train)

    # 预测并评估
    y_pred = ec_dfr.predict(X_test)
    y_pred_proba = ec_dfr.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, average='weighted')
    precision = precision_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"EC-DFR - 准确率: {acc}, 召回率: {recall}, 精确率: {precision}, F1值: {f1}")

    # 保存真实标签和预测分数到CSV
    result_df = pd.DataFrame(y_pred_proba, columns=[f'Class_{i}_Score' for i in range(y_pred_proba.shape[1])])
    result_df['True_Label'] = y_test
    result_df['Predicted_Label'] = y_pred

    result_df.to_csv(output_file, index=False)
    print(f"结果已保存到 {output_file}")
def Bac(X_train, X_test, y_train, y_test, output_file):
    # 初始化并训练模型
    ec_dfr = RandomForestClassifier(n_estimators=700, random_state=64)
    ec_dfr.fit(X_train, y_train)

    # 预测并评估
    y_pred = ec_dfr.predict(X_test)
    y_pred_proba = ec_dfr.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, average='weighted')
    precision = precision_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"EC-DFR - 准确率: {acc}, 召回率: {recall}, 精确率: {precision}, F1值: {f1}")

    # 保存真实标签和预测分数到CSV
    result_df = pd.DataFrame(y_pred_proba, columns=[f'Class_{i}_Score' for i in range(y_pred_proba.shape[1])])
    result_df['True_Label'] = y_test
    result_df['Predicted_Label'] = y_pred

    result_df.to_csv(output_file, index=False)
    print(f"结果已保存到 {output_file}")
def iPo_svm(X_train, X_test, y_train, y_test, output_file):
    # 初始化并训练模型
    ec_dfr = SVC(probability=True, random_state=42)
    ec_dfr.fit(X_train, y_train)

    # 预测并评估
    y_pred = ec_dfr.predict(X_test)
    y_pred_proba = ec_dfr.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, average='weighted')
    precision = precision_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"EC-DFR - 准确率: {acc}, 召回率: {recall}, 精确率: {precision}, F1值: {f1}")

    # 保存真实标签和预测分数到CSV
    result_df = pd.DataFrame(y_pred_proba, columns=[f'Class_{i}_Score' for i in range(y_pred_proba.shape[1])])
    result_df['True_Label'] = y_test
    result_df['Predicted_Label'] = y_pred

    result_df.to_csv(output_file, index=False)
    print(f"结果已保存到 {output_file}")
def PaPr(X_train, X_test, y_train, y_test, output_file):
    # 初始化并训练模型
    ec_dfr = SVC(probability=True, random_state=64)
    ec_dfr.fit(X_train, y_train)

    # 预测并评估
    y_pred = ec_dfr.predict(X_test)
    y_pred_proba = ec_dfr.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, average='weighted')
    precision = precision_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"EC-DFR - 准确率: {acc}, 召回率: {recall}, 精确率: {precision}, F1值: {f1}")

    # 保存真实标签和预测分数到CSV
    result_df = pd.DataFrame(y_pred_proba, columns=[f'Class_{i}_Score' for i in range(y_pred_proba.shape[1])])
    result_df['True_Label'] = y_test
    result_df['Predicted_Label'] = y_pred

    result_df.to_csv(output_file, index=False)
    print(f"结果已保存到 {output_file}")
def Ada(X_train, X_test, y_train, y_test, output_file):
    # 初始化并训练模型
    ec_dfr = AdaBoostClassifier(n_estimators=100, random_state=42)
    ec_dfr.fit(X_train, y_train)

    # 预测并评估
    y_pred = ec_dfr.predict(X_test)
    y_pred_proba = ec_dfr.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, average='weighted')
    precision = precision_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"EC-DFR - 准确率: {acc}, 召回率: {recall}, 精确率: {precision}, F1值: {f1}")

    # 保存真实标签和预测分数到CSV
    result_df = pd.DataFrame(y_pred_proba, columns=[f'Class_{i}_Score' for i in range(y_pred_proba.shape[1])])
    result_df['True_Label'] = y_test
    result_df['Predicted_Label'] = y_pred

    result_df.to_csv(output_file, index=False)
    print(f"结果已保存到 {output_file}")
def XG(X_train, X_test, y_train, y_test, output_file):
    # 初始化并训练模型
    ec_dfr = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='mlogloss')
    ec_dfr.fit(X_train, y_train)

    # 预测并评估
    y_pred = ec_dfr.predict(X_test)
    y_pred_proba = ec_dfr.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, average='weighted')
    precision = precision_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"EC-DFR - 准确率: {acc}, 召回率: {recall}, 精确率: {precision}, F1值: {f1}")

    # 保存真实标签和预测分数到CSV
    result_df = pd.DataFrame(y_pred_proba, columns=[f'Class_{i}_Score' for i in range(y_pred_proba.shape[1])])
    result_df['True_Label'] = y_test
    result_df['Predicted_Label'] = y_pred

    result_df.to_csv(output_file, index=False)
    print(f"结果已保存到 {output_file}")
def iPo_svm1(X_train, X_test, y_train, y_test, output_file):
    # 初始化并训练模型
    ec_dfr = SVC(kernel='linear', C=1.0, probability=True, random_state=42)

    # 使用并行计算加速训练
    with parallel_backend('threading'):
        ec_dfr.fit(X_train, y_train)

    # 预测并评估
    y_pred = ec_dfr.predict(X_test)
    y_pred_proba = ec_dfr.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, average='weighted')
    precision = precision_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"EC-DFR - 准确率: {acc}, 召回率: {recall}, 精确率: {precision}, F1值: {f1}")

    # 保存真实标签和预测分数到CSV
    result_df = pd.DataFrame(y_pred_proba, columns=[f'Class_{i}_Score' for i in range(y_pred_proba.shape[1])])
    result_df['True_Label'] = y_test
    result_df['Predicted_Label'] = y_pred

    result_df.to_csv(output_file, index=False)
    print(f"结果已保存到 {output_file}")
def iPo_svm2(X_train, X_test, y_train, y_test, output_file):
    # 初始化并训练模型
    ec_dfr = SVC(kernel='linear', C=1.0, probability=True, random_state=64)

    # 使用并行计算加速训练
    with parallel_backend('threading'):
        ec_dfr.fit(X_train, y_train)

    # 预测并评估
    y_pred = ec_dfr.predict(X_test)
    y_pred_proba = ec_dfr.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, average='weighted')
    precision = precision_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"EC-DFR - 准确率: {acc}, 召回率: {recall}, 精确率: {precision}, F1值: {f1}")

    # 保存真实标签和预测分数到CSV
    result_df = pd.DataFrame(y_pred_proba, columns=[f'Class_{i}_Score' for i in range(y_pred_proba.shape[1])])
    result_df['True_Label'] = y_test
    result_df['Predicted_Label'] = y_pred

    result_df.to_csv(output_file, index=False)
    print(f"结果已保存到 {output_file}")
def test_best_model(x_test, y_test, model_path):
    model = DCiPatho()
    # model = linear_senet()
    model.cuda()
    print('loading best model:', model_path)
    model.load_state_dict(torch.load(model_path))
    test_data, y_test = torch.tensor(x_test).float().cuda(), torch.tensor(y_test).float().cuda()
    model.eval()
    with torch.no_grad():
        y_pred_probs = model(test_data)
        # y_pred = torch.where(y_pred_probs > 0.5, torch.ones_like(y_pred_probs), torch.zeros_like(y_pred_probs))
        inde, y_pred = y_pred_probs.topk(1, dim=1)
        accuracy = acc(y_test.cpu(), y_pred.cpu())
        # ROC = roc(y_test.cpu(), y_pred.cpu())
        # f1 = F1(y_test.cpu(), y_pred.cpu())
        # MCC = mcc(y_test.cpu(), y_pred.cpu())
        precision, recall, f1 = precision_recall_fscore_support(y_test.cpu(), y_pred.cpu(), average='macro')[:-1]

        print('test acc:', accuracy)
        print('test precision:', precision)
        print('test recall:', recall)
        print('test f1:', f1)
def test_best_model1(x_test, y_test, model_path, output_file='test_results.csv'):
    model = DCiPatho()
    # model = linear_senet()
    model.cuda()
    print('loading best model:', model_path)
    model.load_state_dict(torch.load(model_path))
    test_data, y_test = torch.tensor(x_test).float().cuda(), torch.tensor(y_test).float().cuda()
    model.eval()
    with torch.no_grad():
        y_pred_probs = model(test_data)
        # y_pred = torch.where(y_pred_probs > 0.5, torch.ones_like(y_pred_probs), torch.zeros_like(y_pred_probs))
        inde, y_pred = y_pred_probs.topk(1, dim=1)
        accuracy = acc(y_test.cpu(), y_pred.cpu())
        # ROC = roc(y_test.cpu(), y_pred.cpu())
        # f1 = F1(y_test.cpu(), y_pred.cpu())
        # MCC = mcc(y_test.cpu(), y_pred.cpu())
        precision, recall, f1 = precision_recall_fscore_support(y_test.cpu(), y_pred.cpu(), average='macro')[:-1]

        print('test acc:', accuracy)
        print('test precision:', precision)
        print('test recall:', recall)
        print('test f1:', f1)

        # Save true labels and predicted probabilities
        with open(output_file, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['True_Label', 'Predicted_Prob_0', 'Predicted_Prob_1', 'Predicted_Prob_2'])
            for true_label, pred_prob in zip(y_test.cpu().numpy(), y_pred_probs.cpu().numpy()):
                writer.writerow([true_label] + list(pred_prob))

    return accuracy, precision, recall, f1
# def artplt():
#     lis1 = config.wei[:32]
#     plt.title("data analyze")
#     plt.xlabel("height")
#     plt.ylabel("rate")
#     plt.show()

def train_svm(X_train, X_test, y_train, y_test):
    X_train, X_test, y_train, y_test = torch.tensor(X_train).float().cpu(), torch.tensor(
        X_test).float().cpu(), torch.tensor(y_train).float().cpu(), torch.tensor(y_test).float().cpu()
    predictor = svm.SVC(gamma='scale', C=1.0, decision_function_shape='ovr', kernel='rbf')

    predictor.fit(X_train, y_train)
    predict_label = predictor.predict(X_test)
    predict_label = torch.tensor(predict_label).float().cpu()

    train_accuracy = predictor.score(X_train, y_train)
    test_accuracy = predictor.score(X_test, y_test)
    print("训练集acc:", train_accuracy)
    print("测试集acc:", test_accuracy)

    # 计算精确度、召回率和 F1 分数
    precision = precision_score(y_test, predict_label, average='weighted')
    recall = recall_score(y_test, predict_label, average='weighted')
    f1 = 2 * (precision * recall) / (precision + recall)

    print("精确度:", precision)
    print("召回率:", recall)
    print("F1 分数:", f1)

    # 输出更详细的分类报告
    print("分类报告:")
    print(classification_report(y_test, predict_label))


def show(model, testData, trainData):
    # testData = testData.cpu()
    # trainData = trainData.cpu()
    ig = IntegratedGradients(model)
    # ig_nt = NoiseTunnel(ig)
    # dl = DeepLift(model)
    # gs = GradientShap(model)
    # fa = FeatureAblation(model)

    ig_attr_test = ig.attribute(testData[:40,:],target=0,n_steps=100)
    # ig_nt_attr_test = ig_nt.attribute(testData)
    # dl_attr_test = dl.attribute(testData)
    # gs_attr_test = gs.attribute(testData, trainData)
    # fa_attr_test = fa.attribute(testData)
    # prepare attributions for visualization
    print(ig_attr_test.shape)


    # feature_names = ['AAA', 'AAC', 'AAG', 'AAT', 'ACA', 'ACC', 'ACG', 'ACT', 'AGA', 'AGC', 'AGG', 'ATA', 'ATC',
    #                  'ATG', 'CAA', 'CAC', 'CAG', 'CCA', 'CCC', 'CCG', 'CGA', 'CGC', 'CTA', 'CTC',
    #                  'GAA', 'GAC', 'GCA','GCC','GGA', 'GTA', 'TAA', 'TCA']
    # x_axis_data = np.arange(X_test.shape[1])
    # x_axis_data_labels = list(map(lambda idx: feature_names[idx], x_axis_data))

    ig_attr_test_sum= ig_attr_test.detach().cpu().numpy().sum(0)
    # ig_attr_test_norm_sum = ig_attr_test_sum / np.linalg.norm(ig_attr_test_sum, ord=1)
    abcd, index = torch.topk(torch.tensor(ig_attr_test_sum), k=20)
    print(abcd)
    print("###########")
    print(index)
    # ig_nt_attr_test_sum = ig_nt_attr_test.detach().numpy().sum(0)
    # ig_nt_attr_test_norm_sum = ig_nt_attr_test_sum / np.linalg.norm(ig_nt_attr_test_sum, ord=1)
    #
    # dl_attr_test_sum = dl_attr_test.detach().numpy().sum(0)
    # dl_attr_test_norm_sum = dl_attr_test_sum / np.linalg.norm(dl_attr_test_sum, ord=1)
    #
    # gs_attr_test_sum = gs_attr_test.detach().numpy().sum(0)
    # gs_attr_test_norm_sum = gs_attr_test_sum / np.linalg.norm(gs_attr_test_sum, ord=1)
    #
    # fa_attr_test_sum = fa_attr_test.detach().numpy().sum(0)
    # fa_attr_test_norm_sum = fa_attr_test_sum / np.linalg.norm(fa_attr_test_sum, ord=1)
    #
    # lin_weight = model.lin1.weight[0].detach().numpy()
    # y_axis_lin_weight = lin_weight / np.linalg.norm(lin_weight, ord=1)
    #
    # width = 0.14
    # legends = ['Int Grads', 'Int Grads w/SmoothGrad', 'DeepLift', 'GradientSHAP', 'Feature Ablation', 'Weights']
    #
    # plt.figure(figsize=(20, 10))
    #
    # ax = plt.subplot()
    # ax.set_title('Comparing input feature importances across multiple algorithms and learned weights')
    # ax.set_ylabel('Attributions')
    #
    # FONT_SIZE = 16
    # plt.rc('font', size=FONT_SIZE)  # fontsize of the text sizes
    # plt.rc('axes', titlesize=FONT_SIZE)  # fontsize of the axes title
    # plt.rc('axes', labelsize=FONT_SIZE)  # fontsize of the x and y labels
    # plt.rc('legend', fontsize=FONT_SIZE - 4)  # fontsize of the legend
    #
    # ax.bar(x_axis_data, ig_attr_test_norm_sum, width, align='center', alpha=0.8, color='#eb5e7c')
    # # ax.bar(x_axis_data + width, ig_nt_attr_test_norm_sum, width, align='center', alpha=0.7, color='#A90000')
    # # ax.bar(x_axis_data + 2 * width, dl_attr_test_norm_sum, width, align='center', alpha=0.6, color='#34b8e0')
    # # ax.bar(x_axis_data + 3 * width, gs_attr_test_norm_sum, width, align='center', alpha=0.8, color='#4260f5')
    # # ax.bar(x_axis_data + 4 * width, fa_attr_test_norm_sum, width, align='center', alpha=1.0, color='#49ba81')
    # ax.bar(x_axis_data + 5 * width, y_axis_lin_weight, width, align='center', alpha=1.0, color='grey')
    # ax.autoscale_view()
    # plt.tight_layout()
    #
    # ax.set_xticks(x_axis_data + 0.5)
    # ax.set_xticklabels(x_axis_data_labels)

    # plt.legend(legends, loc=3)
    # plt.show()

# def config_set():
#     config = {
#         # 1. combine fna
#         # 'fasta_path': r'D:\dataset\new_nonpatho',
#         # 'combined_file': '../data/pathogen0326.fasta',
#         # 'patho': r'E:\combine\clf\pathogenall.fna',
#         # 'nopatho': r'E:\combine\clf\nopathogenall.fna',
#         # 2.cal kmer freqs
#         'num_procs': 6,
#         'ks': [3, 4, 5, 6, 7],
#         'freqs_file': 'output/combined_freqs.csv',
#         'combined_file': 'output/combined.fna',
#         # 'best_model_name': 'fold_1_cv5_best_k3-7_model.pt'
#     }
#     return config
#
# def DataPreprocess_6(path):
#     patho = pd.read_csv(path, header=None)
#     names = []
#     for i in range(patho.shape[1]):
#         names.append('F' + str(i))
#     patho.columns = names
#     # nonpatho = pd.read_csv(config.nonpatho_path)
#     # nonpatho.columns = names
#     print('read csv over')
#     # train_df = pd.concat((patho, nonpatho))
#     print(patho.shape)
#     # labels = np.concatenate((np.zeros(patho.shape[0]), np.ones(nonpatho.shape[0])))
#     scaler = StandardScaler().fit(patho)
#     scaled = scaler.transform(patho)
#     X = scaled
#     return X
#
# COnfig = config_set()
# def predict():
#     model = DCiPatho()
#     model.load_state_dict(torch.load('./result/fold_1_best_model.pt'))
#     torch.no_grad()
#     # combine('temp_data', COnfig['combined_file'])
#     # print('calculate kmer freqs..')
#     # names = cal.cal_main(config)
#     # X = DataPreprocess_6(COnfig['freqs_file'])
#     # X = torch.tensor(X).float()
#
#     x = DataPreprocess_6(r'./ces.csv')
#     X = torch.tensor(x).float()
#     y_pred_probs = model(X)
#
#     y_pred = y_pred_probs.detach().cpu().numpy().tolist()
#     # y_pred = y_pred.cpu().numpy().tolist()
#     print('my_prediction', y_pred)
def predict(X, model_path,group_number):
    model = DCiPatho()
    model.cuda()
    print('loading best model:', model_path)
    model.load_state_dict(torch.load(model_path))
    test_data = torch.tensor(X).float().cuda()
    model.eval()
    with torch.no_grad():
        y_pred_probs = model(test_data.float())
        inde, y_pred = y_pred_probs.topk(1, dim=1)
        # y_pred = torch.where(y_pred_probs > 0.5, torch.ones_like(y_pred_probs), torch.zeros_like(y_pred_probs))
    df = pd.DataFrame({'Predicted Labels': y_pred.cpu().numpy()[:, 0]})
    # 保存 DataFrame 到 CSV 文件
    df.to_csv('gbtk_pred_' + str(group_number) + '.csv', index=False)
def data_process(group_number):
    data = np.load(f'./data/group_{group_number}.npy')
    print('data numbers:', data.shape[0])
    scaler = StandardScaler().fit(data)
    scaled = scaler.transform(data)
    X = scaled
    return X
# if __name__ == "__main__":

    # X_train, X_test, y_train, y_test = DataPreprocess_svm()
    # train_svm(X_train, X_test, y_train, y_test)
    # for group_number in range(1, 2):
    #     X = data_process(group_number)
    #     model_path = f'./result/fold_3_best_model.pt'  # 模型路径根据实际情况调整
    #     predict(X, model_path,group_number)
# def select_features(X_train, X_test, y_train, y_test):
#     selected_features = set()
#     best_accuracy = 0.7
#     best_model = None
#
#     while len(selected_features) < X_train.shape[1]:
#         best_feature = None
#         for feature in range(X_train.shape[1]):
#             print(feature)
#             if feature not in selected_features:
#                 temp_selected_features = list(selected_features) + [feature]
#                 X_train_subset = X_train[:, temp_selected_features]
#                 X_test_subset = X_test[:, temp_selected_features]
#
#                 # 训练模型并评估性能
#                 accuracy = train_and_evaluate_model(X_train_subset, y_train, X_test_subset, y_test)
#
#                 if best_feature is None or accuracy > best_accuracy:
#                     best_accuracy = accuracy
#                     best_feature = feature
#         if best_feature is not None:
#             selected_features.add(best_feature)
#             print("Selected Feature:", best_feature, "| Accuracy:", best_accuracy)
#         else:
#             break
#         print(len(selected_features))
#     print("Final Selected Features:", selected_features)
#     return selected_features
# def train_and_evaluate_model(X_train_subset, y_train, X_test_subset, y_test):
#     # 使用选定的特征子集训练模型并评估性能
#     model = svm.SVC(gamma='scale', C=1.0, decision_function_shape='ovr', kernel='rbf')
#     model.fit(X_train_subset, y_train)
#     y_pred = model.predict(X_test_subset)
#     accuracy = accuracy_score(y_test, y_pred)
#     return accuracy
def iProbiotic(X, labels):
    # selected_indices = list(range(0, 100)) + list(range(6000, 6100)) + list(range(27000, 27100))
    #
    # X=X[selected_indices]
    # labels=labels[selected_indices]

    # 使用 F-score 进行特征选择
    k_best_features = 500 # 选择最好的n个特征
    selector = SelectKBest(score_func=f_classif, k=k_best_features)
    X_selected = selector.fit_transform(X,labels)

    X_train, X_test, y_train, y_test = train_test_split(X_selected, labels, test_size=config.test_size,
                                                        random_state=config.random_state)
    return X_train, X_test, y_train, y_test
# def train_svm_ipro(select_features):
#     X_train_subset = X_train[:, list(select_features)]
#     X_test_subset = X_test[:, list(select_features)]
#
#     # 训练模型
#     model = svm.SVC(gamma='scale', C=1.0, decision_function_shape='ovr', kernel='rbf')
#     model.fit(X_train_subset, y_train)
#
#     # 使用模型进行预测
#     y_pred = model.predict(X_test_subset)
#
#     # 计算准确率
#     accuracy = accuracy_score(y_test, y_pred)
#
#     # 计算精确率
#     precision = precision_score(y_test, y_pred, average='weighted')
#
#     # 计算召回率
#     recall = recall_score(y_test, y_pred, average='weighted')
#
#     # 计算F1值
#     f1 = f1_score(y_test, y_pred, average='weighted')
#
#     print("Accuracy:", accuracy)
#     print("Precision:", precision)
#     print("Recall:", recall)
#     print("F1 Score:", f1)

def IFS_feature_selection(X_train, X_test, y_train, y_test):
    selected_features = []  # 存储最终选择的特征索引
    best_accuracy = 0.0
    best_features = None

    # 使用随机森林进行特征选择
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    feature_importances = model.feature_importances_
    sorted_features = np.argsort(feature_importances)[::-1]  # 按特征重要性降序排列的特征索引

    # 逐一添加特征并训练模型
    for feature in sorted_features:
        selected_features.append(feature)
        X_train_subset = X_train[:, selected_features]
        X_test_subset = X_test[:, selected_features]

        # 训练模型并评估性能
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        scores = cross_val_score(model, X_train_subset, y_train, cv=10, scoring='accuracy')
        accuracy = np.mean(scores)

        # 如果性能提高，则更新最佳性能和选择的特征
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_features = selected_features.copy()
        else:
            # 如果性能没有提高，则移除最后添加的特征索引
            selected_features.pop()

    return best_features


def train_SVM(X_train, X_test, y_train, y_test, selected_features):
    accuracies = []
    recalls = []
    precisions = []
    f1_scores = []

    for feature in selected_features:
        X_train_subset = X_train[:, :feature + 1]  # 使用排序后的特征逐一相加构造特征子集
        X_test_subset = X_test[:, :feature + 1]

        # 训练 SVM 模型
        model = SVC(kernel='linear')
        model.fit(X_train_subset, y_train)

        # 在测试集上进行预测
        y_pred = model.predict(X_test_subset)

        # 计算模型性能指标
        accuracy = accuracy_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        # 将结果添加到结果列表中
        accuracies.append(accuracy)
        recalls.append(recall)
        precisions.append(precision)
        f1_scores.append(f1)

    return accuracies, recalls, precisions, f1_scores

def bacpacs_train(X_train, X_test, y_train, y_test):


    # 创建随机森林模型并进行训练
    clf = RandomForestClassifier(n_estimators=150, max_depth=15,random_state=64)
    clf.fit(X_train, y_train)

    # 在测试集上进行预测
    y_pred = clf.predict(X_test)

    # 计算准确率
    accuracy = accuracy_score(y_test, y_pred)

    # 计算精确率
    precision = precision_score(y_test, y_pred, average='macro')

    # 计算召回率
    recall = recall_score(y_test, y_pred, average='macro')

    # 计算F1分数
    f1 = f1_score(y_test, y_pred, average='macro')

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
def test_best_model_shap(x_test, y_test, model_path, fold):
    try:
        import shap
    except ImportError as exc:
        raise ImportError("运行 SHAP 分析需要额外安装 shap") from exc

    model = DCiPatho()
    model.cuda()
    print('loading best model:', model_path)
    model.load_state_dict(torch.load(model_path))
    x_test, y_test = x_test[:7000], y_test[:7000]

    # 准备测试数据
    test_data, y_test = torch.tensor(x_test).float().cuda(), torch.tensor(y_test).float().cuda()
    model.eval()

    with torch.no_grad():
        y_pred_probs = model(test_data)
        _, y_pred = y_pred_probs.topk(1, dim=1)
        accuracy = acc(y_test.cpu(), y_pred.cpu())
        precision, recall, f1 = precision_recall_fscore_support(y_test.cpu(), y_pred.cpu(), average='macro')[:-1]

        print('test acc:', accuracy)
        print('test precision:', precision)
        print('test recall:', recall)
        print('test f1:', f1)

    # 计算 SHAP 值
    explainer = shap.GradientExplainer(model, torch.tensor(x_test).float().cuda())
    shap_values = explainer.shap_values(torch.tensor(x_test).float().detach().cuda())

    # 创建目录保存结果
    os.makedirs('./shap_result', exist_ok=True)

    for class_idx in range(4):
        # 提取当前类别的 SHAP 值
        shap_values_class = shap_values[class_idx]

        # 保存 shap_values_class 到 CSV 文件，包含 fold 信息
        shap_values_class_df = pd.DataFrame(shap_values_class)
        shap_values_class_df.to_csv(f'./shap_result/tipo_shap_values_fold_{fold}_class_{class_idx}.csv', index=False)

    print(f"SHAP values for fold {fold} have been successfully saved.")
def test_best_model_shap1(x_test, y_test, model_path, fold):
    model = DCiPatho()
    print('loading best model:', model_path)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))

    # 准备测试数据
    test_data = torch.tensor(x_test).float()
    y_test_tensor = torch.tensor(y_test).float()
    model.eval()

    with torch.no_grad():
        y_pred_probs = model(test_data)
        _, y_pred = y_pred_probs.topk(1, dim=1)
        accuracy = acc(y_test_tensor, y_pred)
        precision, recall, f1 = precision_recall_fscore_support(
            y_test_tensor, y_pred, average='macro')[:-1]

        print('test acc:', accuracy)
        print('test precision:', precision)
        print('test recall:', recall)
        print('test f1:', f1)

    # 计算 SHAP 值
    explainer = shap.GradientExplainer(model, test_data)
    shap_values = explainer.shap_values(test_data)

    # 创建目录保存结果
    os.makedirs('./shap_result', exist_ok=True)

    for class_idx in range(4):
        # 提取当前类别的 SHAP 值
        shap_values_class = shap_values[class_idx]

        # 保存 shap_values_class 到 CSV 文件，包含 fold 信息
        shap_values_class_df = pd.DataFrame(shap_values_class)
        shap_values_class_df.to_csv(
            f'./shap_result/tipo_shap_values_fold_{fold}_class_{class_idx}.csv', index=False)

    print(f"SHAP values for fold {fold} have been successfully saved.")
if __name__ == "__main__":
    # X_train, X_test, y_train, y_test = DataPreprocess_1()
    # bacpacs_train(X_train, X_test, y_train, y_test)
    # data_reprocess_return_xy()
#############
    # X,labels = DataPreprocess()
    # X_train, X_test, y_train, y_test = iProbiotic(X, labels)
    # # 使用迭代特征选择方法选择特征子集
    # selected_features = IFS_feature_selection(X_train, X_test, y_train, y_test)
    # print(selected_features)
    # X_train_subset = X_train[:, selected_features]
    # X_test_subset = X_test[:, selected_features]
    # model = SVC(kernel='linear')
    # model.fit(X_train_subset, y_train)
    # y_pred = model.predict(X_test_subset)
    #
    # # 计算模型性能指标
    # accuracy = accuracy_score(y_test, y_pred)
    # recall = recall_score(y_test, y_pred, average='macro')
    # precision = precision_score(y_test, y_pred, average='macro')
    # f1 = f1_score(y_test, y_pred, average='macro')
    #
    # # 输出性能指标
    # print("Accuracy:", accuracy)
    # print("Recall:", recall)
    # print("Precision:", precision)
    # print("F1 Score:", f1)
    # select_features = select_features(X_train, X_test, y_train, y_test)
    # train_svm_ipro(select_features)
#############################################################

#   X, y = data_reprocess_return_xy()
#   kf = KFold(n_splits=5, shuffle=True)
#   val_roc, val_acc, val_f1, val_mcc = [], [], [], []

#   for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
#       X_train, X_val = X[train_idx], X[val_idx]
#       y_train, y_val = y[train_idx], y[val_idx]

    # 假设你在每个 fold 中有不同的模型文件
       #model_path = f'./result/fold_{fold}_best_model.pt'
#       model_path = './result/TiPo_fold_2_best_model.pt'
    # 调用 `test_best_model_shap` 函数并传递 fold 信息
#       test_best_model_shap(X_val, y_val, model_path, fold)

    train_and_eval_with_cv()
    #X, y = data_reprocess_return_xy()
    #kf = KFold(n_splits=5, shuffle=True)
    #val_roc, val_acc, val_f1, val_mcc = [], [], [], []

    #for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
    #    X_train, X_val = X[train_idx], X[val_idx]
    #    y_train, y_val = y[train_idx], y[val_idx]
       # model_path = f'./result/TiPo_fold_{fold}_best_model.pt'
    #    model_path = f'./result/TiPo_fold_3_best_model.pt'
    #    test_best_model(X_val, y_val, model_path)
        #model_path = './result/per_fold_1_best_model.pt'
        #test_best_model2(X_val, y_val, model_path, fold)
    # X, y = data_reprocess_return_xy()
    # kf = KFold(n_splits=5, shuffle=True)
    # val_roc, val_acc, val_f1, val_mcc = [], [], [], []
    # for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
    #    X_train, X_val = X[train_idx], X[val_idx]
    #    y_train, y_val = y[train_idx], y[val_idx]
    #    model_path = f'./result/TiPo_fold_{fold}_best_model.pt'

#         model_path = './result/Multi_fold_1_best_model.pt'
#         test_best_model(X_val, y_val, model_path)

   # X_train, X_test, y_train, y_test = DataPreprocess()
    # # model = train_and_eval(X_train, X_val, y_train, y_val)
   # EC_DFR(X_train, X_test, y_train, y_test,'./result/EC_DFR.csv')
   # XG(X_train, X_test, y_train, y_test,'./result/XG.csv')
   # Ada(X_train, X_test, y_train, y_test,'./result/Ada.csv')
   # iPo_svm1(X_train, X_test, y_train, y_test,'./result/SVM.csv')
   # metaipo(X_train, X_test, y_train, y_test,'./result/metaiPo.csv')
   # iPo_svm2(X_train, X_test, y_train, y_test,'./result/PaPr.csv')
   # Bac(X_train, X_test, y_train, y_test,'./result/Bac.csv')
    # X_train = torch.tensor(X_train).float().cuda()
    # X_test = torch.tensor(X_test).float().cuda()
    # show(model, X_test, X_train)



    # test_best_model(X_test, y_test, 'D:/Master/Tutorial-for-sequence-based-classification-tasks-main/data1/best_model.pt')
    # artplt()
