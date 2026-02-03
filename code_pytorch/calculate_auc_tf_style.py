"""
使用完全相同的TF方式计算AUC
只读取CSV文件，不加载模型
"""
import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
import os
import sys


def load_predictions_csv(filepath):
    """
    加载预测结果CSV
    支持两种格式:
    1. PyTorch: filename,pred_Lx,pred_Ly,pred_Lz,gt_Lx,gt_Ly,gt_Lz,...
    2. TF: filename;Lx;Ly;Lz
    
    返回: (predictions_dict, ground_truth_dict)
    """
    predictions = {}
    ground_truth = {}
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    for i, line in enumerate(lines):
        if i == 0 and ('filename' in line.lower() or 'pred_' in line.lower()):
            # Skip header
            continue
        
        # 尝试逗号分隔（PyTorch格式，包含GT）
        if ',' in line:
            tokens = line.strip().split(',')
            if len(tokens) >= 7:  # filename,pred_Lx,pred_Ly,pred_Lz,gt_Lx,gt_Ly,gt_Lz
                filename = tokens[0]
                try:
                    pred_Lx = float(tokens[1])  # 预测值
                    pred_Ly = float(tokens[2])
                    pred_Lz = float(tokens[3])
                    gt_Lx = float(tokens[4])    # 真值
                    gt_Ly = float(tokens[5])
                    gt_Lz = float(tokens[6])
                    predictions[filename] = np.array([pred_Lx, pred_Ly, pred_Lz], dtype=np.float32)
                    ground_truth[filename] = np.array([gt_Lx, gt_Ly, gt_Lz], dtype=np.float32)
                except ValueError:
                    continue
        else:
            # 尝试分号分隔（TF格式，只有预测）
            tokens = line.strip().replace(',', '.').split(';')
            if len(tokens) >= 4:
                filename = tokens[0]
                try:
                    Lx = float(tokens[1])
                    Ly = float(tokens[2])
                    Lz = float(tokens[3])
                    predictions[filename] = np.array([Lx, Ly, Lz], dtype=np.float32)
                except ValueError:
                    continue
    
    print(f"Loaded {len(predictions)} predictions from {filepath}")
    if len(ground_truth) > 0:
        print(f"Loaded {len(ground_truth)} ground truth from predictions file (already processed)")
    return predictions, ground_truth


def load_ground_truth_csv(filepath, flip=True):
    """
    加载真值CSV
    格式: filename;Lx;Ly;Lz
    
    Args:
        filepath: CSV文件路径
        flip: 是否翻转（训练时翻转了，所以需要翻转才能匹配）
    """
    ground_truth = {}
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        tokens = line.strip().replace(',', '.').split(';')
        if len(tokens) >= 4:
            filename = tokens[0]
            try:
                Lx = float(tokens[1])
                Ly = float(tokens[2])
                Lz = float(tokens[3])
                light_vector = np.array([Lx, Ly, Lz], dtype=np.float32)
                
                if flip:
                    # 翻转以匹配训练时的处理（From Light → To Light）
                    light_vector = -1.0 * light_vector
                
                ground_truth[filename] = light_vector
            except ValueError:
                continue
    
    print(f"Loaded {len(ground_truth)} ground truth from {filepath} (flip={flip})")
    return ground_truth


def calculate_angular_errors_tf_style(pred_dict, gt_dict):
    """
    完全按照TF方式计算角度误差
    只计算预测文件中存在的样本（测试集子集）
    """
    # 只取预测文件中存在的样本
    common_files = set(pred_dict.keys()) & set(gt_dict.keys())
    
    if len(common_files) == 0:
        print("ERROR: No common files found!")
        print(f"Predictions has {len(pred_dict)} files")
        print(f"Ground truth has {len(gt_dict)} files")
        print(f"Sample pred keys: {list(pred_dict.keys())[:3]}")
        print(f"Sample GT keys: {list(gt_dict.keys())[:3]}")
        return None
    
    print(f"\nMatched {len(common_files)} files (test set size)")
    print(f"Predictions total: {len(pred_dict)}")
    print(f"Ground truth total: {len(gt_dict)}")
    
    # 验证第一个样本
    first_file = sorted(common_files)[0]
    print(f"\n验证第一个样本: {first_file}")
    print(f"  Pred: {pred_dict[first_file]}")
    print(f"  GT:   {gt_dict[first_file]}")
    
    # 提取向量（只用预测中存在的）
    pred_vectors = []
    gt_vectors = []
    filenames = []
    
    for filename in sorted(common_files):
        pred_vectors.append(pred_dict[filename])
        gt_vectors.append(gt_dict[filename])
        filenames.append(filename)
    
    pred_vectors = np.array(pred_vectors)
    gt_vectors = np.array(gt_vectors)
    
    print(f"Computing angular errors for {len(filenames)} samples...")
    
    # 完全按照TF代码计算角度误差
    angular_errors = []
    for i in range(len(pred_vectors)):
        norm_prod = np.linalg.norm(pred_vectors[i]) * np.linalg.norm(gt_vectors[i])
        if norm_prod == 0:
            raise ValueError(f"Norm product is zero for {filenames[i]}. Check your input vectors!")
        
        dot_div_norm = np.dot(pred_vectors[i], gt_vectors[i]) / norm_prod
        clamped_value = max(-1.0, min(1.0, dot_div_norm))  # Clamp the value between -1 and 1
        alpha = math.acos(clamped_value)
        
        angular_errors.append(alpha)
    
    angular_errors = np.array(angular_errors) * 180.0 / math.pi
    print(f'\nangular_errors: {np.mean(angular_errors):.2f}° ± {np.std(angular_errors):.2f}°')
    print(f'min: {np.min(angular_errors):.2f}°, max: {np.max(angular_errors):.2f}°')
    print(f'median: {np.median(angular_errors):.2f}°')
    
    return angular_errors, filenames


def calculate_auc_tf_style(angular_errors, save_dir=None):
    """
    完全按照TF方式计算AUC
    """
    # Histogram
    values, bins = np.histogram(angular_errors, bins=180, range=[0, 180])
    
    # Cumulative sum
    cumul = np.cumsum(values)
    
    # TF式AUC计算
    tot_sum = np.sum(cumul) / (len(angular_errors) * 180.0)
    print(f'\nnorm AUC (TF style): {tot_sum:.4f}')
    
    # 保存图表
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        
        # 角度误差分布
        plt.figure()
        plt.title("Angular Error Distribution")
        plt.plot(bins[:-1], values)
        plt.xlabel("Angular Error (degrees)")
        plt.ylabel("Count")
        plt.savefig(os.path.join(save_dir, "angular_error_distribution.jpg"), bbox_inches="tight", dpi=300)
        plt.close()
        
        # 累积分布
        plt.figure()
        plt.title(f"Angular Error Distribution Cumulative, norm AUC: {tot_sum:.3f}")
        plt.plot(bins[:-1], cumul, label="cumulative distribution")
        plt.plot(bins[:-1], np.linspace(0, len(angular_errors), num=len(bins[:-1])), '--', 
                 label="cumulative of uniform distribution")
        plt.xlabel("Angular Error (degrees)")
        plt.ylabel("Cumulative Count")
        plt.legend()
        plt.savefig(os.path.join(save_dir, "angular_error_distribution_cumulative.jpg"), bbox_inches="tight", dpi=300)
        plt.close()
        
        print(f"Plots saved to {save_dir}")
    
    # 计算阈值百分比
    thresholds = [5, 10, 15, 20, 25, 30]
    print("\nThreshold Percentages:")
    for t in thresholds:
        pct = np.mean(angular_errors <= t) * 100
        print(f"  Within {t:2d}°: {pct:5.1f}%")
    
    return tot_sum


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python calculate_auc_tf_style.py <pred.csv> <gt.csv> [save_dir]")
        print("Example: python calculate_auc_tf_style.py test_results/predictions.csv ../dataset/SynthStreetPublic/light.csv test_results")
        sys.exit(1)
    
    pred_csv = sys.argv[1]
    gt_csv = sys.argv[2]
    save_dir = sys.argv[3] if len(sys.argv) > 3 else None
    
    print("="*60)
    print("使用TF方式计算AUC")
    print("="*60)
    
    # 加载预测数据
    pred_dict, _ = load_predictions_csv(pred_csv)
    
    # 加载原始GT并翻转（匹配训练时的处理）
    gt_dict = load_ground_truth_csv(gt_csv, flip=True)
    
    # 计算角度误差
    result = calculate_angular_errors_tf_style(pred_dict, gt_dict)
    if result is None:
        sys.exit(1)
    
    angular_errors, filenames = result
    
    # 计算AUC
    auc_score = calculate_auc_tf_style(angular_errors, save_dir)
    
    print("\n" + "="*60)
    print("计算完成！")
    print("="*60)
