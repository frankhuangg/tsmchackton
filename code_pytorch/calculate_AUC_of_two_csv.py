"""
Calculate AUC between two CSV files (ground truth vs prediction)
"""
import math
import os
import sys
import csv
import argparse
import numpy as np


def load_light_vectors_from_csv(filepath):
    """
    Loads filenames and light vectors from a semicolon-delimited CSV file.
    Expected format: filename;lx;ly;lz
    """
    data = {}
    with open(filepath, 'r', newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile, delimiter=';')
        for row in reader:
            if len(row) == 4:  # Expecting filename, lx, ly, lz
                filename = row[0]
                try:
                    # Convert lx, ly, lz to floats
                    lx, ly, lz = float(row[1]), float(row[2]), float(row[3])
                    data[filename] = np.array([lx, ly, lz], dtype=np.float32)
                except ValueError:
                    print(f"Skipping row due to invalid numeric data: {row}")
            else:
                print(f"Skipping row due to incorrect format: {row}")
    return data


def cal_angular_errors(gt_light_vectors, pred_light_vectors):
    """
    Calculate angular errors between ground truth and predictions
    
    Args:
        gt_light_vectors: Ground truth light vectors (N, 3)
        pred_light_vectors: Predicted light vectors (N, 3)
        
    Returns:
        angular_errors: Angular errors in degrees (N,)
    """
    angular_errors = []
    for i in range(len(pred_light_vectors)):
        norm_prod = np.linalg.norm(pred_light_vectors[i]) * np.linalg.norm(gt_light_vectors[i])
        if norm_prod == 0:
            raise ValueError("Norm product is zero. Check your input vectors!")
        
        dot_div_norm = np.dot(pred_light_vectors[i], gt_light_vectors[i]) / norm_prod
        clamped_value = max(-1.0, min(1.0, dot_div_norm))  # Clamp the value between -1 and 1
        alpha = math.acos(clamped_value)

        angular_errors.append(alpha)

    angular_errors = np.array(angular_errors) * 180.0 / math.pi
    print('Angular errors:', f'{np.mean(angular_errors):.2f} ± {np.std(angular_errors):.2f} degrees')

    return angular_errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Calculate AUC between ground truth and prediction CSV files")
    parser.add_argument("gt_csv", type=str, help="Path to ground truth CSV file")
    parser.add_argument("pred_csv", type=str, help="Path to prediction CSV file")
    
    args = parser.parse_args()

    # Parse CSV files
    gt_csv_filepath = args.gt_csv
    pred_csv_filepath = args.pred_csv

    gt_data = load_light_vectors_from_csv(gt_csv_filepath)
    pred_data = load_light_vectors_from_csv(pred_csv_filepath)
    assert len(gt_data) == len(pred_data), f"Mismatch: GT has {len(gt_data)} samples, Pred has {len(pred_data)} samples"

    gt_filenames = sorted(list(gt_data.keys()))
    pred_filenames = sorted(list(pred_data.keys()))
    assert gt_filenames == pred_filenames, "Filenames don't match between GT and Pred"

    gt_light_vectors = np.array([gt_data[f] for f in gt_filenames])
    pred_light_vectors = np.array([pred_data[f] for f in pred_filenames])

    # Angular error
    angular_errors = cal_angular_errors(gt_light_vectors, pred_light_vectors)

    # Cumulative distribution (AUC calculation)
    values, bins = np.histogram(angular_errors, bins=180, range=[0, 180])
    cumul = np.cumsum(values)
    tot_sum = np.sum(cumul) / (len(angular_errors) * 180.0)
    print(f'Normalized AUC: {tot_sum:.4f}')
