import math
import os
import sys
import csv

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
            if len(row) == 4: # Expecting filename, lx, ly, lz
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
    print('angular_errors:', f'{np.mean(angular_errors)} ± {np.std(angular_errors)}')

    return angular_errors


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python calculate_AUC_of_two_csv.py light_gt.csv light_pred.csv")
        sys.exit(1)

    # parse csv
    gt_csv_filepath = sys.argv[1]
    pred_csv_filepath = sys.argv[2]

    gt_data = load_light_vectors_from_csv(gt_csv_filepath)
    pred_data = load_light_vectors_from_csv(pred_csv_filepath)
    assert len(gt_data) == len(pred_data)

    gt_filenames = sorted(list(gt_data.keys()))
    pred_filenames = sorted(list(pred_data.keys()))
    assert gt_filenames == pred_filenames

    gt_light_vectors = np.array([gt_data[f] for f in gt_filenames])
    pred_light_vectors = np.array([pred_data[f] for f in pred_filenames])


    # angular error
    angular_errors = cal_angular_errors(gt_light_vectors, pred_light_vectors)


    # cumulative distribution
    values, bins = np.histogram(angular_errors, bins=180, range = [0, 180])
    cumul = np.cumsum(values)
    tot_sum = np.sum(cumul) / (len(angular_errors) * 180.0)
    print('norm AUC:', tot_sum)


