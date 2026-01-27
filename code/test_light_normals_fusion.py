

import math
import re
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import Image
# import cv2
import argparse
import os
import csv
from models.fusion_network import get_fusion_net
import matplotlib.pyplot as plt

from DataLoader import Data_loader


def read_gt_light(light_gt_path):

    gt_light = {}
    with open(light_gt_path) as f:
        lines = f.readlines()

    for line in lines[2:]:
        tokens = line.split(";")
        name = tokens[0]
        theta = float(tokens[1])
        phi = float(tokens[2])
        Ly = math.sin(phi)
        Lx = math.cos(phi) * math.cos(theta)
        Lz = math.cos(phi) * math.sin(theta)
        
        gt_light[name] = [Lx,Ly,Lz]

    return gt_light



# preprocess input image for network
# img: PIL image
def preprocess_input(img, img_size=None):

    pil_img = Image.fromarray(img)

    if img_size != None:
        pil_img = pil_img.resize(img_size[::-1]) # resize method need size as (Width, Height)

    x = np.array(pil_img, dtype = np.float32)
    
    # ignore alpha channel
    if(x.shape[-1] == 4):
        x = x[...,:-1]
    generator_preprocess = ImageDataGenerator(rescale=1./255)
    x = generator_preprocess.standardize(x)
    return x

# Note: This functionality requires the 'opencv-python' package. Please execute 'pip install opencv-python'
# and uncomment the 'import cv2' line to enable the relevant features.
def evaluate(model, data_dir, img_size, gt_light_path, save_path = None):

    # read groundtruth light angles
    gt_light = read_gt_light(gt_light_path)

    # dictionary img_name -> [gt_angle_rad, model_angle_rad]
    predictions = {}

    cont = 0

    pixel_factor = 50

    if save_path and not os.path.exists(save_path):
        os.makedirs(save_path)

    regex_img = r".*\.(png|jpg)$"
    list_imgs = [f for f in os.listdir(data_dir) if re.search(regex_img,f)]

    print("found {} images".format(len(list_imgs)))

    for i, img_name in enumerate(list_imgs):

        print("processing img {} of {}".format(i+1, len(list_imgs)))

        #read image
        img = np.array(Image.open(os.path.join(data_dir, img_name)))
        
        # preprocess
        x = preprocess_input(img, img_size = img_size)

        # predict
        out = model.predict(np.expand_dims(x, axis = 0))
        L_hat = out[0][0]
        
        # groundtruth
        L = gt_light[img_name]

        predictions[img_name] = [L, L_hat] # per passsare da array di un elemento ad elemneto semplice

        if save_path:
            start = (int(img.shape[1] / 2), int(img.shape[0] / 2))
            end = (start[0] + int(pixel_factor * L[0]), start[1] - int(pixel_factor * L[1]))
            end_pred = (start[0] + int(pixel_factor * L_hat[0]), start[1] - int(pixel_factor * L_hat[1]))

            cv2.arrowedLine(img, start, end, (0, 255, 0), thickness = 2)
            cv2.arrowedLine(img, start, end_pred, (255, 255, 0), thickness = 2)

            Image.fromarray(img).save(os.path.join(save_path, img_name))
        
        cont+=1

    return predictions


def evaluate_fast(model, test_dir, img_size, gt_path, batch_size):  # NOTE: This function does not save images and use DataLoader to speed up.
    model_output_names = ['L', 'L_img']
    batch_size = batch_size
    portion = 1
    
    test_loader = Data_loader(batch_size, test_dir, gt_path, img_size=img_size, model_output_names=model_output_names, is_test=True)

    # predicting
    predict_steps = test_loader.N_samples() // batch_size
    if test_loader.N_samples() % batch_size != 0:
        predict_steps += 1

    all_predictions = model.predict(
        test_loader,
        steps=predict_steps,
        workers=16,
        use_multiprocessing=True,
        verbose=1
    )

    L_predictions = all_predictions[0]
    L_gts = test_loader.get_ground_truth()

    # prepare return
    predictions = {}
    for L, L_hat, img_name in zip(L_gts, L_predictions, test_loader.list_imgs):
        predictions[img_name] = [L, L_hat]

    return predictions, test_loader.list_imgs


parser = argparse.ArgumentParser(description = "Script for training and testing 3d outdoor light direction estimation based on physical illumination model and deep learning")
                   
parser.add_argument("-d", "--dataset_folder", type=str, help="base dataset folder (must contain train, test, val folders).", required=True)
parser.add_argument("-p", "--pretrained_weights", type=str, help="path to pretrained weights file", required=False, default=None)
parser.add_argument("-s", "--save_path", type=str, help="path where the image predictions will be saved", required=False, default=None)
parser.add_argument("-b", "--batch_size", type=int, help="batch size", required=False, default=64)
parser.add_argument("-g", "--gt_file", type=str,
                    help="Filename for the ground truth data. Defaults to 'light_out.csv' within dataset_folder. Can be set to 'None' to explicitly disable.",
                    default="light_out.csv")
args = parser.parse_args()


# parse arguments
dataset_path = args.dataset_folder
gt_path = None
if args.gt_file is not None and args.gt_file.lower() != 'none':
    gt_path = os.path.join(dataset_path, args.gt_file)

pretrained_weights = args.pretrained_weights
save_path = args.save_path
batch_size = args.batch_size


test_dir = os.path.join(dataset_path, "test")


if save_path is not None and not os.path.exists(save_path):
    os.makedirs(save_path)

model = get_fusion_net(pretrained_weights_file = pretrained_weights)

model_output_names = ['L', 'L_img']
losses = {model_output_names[0]: 'mean_absolute_error', model_output_names[1]: 'mean_squared_error'}

# define weight for each loss
lossWeights = {model_output_names[0]: 1.0, model_output_names[1]: 1.0}

# compile model
model.compile(loss=losses, loss_weights=lossWeights, optimizer='adam', metrics=["accuracy"])

img_size = (144,256)
# predictions = evaluate(model, test_dir, img_size, gt_path, save_path=save_path)
predictions, pred_imgs = evaluate_fast(model, test_dir, img_size, gt_path, batch_size)

pred_light_vectors = np.array([predictions[img_name][1] for img_name in predictions.keys()])
print('pred_light_vectors:', pred_light_vectors.shape)


# dump predictions to csv
output_filename = 'light_pred.csv'
with open(os.path.join(save_path, output_filename), 'w', newline='', encoding='utf-8') as csvfile:
    csv_writer = csv.writer(csvfile, delimiter=';')
    
    for filename, light_vector in zip(pred_imgs, pred_light_vectors):
        lx, ly, lz = light_vector
        csv_writer.writerow([filename, f"{lx:.4f}", f"{ly:.4f}", f"{lz:.4f}"])

print(f"Predictions successfully dumped to {output_filename}")


if gt_path is not None:
    gt_light_vectors = np.array([predictions[img_name][0] for img_name in predictions.keys()])
    print('gt_light_vectors:', gt_light_vectors.shape)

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


    plot_dir = os.path.join(save_path, "plots")
    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)

    plt.title("angular error distribution")
    values, bins = np.histogram(angular_errors, bins=180, range = [0, 180])
    plt.plot(bins[:-1],values)
    plt.savefig(os.path.join(plot_dir,"angular_error_distribution.jpg"), bbox_inches="tight", dpi=600)
    # plt.show()
    plt.close()

    # cumulative distribution
    values, bins = np.histogram(angular_errors, bins=180, range = [0, 180])
    cumul = np.cumsum(values)
    tot_sum = np.sum(cumul) / (len(angular_errors) * 180.0)
    print('norm AUC:', tot_sum)

    plt.title("angular error distribution cumulative, norm AUC: {:6.3f}".format(tot_sum))

    plt.plot(bins[:-1], cumul, label="cumulative of prediction error distribution")
    plt.plot(bins[:-1], np.linspace(0, len(angular_errors), num=len(bins[:-1])), '--', label="cumulative of uniform distribution")
    plt.legend()

    plt.savefig(os.path.join(plot_dir,"angular_error_distribution_cumulative.jpg"), bbox_inches="tight", dpi=600)
    # plt.show()
    plt.close()

