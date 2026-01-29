"""
Preprocess VIDIT dataset - PyTorch version
Generate ground truth CSV and split into train/val/test
"""
import os
import re
import math
import random
import argparse


def create_gt(dataset_path):
    """
    Generate light.csv ground truth file for VIDIT dataset
    
    Args:
        dataset_path: Path to VIDIT dataset folder
    """
    regex_img = r".*\.(png|jpg)$"
    list_imgs = [f for f in os.listdir(dataset_path) if re.search(regex_img, f)]

    cardinal_to_theta_conversion = {
        "E": 0, 
        "NE": math.pi/4, 
        "N": math.pi/2, 
        "NW": 3.0/4.0 * math.pi, 
        "W": math.pi, 
        "SW": 5.0/4.0 * math.pi, 
        "S": 3.0/2.0 * math.pi, 
        "SE": 7.0/4.0 * math.pi
    }

    gt_file = os.path.join(dataset_path, "light.csv")
    with open(gt_file, 'w') as f:
        f.write("\"sep=;\"\n")
        f.write("img_name;theta;phi\n")

        # Generate groundtruth file
        for i, img_name in enumerate(list_imgs):
            print("Image {} of {}".format(i+1, len(list_imgs)))
            tokens = img_name.split("_")
            temp_color = tokens[1]
            direction = tokens[2].split(".")[0]

            theta = cardinal_to_theta_conversion[direction]
            phi = math.pi/4

            f.write(img_name + ";" + str(theta) + ";" + str(phi) + "\n")
    
    print("Done.")


def split(dataset_path, seed=100):
    """
    Split VIDIT dataset into train/val/test
    
    Args:
        dataset_path: Path to VIDIT dataset folder
        seed: Random seed for reproducibility
    """
    train_dir = os.path.join(dataset_path, "train")
    val_dir = os.path.join(dataset_path, "val")
    test_dir = os.path.join(dataset_path, "test")

    if not os.path.exists(train_dir):
        os.makedirs(train_dir)

    if not os.path.exists(val_dir):
        os.makedirs(val_dir)

    if not os.path.exists(test_dir):
        os.makedirs(test_dir)

    # Get list of images
    regex_img = r".*\.(png|jpg)$"
    list_imgs = [f for f in os.listdir(dataset_path) if re.search(regex_img, f)]
    print("Found {} images".format(len(list_imgs)))

    random.seed(seed)
    random.shuffle(list_imgs)

    splits = [int(0.7 * len(list_imgs)), int(0.8 * len(list_imgs))]

    train_imgs = list_imgs[:splits[0]]
    val_imgs = list_imgs[splits[0]:splits[1]]
    test_imgs = list_imgs[splits[1]:]

    print("Train set: {} images".format(len(train_imgs)))
    print("Val set: {} images".format(len(val_imgs)))
    print("Test set: {} images".format(len(test_imgs)))

    for i in range(len(train_imgs)):
        os.rename(os.path.join(dataset_path, train_imgs[i]), os.path.join(train_dir, train_imgs[i]))

    for i in range(len(val_imgs)):
        os.rename(os.path.join(dataset_path, val_imgs[i]), os.path.join(val_dir, val_imgs[i]))

    for i in range(len(test_imgs)):
        os.rename(os.path.join(dataset_path, test_imgs[i]), os.path.join(test_dir, test_imgs[i]))

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess VIDIT dataset")
    parser.add_argument("-d", "--dataset_path", type=str, required=True,
                       help="Path to VIDIT dataset folder")
    parser.add_argument("--create_gt", action="store_true",
                       help="Create ground truth CSV file")
    parser.add_argument("--split", action="store_true",
                       help="Split into train/val/test")
    parser.add_argument("-s", "--seed", type=int, default=100,
                       help="Random seed for split")
    
    args = parser.parse_args()
    
    if args.create_gt:
        create_gt(args.dataset_path)
    
    if args.split:
        split(args.dataset_path, args.seed)
    
    if not args.create_gt and not args.split:
        print("Please specify --create_gt or --split")
