"""
Preprocess SynthOutdoor dataset - PyTorch version
Split images into train/val/test folders
"""
import os
import re
import random
import argparse


def preprocess_synthoutdoor(dataset_path, seed=101):
    """
    Split SynthOutdoor dataset into train/val/test
    
    Args:
        dataset_path: Path to SynthOutdoor/images folder
        seed: Random seed for reproducibility
    """
    train_dir = os.path.join(dataset_path, "train")
    val_dir = os.path.join(dataset_path, "val")
    test_dir = os.path.join(dataset_path, "test")

    if not os.path.exists(train_dir):
        os.makedirs(train_dir)
        print(f"Created {train_dir}")

    if not os.path.exists(val_dir):
        os.makedirs(val_dir)
        print(f"Created {val_dir}")

    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
        print(f"Created {test_dir}")

    # Get list of images
    regex_img = r".*\.(png|jpg)$"
    list_imgs = [f for f in os.listdir(dataset_path) if re.search(regex_img, f)]
    print("Found {} images".format(len(list_imgs)))

    random.seed(seed)
    random.shuffle(list_imgs)

    # Split: 70% train, 10% val, 20% test
    splits = [int(0.7 * len(list_imgs)), int(0.8 * len(list_imgs))]

    train_imgs = list_imgs[:splits[0]]
    val_imgs = list_imgs[splits[0]:splits[1]]
    test_imgs = list_imgs[splits[1]:]

    print("Train set: {} images".format(len(train_imgs)))
    print("Val set: {} images".format(len(val_imgs)))
    print("Test set: {} images".format(len(test_imgs)))

    # Move images to respective folders
    for i in range(len(train_imgs)):
        src = os.path.join(dataset_path, train_imgs[i])
        dst = os.path.join(train_dir, train_imgs[i])
        os.rename(src, dst)

    for i in range(len(val_imgs)):
        src = os.path.join(dataset_path, val_imgs[i])
        dst = os.path.join(val_dir, val_imgs[i])
        os.rename(src, dst)

    for i in range(len(test_imgs)):
        src = os.path.join(dataset_path, test_imgs[i])
        dst = os.path.join(test_dir, test_imgs[i])
        os.rename(src, dst)
        
    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess SynthOutdoor dataset")
    parser.add_argument("-d", "--dataset_path", type=str, required=True,
                       help="Path to SynthOutdoor/images folder")
    parser.add_argument("-s", "--seed", type=int, default=101,
                       help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    preprocess_synthoutdoor(args.dataset_path, args.seed)
