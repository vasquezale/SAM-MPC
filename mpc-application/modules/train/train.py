import argparse
import torch
import cv2
import os
import numpy as np

# Default parameters
DEFAULT_IMAGE_DIR = "./mpc-application/data/images"
DEFAULT_MASK_DIR = "./mpc-application/data/masks"
DEFAULT_IMAGE_NAME = "img"
DEFAULT_MASK_NAME = "img"
DEFAULT_OBJECT_THRESHOLD = int(0.9 * 255)
DEFAULT_NOT_OBJECT_THRESHOLD = int(0.1 * 255)
DEFAULT_BINS = 32
DEFAULT_HISTOGRAMS_FILE = "histograms.pt"

def parse_arguments():
    """Parses command-line arguments.

    Returns:
        argparse.Namespace: An object containing parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Train with captured images and masks.")
    parser.add_argument("-d", "--imagedir", default=DEFAULT_IMAGE_DIR,
                        help="Directory containing captured images (default: ./img)")
    parser.add_argument("-m", "--maskdir", default=DEFAULT_MASK_DIR,
                        help="Directory containing masks (default: ./masks)")
    parser.add_argument("-i", "--imagename", default=DEFAULT_IMAGE_NAME,
                        help="Image filename prefix (default: img)")
    parser.add_argument("-n", "--maskname", default=DEFAULT_MASK_NAME,
                        help="Mask filename prefix (default: mask)")
    parser.add_argument("-t", "--object_threshold", type=int, default=DEFAULT_OBJECT_THRESHOLD,
                        help="Threshold for object pixels (default: 0.9 * 255)")
    parser.add_argument("-o", "--not_object_threshold", type=int, default=DEFAULT_NOT_OBJECT_THRESHOLD,
                        help="Threshold for non-object pixels (default: 0.1 * 255)")
    parser.add_argument("-b", "--bins", type=int, default=DEFAULT_BINS,
                        help="Number of bins in the histograms (default: 32)")
    parser.add_argument("-f", "--histograms_file", default=DEFAULT_HISTOGRAMS_FILE,
                        help="Filename to save histograms (default: histograms.npy)")
    return parser.parse_args()

def check_file_pair_existence(image_filename, mask_filename):
    """Checks if both image and mask files exist with the same names.

    Args:
        image_filename: Path to the image file.
        mask_filename: Path to the mask file.

    Raises:
        ValueError: If either file is missing.
    """
    if not os.path.isfile(image_filename):
        raise ValueError(f"Image file not found: {image_filename}")
    if not os.path.isfile(mask_filename):
        raise ValueError(f"Mask file not found: {mask_filename}")

def load_image_and_mask(image_filename, mask_filename):
    """Loads an image and its corresponding mask.

    Args:
        image_filename: Path to the image file.
        mask_filename: Path to the mask file.

    Returns:
        tuple: (image, mask)
    """
    image = cv2.imread(image_filename)
    mask = cv2.imread(mask_filename, cv2.IMREAD_GRAYSCALE)
    return image, mask

def update_histograms(image, mask, object_threshold, not_object_threshold, obj_hist, not_obj_hist, bins):
    """Updates two 3D color histograms, one for objects and one for non-objects.

    Args:
        image: RGB color image as numpy array
        mask: 8-bit gray valued mask
        object_threshold: Threshold for object pixels.
        not_object_threshold: Threshold for non-object pixels.
        obj_hist: Existing object histogram (3D tensor, bins x bins x bins)
        not_obj_hist: Existing non-object histogram (3D tensor, bins x bins x bins)
        bins: Number of bins in each dimension of the histograms.

    Returns:
        tuple: (updated object_histogram, updated not_object_histogram)
    """

    # Convert image to PyTorch tensor and combine channels
    image_tensor = torch.from_numpy(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)) # BGR to RGB, (H, W, C)
    image_tensor = image_tensor.view(-1,3)  # Combine channels, (C, H*W)

    mask_reshaped = mask.flatten() # mask as vector
    
    # Separate pixel values based on mask thresholds
    object_pixels = image_tensor[mask_reshaped >= object_threshold,:].float()
    not_object_pixels = image_tensor[mask_reshaped < not_object_threshold,:].float()

    # Compute 3D histograms and update existing histograms
    tmphist,edges = torch.histogramdd(object_pixels,bins=[bins,bins,bins],range=[0, 255, 0, 255, 0, 255])
    obj_hist += tmphist
    tmphist,_ = torch.histogramdd(not_object_pixels,bins=[bins,bins,bins],range=[0, 255, 0, 255, 0, 255])
    not_obj_hist += tmphist



def main():
    """The main function to process images and masks, create histograms, and save them."""

    # Parse command-line arguments
    args = parse_arguments()

    # Construct paths based on arguments
    image_dir = args.imagedir
    mask_dir = args.maskdir
    image_name = args.imagename
    mask_name = args.maskname
    object_threshold = args.object_threshold
    not_object_threshold = args.not_object_threshold
    bins = args.bins
    histograms_file = args.histograms_file

    # Initialize accumulated histograms
    object_histogram = torch.zeros((bins, bins, bins), dtype=torch.float32)
    not_object_histogram = torch.zeros((bins, bins, bins), dtype=torch.float32)

    # Loop through image/mask pairs
    for filename in sorted(os.listdir(args.imagedir)):
        if filename.startswith(args.imagename) and filename.endswith(".png"):
            image_filename = os.path.join(args.imagedir, filename)
            mask_filename = os.path.join(mask_dir, os.path.splitext(filename)[0].replace(image_name, mask_name) + ".png")

            try:
                check_file_pair_existence(image_filename, mask_filename)
            except ValueError:
                print(f"Skipping {filename}: Missing corresponding mask.")
                continue

            print(f"Processing '{image_filename}'")
            image,mask = load_image_and_mask(image_filename,mask_filename);
            
            # Update histograms (pass by reference for accumulation)
            update_histograms(image,mask,
                              object_threshold=args.object_threshold, not_object_threshold=args.not_object_threshold,
                              obj_hist=object_histogram, not_obj_hist=not_object_histogram,
                              bins=bins)

    # Normalize accumulated histograms after processing all images
    total_count_object = object_histogram.sum()
    total_count_not_object = not_object_histogram.sum()
    object_histogram /= (total_count_object + 1e-6)
    not_object_histogram /= (total_count_not_object + 1e-6)

    # Save histograms
    torch.save({'object_hist': object_histogram, 'not_object_hist': not_object_histogram}, histograms_file)
    print(f"Accumulated histograms saved to: {args.histograms_file}")
            
if __name__ == "__main__":
    main()
