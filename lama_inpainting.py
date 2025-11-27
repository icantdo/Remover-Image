#!/usr/bin/env python3
"""
LAMA Image Inpainting Module

This module provides functionality to remove objects from images using
LAMA (Large Mask Inpainting) model.
"""

import argparse
import os
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

try:
    from simple_lama_inpainting import SimpleLama
except ImportError:
    print("Error: simple-lama-inpainting not installed.")
    print("Install it with: pip install simple-lama-inpainting")
    exit(1)


class LAMAInpainter:
    """
    A class to handle LAMA-based image inpainting operations.
    """

    def __init__(self, device='cpu'):
        """
        Initialize the LAMA inpainter.

        Args:
            device (str): Device to run the model on ('cpu' or 'cuda')
        """
        print(f"Initializing LAMA model on {device}...")
        self.device = device
        self.model = SimpleLama(device=device)
        print("LAMA model loaded successfully!")

    def load_image(self, image_path):
        """
        Load an image from file.

        Args:
            image_path (str): Path to the image file

        Returns:
            numpy.ndarray: Image as numpy array
        """
        if isinstance(image_path, str):
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Could not load image from {image_path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = image_path
        return img

    def load_mask(self, mask_path):
        """
        Load a mask image from file.

        Args:
            mask_path (str): Path to the mask file

        Returns:
            numpy.ndarray: Binary mask as numpy array
        """
        if isinstance(mask_path, str):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Could not load mask from {mask_path}")
        else:
            mask = mask_path

        # Ensure binary mask (0 or 255)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        return mask

    def inpaint(self, image, mask):
        """
        Perform inpainting on the image using the mask.

        Args:
            image: Image array or path to image file
            mask: Mask array or path to mask file

        Returns:
            numpy.ndarray: Inpainted image
        """
        # Load image and mask if they are paths
        img = self.load_image(image)
        msk = self.load_mask(mask)

        # Ensure mask dimensions match image
        if msk.shape[:2] != img.shape[:2]:
            print(f"Resizing mask from {msk.shape[:2]} to {img.shape[:2]}")
            msk = cv2.resize(msk, (img.shape[1], img.shape[0]),
                           interpolation=cv2.INTER_NEAREST)

        print(f"Processing image of size {img.shape[:2]}...")

        # Perform inpainting
        result = self.model(img, msk)

        print("Inpainting complete!")
        return result

    def save_result(self, image, output_path):
        """
        Save the inpainted image to file.

        Args:
            image (numpy.ndarray): Image to save
            output_path (str): Path to save the image
        """
        # Convert RGB to BGR for cv2
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.',
                   exist_ok=True)

        cv2.imwrite(output_path, image)
        print(f"Result saved to {output_path}")

    def process_image(self, input_path, mask_path, output_path):
        """
        Complete pipeline: load, inpaint, and save.

        Args:
            input_path (str): Path to input image
            mask_path (str): Path to mask image
            output_path (str): Path to save output image

        Returns:
            numpy.ndarray: Inpainted image
        """
        print(f"\nProcessing:")
        print(f"  Input:  {input_path}")
        print(f"  Mask:   {mask_path}")
        print(f"  Output: {output_path}")
        print()

        result = self.inpaint(input_path, mask_path)
        self.save_result(result, output_path)

        return result


def main():
    """
    Command-line interface for LAMA inpainting.
    """
    parser = argparse.ArgumentParser(
        description='Remove objects from images using LAMA inpainting'
    )
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Path to input image'
    )
    parser.add_argument(
        '--mask', '-m',
        required=True,
        help='Path to mask image (white areas will be removed)'
    )
    parser.add_argument(
        '--output', '-o',
        default='output.png',
        help='Path to output image (default: output.png)'
    )
    parser.add_argument(
        '--device',
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to run the model on (default: cpu)'
    )

    args = parser.parse_args()

    # Check if input files exist
    if not os.path.exists(args.input):
        print(f"Error: Input image '{args.input}' not found!")
        return 1

    if not os.path.exists(args.mask):
        print(f"Error: Mask image '{args.mask}' not found!")
        return 1

    # Initialize and run inpainting
    try:
        inpainter = LAMAInpainter(device=args.device)
        inpainter.process_image(args.input, args.mask, args.output)
        print("\nSuccess! Object removed from image.")
        return 0
    except Exception as e:
        print(f"\nError during inpainting: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())
