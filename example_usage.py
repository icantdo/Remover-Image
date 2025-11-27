#!/usr/bin/env python3
"""
Example usage of the LAMA inpainting library.

This script demonstrates how to use the LAMAInpainter class
programmatically to remove objects from images.
"""

import numpy as np
import cv2
from lama_inpainting import LAMAInpainter


def create_simple_mask(image_shape, circle_center, circle_radius):
    """
    Create a simple circular mask for demonstration.

    Args:
        image_shape: Shape of the image (height, width)
        circle_center: Center of the circle (x, y)
        circle_radius: Radius of the circle

    Returns:
        numpy.ndarray: Binary mask
    """
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    cv2.circle(mask, circle_center, circle_radius, 255, -1)
    return mask


def example_with_circular_mask():
    """
    Example: Remove a circular area from an image.
    """
    print("\n" + "="*60)
    print("Example 1: Circular Mask")
    print("="*60)

    # This example assumes you have a test image
    # Replace 'test_image.jpg' with your actual image path
    image_path = 'test_image.jpg'

    try:
        # Load the image to get its dimensions
        img = cv2.imread(image_path)
        if img is None:
            print(f"Please provide a test image at '{image_path}'")
            return

        height, width = img.shape[:2]

        # Create a circular mask in the center of the image
        center = (width // 2, height // 2)
        radius = min(width, height) // 4

        mask = create_simple_mask(img.shape, center, radius)

        # Initialize inpainter
        inpainter = LAMAInpainter(device='cpu')

        # Convert to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Perform inpainting
        result = inpainter.inpaint(img_rgb, mask)

        # Save the result
        output_path = 'example_circular_result.png'
        inpainter.save_result(result, output_path)

        print(f"Circular mask applied and inpainted!")
        print(f"Result saved to: {output_path}")

    except Exception as e:
        print(f"Error: {e}")


def example_with_custom_mask():
    """
    Example: Create a custom mask by drawing multiple shapes.
    """
    print("\n" + "="*60)
    print("Example 2: Custom Multi-Shape Mask")
    print("="*60)

    image_path = 'test_image.jpg'

    try:
        # Load the image
        img = cv2.imread(image_path)
        if img is None:
            print(f"Please provide a test image at '{image_path}'")
            return

        height, width = img.shape[:2]

        # Create a complex mask with multiple shapes
        mask = np.zeros((height, width), dtype=np.uint8)

        # Add some circles
        cv2.circle(mask, (width // 3, height // 3), 50, 255, -1)
        cv2.circle(mask, (2 * width // 3, height // 3), 60, 255, -1)

        # Add a rectangle
        cv2.rectangle(mask,
                     (width // 4, 2 * height // 3),
                     (3 * width // 4, 5 * height // 6),
                     255, -1)

        # Initialize inpainter
        inpainter = LAMAInpainter(device='cpu')

        # Convert to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Perform inpainting
        result = inpainter.inpaint(img_rgb, mask)

        # Save the result and mask
        output_path = 'example_custom_result.png'
        mask_path = 'example_custom_mask.png'

        inpainter.save_result(result, output_path)
        cv2.imwrite(mask_path, mask)

        print(f"Custom mask applied and inpainted!")
        print(f"Result saved to: {output_path}")
        print(f"Mask saved to: {mask_path}")

    except Exception as e:
        print(f"Error: {e}")


def example_api_usage():
    """
    Example: Using the simple API for quick inpainting.
    """
    print("\n" + "="*60)
    print("Example 3: Simple API Usage")
    print("="*60)

    # If you already have an image and mask file
    image_path = 'input_image.jpg'
    mask_path = 'mask_image.png'
    output_path = 'output_result.png'

    try:
        # One-liner inpainting
        inpainter = LAMAInpainter()
        inpainter.process_image(image_path, mask_path, output_path)

        print("Done!")

    except FileNotFoundError as e:
        print(f"Files not found: {e}")
        print("This example requires pre-existing image and mask files.")
    except Exception as e:
        print(f"Error: {e}")


def main():
    """
    Run all examples.
    """
    print("\n" + "="*60)
    print("LAMA Inpainting Examples")
    print("="*60)
    print("\nThese examples demonstrate different ways to use LAMA inpainting.")
    print("Make sure you have a test image available for the examples.\n")

    # Uncomment the examples you want to run:

    # Example 1: Remove a circular area
    # example_with_circular_mask()

    # Example 2: Create custom mask with multiple shapes
    # example_with_custom_mask()

    # Example 3: Simple API usage (requires existing files)
    # example_api_usage()

    print("\n" + "="*60)
    print("To run examples, uncomment them in example_usage.py")
    print("For interactive usage, run: python interactive_painter.py <image>")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
