#!/usr/bin/env python3
"""
Interactive Painting Interface for LAMA Inpainting

Draw masks directly on images to mark areas for removal.
"""

import argparse
import sys
import os
import cv2
import numpy as np
from pathlib import Path

try:
    from lama_inpainting import LAMAInpainter
except ImportError:
    print("Error: Could not import LAMAInpainter")
    print("Make sure lama_inpainting.py is in the same directory")
    sys.exit(1)


class InteractivePainter:
    """
    Interactive tool to paint masks on images for inpainting.
    """

    def __init__(self, image_path, brush_size=20):
        """
        Initialize the interactive painter.

        Args:
            image_path (str): Path to the image to paint on
            brush_size (int): Initial brush size
        """
        self.image_path = image_path
        self.image = cv2.imread(image_path)

        if self.image is None:
            raise ValueError(f"Could not load image from {image_path}")

        # Create a copy for display
        self.display_image = self.image.copy()

        # Create empty mask (black background)
        self.mask = np.zeros(self.image.shape[:2], dtype=np.uint8)

        # Painting state
        self.drawing = False
        self.erasing = False
        self.brush_size = brush_size
        self.last_point = None

        # Window name
        self.window_name = 'LAMA Painter - Draw to remove objects'

        # Set up the window
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

    def _mouse_callback(self, event, x, y, flags, param):
        """
        Handle mouse events for painting.
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            # Start drawing with left button
            self.drawing = True
            self.last_point = (x, y)
            self._draw_brush(x, y, erase=False)

        elif event == cv2.EVENT_RBUTTONDOWN:
            # Start erasing with right button
            self.erasing = True
            self.last_point = (x, y)
            self._draw_brush(x, y, erase=True)

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self._draw_line(self.last_point, (x, y), erase=False)
                self.last_point = (x, y)
            elif self.erasing:
                self._draw_line(self.last_point, (x, y), erase=True)
                self.last_point = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.last_point = None

        elif event == cv2.EVENT_RBUTTONUP:
            self.erasing = False
            self.last_point = None

        elif event == cv2.EVENT_MOUSEWHEEL:
            # Adjust brush size with mouse wheel
            if flags > 0:
                self.brush_size = min(100, self.brush_size + 2)
            else:
                self.brush_size = max(5, self.brush_size - 2)
            print(f"Brush size: {self.brush_size}")

    def _draw_brush(self, x, y, erase=False):
        """
        Draw a brush stroke at the given position.
        """
        color = 0 if erase else 255
        cv2.circle(self.mask, (x, y), self.brush_size, color, -1)
        self._update_display()

    def _draw_line(self, pt1, pt2, erase=False):
        """
        Draw a line between two points (for smooth painting).
        """
        color = 0 if erase else 255
        cv2.line(self.mask, pt1, pt2, color, self.brush_size * 2)
        self._update_display()

    def _update_display(self):
        """
        Update the display with current mask overlay.
        """
        # Create a semi-transparent red overlay for the mask
        overlay = self.image.copy()
        mask_color = np.zeros_like(self.image)
        mask_color[:, :] = (0, 0, 255)  # Red in BGR

        # Apply mask overlay
        mask_bool = self.mask > 127
        overlay[mask_bool] = cv2.addWeighted(
            self.image[mask_bool], 0.5,
            mask_color[mask_bool], 0.5, 0
        )

        self.display_image = overlay

    def run(self):
        """
        Run the interactive painting interface.

        Returns:
            tuple: (image, mask) if saved, (None, None) if cancelled
        """
        print("\n" + "="*60)
        print("Interactive Painting Interface")
        print("="*60)
        print("\nControls:")
        print("  Left Click + Drag  : Paint mask (mark areas to remove)")
        print("  Right Click + Drag : Erase mask")
        print("  Mouse Wheel        : Adjust brush size")
        print("  'c' key            : Clear entire mask")
        print("  's' key            : Save and process with LAMA")
        print("  'q' / ESC          : Quit without saving")
        print("\nPaint over the objects you want to remove...")
        print("="*60 + "\n")

        while True:
            # Show the image with mask overlay
            cv2.imshow(self.window_name, self.display_image)

            # Wait for key press
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:  # 'q' or ESC
                print("Cancelled by user")
                cv2.destroyAllWindows()
                return None, None

            elif key == ord('c'):  # Clear mask
                self.mask = np.zeros(self.image.shape[:2], dtype=np.uint8)
                self._update_display()
                print("Mask cleared")

            elif key == ord('s'):  # Save and process
                if np.any(self.mask > 0):
                    print("\nMask saved! Processing with LAMA...")
                    cv2.destroyAllWindows()
                    return self.image, self.mask
                else:
                    print("No mask drawn! Paint over areas to remove first.")


def main():
    """
    Main function for interactive painting.
    """
    parser = argparse.ArgumentParser(
        description='Interactively paint masks for LAMA inpainting'
    )
    parser.add_argument(
        'input',
        help='Path to input image'
    )
    parser.add_argument(
        '--output', '-o',
        help='Path to output image (default: <input>_inpainted.png)'
    )
    parser.add_argument(
        '--brush-size', '-b',
        type=int,
        default=20,
        help='Initial brush size (default: 20)'
    )
    parser.add_argument(
        '--save-mask',
        action='store_true',
        help='Save the mask to a separate file'
    )
    parser.add_argument(
        '--device',
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to run the model on (default: cpu)'
    )

    args = parser.parse_args()

    # Check if input file exists
    if not os.path.exists(args.input):
        print(f"Error: Input image '{args.input}' not found!")
        return 1

    # Set default output path
    if args.output is None:
        input_path = Path(args.input)
        args.output = str(input_path.parent / f"{input_path.stem}_inpainted{input_path.suffix}")

    try:
        # Create interactive painter
        painter = InteractivePainter(args.input, brush_size=args.brush_size)

        # Run interactive painting
        image, mask = painter.run()

        if image is None or mask is None:
            return 0

        # Save mask if requested
        if args.save_mask:
            mask_path = str(Path(args.output).parent / f"{Path(args.output).stem}_mask.png")
            cv2.imwrite(mask_path, mask)
            print(f"Mask saved to {mask_path}")

        # Initialize LAMA and perform inpainting
        print("\nInitializing LAMA model...")
        inpainter = LAMAInpainter(device=args.device)

        # Convert image to RGB for processing
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Perform inpainting
        result = inpainter.inpaint(image_rgb, mask)

        # Save result
        inpainter.save_result(result, args.output)

        print(f"\n{'='*60}")
        print("Success! Object removed from image.")
        print(f"Result saved to: {args.output}")
        print(f"{'='*60}\n")

        return 0

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())
