# LAMA Image Inpainting - Remove Objects from Images

A Python project that uses LAMA (Large Mask Inpainting) to intelligently erase parts of images by painting over them. Simply draw over the object you want to remove, and LAMA will fill it in naturally.

## Features

- **Interactive painting interface**: Draw masks directly on images to mark areas for removal
- **LAMA-based inpainting**: Uses state-of-the-art deep learning for realistic object removal
- **Simple CLI**: Easy-to-use command-line interface
- **Multiple input methods**: Paint interactively or provide a pre-made mask

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd Remover-Image
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Interactive Mode (Recommended)

Paint over the areas you want to remove:

```bash
python interactive_painter.py input_image.jpg
```

**Controls:**
- **Left mouse button**: Paint over areas to remove (creates mask)
- **Right mouse button**: Erase mask
- **Mouse wheel**: Adjust brush size
- **'c' key**: Clear mask
- **'s' key**: Save and process with LAMA
- **'q' key**: Quit without saving

### CLI Mode

If you already have a mask image:

```bash
python lama_inpainting.py --input input_image.jpg --mask mask.png --output result.jpg
```

### Python API

```python
from lama_inpainting import LAMAInpainter

# Initialize the inpainter
inpainter = LAMAInpainter()

# Load image and mask
image = "path/to/image.jpg"
mask = "path/to/mask.png"

# Perform inpainting
result = inpainter.inpaint(image, mask)

# Save result
inpainter.save_result(result, "output.jpg")
```

## How It Works

1. **Mark areas**: Paint over objects/areas you want to remove
2. **Generate mask**: The painted areas become a binary mask
3. **LAMA inpainting**: The model fills in the masked areas based on surrounding context
4. **Output**: Get a clean image with the objects removed

## Requirements

- Python 3.8+
- PyTorch
- OpenCV
- NumPy
- Pillow

See `requirements.txt` for complete list.

## Examples

Before and after examples will be generated in the `examples/` directory after running the scripts.

## Technical Details

This project uses the LaMa (Resolution-robust Large Mask Inpainting) model, which excels at:
- Removing large objects
- Handling high-resolution images
- Producing realistic results with minimal artifacts
- Working with irregular mask shapes

## License

MIT License

## Acknowledgments

- [LaMa: Resolution-robust Large Mask Inpainting with Fourier Convolutions](https://github.com/advimman/lama)
