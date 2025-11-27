# Quick Start Guide

Get started with LAMA image inpainting in 3 easy steps!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- PyTorch (deep learning framework)
- OpenCV (image processing)
- simple-lama-inpainting (LAMA model wrapper)
- Other required libraries

## Step 2: Prepare Your Image

Have an image ready that contains an object you want to remove. Supported formats:
- JPG/JPEG
- PNG
- BMP
- TIFF

## Step 3: Run the Interactive Tool

```bash
python interactive_painter.py your_image.jpg
```

### How to Use:

1. **Paint over the object** you want to remove using your mouse (left-click and drag)
2. **Adjust brush size** with the mouse wheel
3. **Press 's'** when you're done painting to save and process
4. Wait for LAMA to work its magic!
5. Your result will be saved as `your_image_inpainted.jpg`

### Tips for Best Results:

- **Cover the entire object**: Make sure to paint over all parts you want to remove
- **Include some margin**: Paint slightly beyond the object's edges
- **Use appropriate brush size**: Adjust with mouse wheel for precision
- **Multiple attempts**: You can erase (right-click) and repaint if needed

## Alternative: Command Line Mode

If you already have a mask image (white = areas to remove):

```bash
python lama_inpainting.py --input image.jpg --mask mask.png --output result.jpg
```

## GPU Acceleration (Optional)

If you have a CUDA-compatible GPU, use it for faster processing:

```bash
python interactive_painter.py your_image.jpg --device cuda
```

## Troubleshooting

### "simple-lama-inpainting not installed"
Run: `pip install simple-lama-inpainting`

### "Could not load image"
Make sure the image path is correct and the file exists

### Slow processing
- Use a smaller image (resize before processing)
- Or use `--device cuda` if you have a GPU

### Poor results
- Ensure the mask completely covers the object
- Try painting with more margin around the object
- Works best when the background is relatively uniform

## Next Steps

- Check `example_usage.py` for programmatic usage
- Read the full `README.md` for more details
- Experiment with different images and masks!

## Need Help?

Open an issue on GitHub if you encounter any problems!
