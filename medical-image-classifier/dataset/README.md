# Dataset Directory

This directory contains the medical image dataset for training and testing the CNN model.

## Directory Structure

```
dataset/
├── train/
│   ├── Normal/          # Training images classified as Normal
│   └── Abnormal/        # Training images classified as Abnormal
├── test/
│   ├── Normal/          # Test images classified as Normal
│   └── Abnormal/        # Test images classified as Abnormal
└── README.md           # This file
```

## Dataset Requirements

### Image Formats
- **Supported formats**: JPG, JPEG, PNG, BMP, TIFF, TIF
- **Recommended format**: PNG or JPG for best compatibility
- **Color space**: RGB or Grayscale (will be converted to RGB)

### Image Specifications
- **Size**: Any size (will be automatically resized to 128x128)
- **Quality**: High resolution recommended for better results
- **File size**: Maximum 16MB per image (for web interface)

### Dataset Organization
1. **Training Set**: Place 70-80% of your images in the `train/` subdirectories
2. **Test Set**: Place 20-30% of your images in the `test/` subdirectories
3. **Balanced Classes**: Try to maintain roughly equal numbers of Normal and Abnormal images

## Sample Dataset

If you don't have a real medical dataset, the system can generate sample images for testing:

```bash
# Run the preprocessing script to create sample data
python src/preprocess.py
```

This will create sample images in all directories for testing purposes.

## Adding Your Own Dataset

1. **Collect Images**: Gather your medical images (X-rays, MRI, CT scans, etc.)
2. **Label Images**: Classify each image as Normal or Abnormal
3. **Organize Files**: Place images in the appropriate directories
4. **Validate Dataset**: Ensure all images can be opened and are properly labeled

## Dataset Statistics

After adding your images, you can check dataset statistics by running:

```bash
python src/train.py
```

The training script will display:
- Total number of images
- Number of images per class
- Training/validation split information

## Tips for Better Results

1. **Quality over Quantity**: Use high-quality, well-labeled images
2. **Consistent Formatting**: Keep image formats consistent within each class
3. **Balanced Dataset**: Maintain roughly equal numbers of Normal and Abnormal cases
4. **Diverse Cases**: Include various types of abnormalities for better generalization
5. **Clean Images**: Remove or fix corrupted or low-quality images

## Privacy and Ethics

- **Patient Privacy**: Ensure all images are properly anonymized
- **Ethical Use**: Only use images you have permission to use
- **Data Security**: Keep sensitive medical data secure
- **Compliance**: Follow relevant medical data regulations (HIPAA, GDPR, etc.)

## Troubleshooting

### Common Issues

1. **No Images Found**
   - Check file paths and directory structure
   - Verify image file extensions
   - Ensure images are not corrupted

2. **Memory Issues**
   - Reduce image resolution
   - Use fewer images for initial testing
   - Increase system RAM

3. **Poor Classification Results**
   - Check image quality and labeling
   - Ensure balanced dataset
   - Consider data augmentation

## Example Commands

```bash
# Check dataset structure
ls -la dataset/train/Normal/
ls -la dataset/train/Abnormal/

# Count images in each directory
find dataset/train/Normal -name "*.jpg" -o -name "*.png" | wc -l
find dataset/train/Abnormal -name "*.jpg" -o -name "*.png" | wc -l

# Validate images (Python)
python -c "
import cv2
import os
for root, dirs, files in os.walk('dataset'):
    for file in files:
        if file.lower().endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(root, file)
            img = cv2.imread(img_path)
            if img is None:
                print(f'Invalid image: {img_path}')
"
```

## Support

For dataset-related issues:
1. Check this README
2. Verify your directory structure
3. Test with sample images first
4. Contact the development team if problems persist


