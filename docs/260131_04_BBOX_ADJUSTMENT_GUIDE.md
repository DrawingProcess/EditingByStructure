# Bounding Box Adjustment for InteractDiffusion

## Problem Solved

In InteractDiffusion evaluation, images are resized using `crop_and_resize()` function, but the bounding box annotations are not adjusted accordingly. This causes misalignment between the resized image and the bbox coordinates.

## Solution

Created `bbox_adjustment.py` that automatically adjusts bbox coordinates to match the resized images, **without modifying the resize process**.

## Usage

### Basic Usage
```python
from bbox_adjustment import adjust_hoi_annotations

# Original HICO data
hoi_data = {
    "annotations": [
        {"bbox": [320, 306, 359, 349], "category_id": 50},  # person
        {"bbox": [148, 345, 376, 414], "category_id": 51}   # pizza
    ],
    "width": 640,
    "height": 427
}

# Adjust for InteractDiffusion's crop_and_resize
adjusted_data = adjust_hoi_annotations(hoi_data, 'crop_and_resize', 512)
```

### Results
```
Original bboxes (640x427 image):
  0: [320, 306, 359, 349] (person)
  1: [148, 345, 376, 414] (pizza)

Adjusted bboxes (512x512 image):  
  0: [256, 366, 303, 418] (person)
  1: [50, 413, 323, 496] (pizza)
```

## Supported Resize Methods

### 1. `crop_and_resize` (InteractDiffusion evaluation)
- Center crop to square (min(width, height))
- Resize to 512x512
- **Use this for evaluation/inference**

### 2. `dataset_resize` (InteractDiffusion training)
- Progressive downsampling with BOX filter
- Bicubic resize so min dimension = 512
- Center crop to 512x512
- **Use this for training data processing**

## Integration in RelationEditing Pipeline

The pipeline now automatically:
1. **Detects original image size**
2. **Applies InteractDiffusion crop_and_resize**
3. **Adjusts all bbox coordinates** to match resized image
4. **Uses adjusted coordinates** for mask generation

### Example Output
```
Loading image: DATA/HICO_test2015_00000001.jpg
Original image size: (512, 512)
Original bboxes:
  0: [320, 306, 359, 349] (category 50)
  1: [148, 345, 376, 414] (category 51)
Adjusted bboxes for 512x512:
  0: [256, 366, 303, 418] (category 50)
  1: [50, 413, 323, 496] (category 51)
```

## Functions

### `adjust_hoi_annotations(hoi_data, resize_method, target_size)`
- **Input**: HICO-style annotation dict
- **Output**: Adjusted annotation dict with corrected bbox coordinates
- **Methods**: 'crop_and_resize' or 'dataset_resize'

### `adjust_bbox_for_crop_and_resize(bbox, original_size, target_size)`
- **Input**: Single bbox [x1, y1, x2, y2] and original image size
- **Output**: Adjusted bbox coordinates
- **Process**: Center crop → resize to target_size

### `get_resize_info(original_size, resize_method, target_size)`
- **Output**: Detailed transformation info (scale factors, crop offsets, etc.)
- **Useful**: For debugging and understanding the transformation

## Benefits

✅ **No resize process modification**: Keeps InteractDiffusion evaluation unchanged  
✅ **Accurate bbox mapping**: Ensures annotations match resized images  
✅ **Automatic integration**: Works seamlessly in RelationEditing pipeline  
✅ **Multiple resize support**: Handles both evaluation and training resize methods  
✅ **Debugging friendly**: Provides detailed transformation information  

## Files

- `bbox_adjustment.py` - Main adjustment functions
- `relation_editing_pipeline.py` - Integrated pipeline with auto-adjustment  
- `test_input.json` - Sample HICO annotations
- `BBOX_ADJUSTMENT_GUIDE.md` - This guide

The bbox adjustment ensures that your HOI annotations are correctly aligned with InteractDiffusion's resized images, maintaining accuracy for relation editing tasks.