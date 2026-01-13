# Dataset Instructions

Place your image sequence in this directory.

## Expected Structure

```
data/
└── buddha_images/
    ├── buddha_001.png
    ├── buddha_002.png
    ├── buddha_003.png
    └── ...
```

## Dataset Requirements

- **Sequential images**: Images should be ordered (turntable or sequential capture)
- **Sufficient overlap**: Adjacent images should share 60%+ visual content
- **Static scene**: No moving objects
- **Good lighting**: Consistent, well-lit images
- **Image format**: PNG or JPG

## Example Dataset

The Buddha dataset used in development:
- 24 images (1920x1080)
- Turntable capture (15° rotation between frames)
- Focal length: 1920 pixels

## Camera Calibration

Update the calibration matrix `K` in your code based on your camera:

```python
K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1]
])
```

Where:
- `fx`, `fy`: Focal lengths in pixels
- `cx`, `cy`: Principal point (usually image center)
