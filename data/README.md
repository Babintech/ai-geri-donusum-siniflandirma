# Dataset Documentation

## Sources

As defined in `final_project_recyle.ipynb`, the training dataset was assembled from four sources:

1. Kaggle: `karansolanki01/garbage-classification`
2. Kaggle: `hassnainzaidi/garbage-classification`
3. Kaggle: `asdasdasasdas/garbage-classification`
4. Locally captured waste photos stored on Google Drive (`drive_*.jpg` in `dataset/metal/`)

Original third-party Kaggle dataset licenses and redistribution terms are not bundled in this repository. Verify upstream licensing before commercial use or redistribution.

## Directory Layout & Image Counts

The committed `dataset/` folder contains **8,933** preprocessed `224x224` JPEG images (~57 MB total) across six class directories:

| Directory | Total Files | Unique Images (MD5) | Within-Class Exact Duplicates | Source Breakdown |
|-----------|------------:|--------------------:|------------------------------:|------------------|
| `dataset/cardboard/` | 1,500 | 403 | 1,097 | 1,500 `kaggle_*` |
| `dataset/glass/` | 1,500 | 501 | 999 | 1,500 `kaggle_*` |
| `dataset/metal/` | 1,500 | 494 | 1,006 | 1,416 `kaggle_*`, 84 `drive_*` |
| `dataset/paper/` | 1,500 | 594 | 906 | 1,500 `kaggle_*` |
| `dataset/plastic/` | 1,500 | 482 | 1,018 | 1,500 `kaggle_*` |
| `dataset/trash/` | 1,433 | 137 | 1,296 | 1,433 `kaggle_*` |
| **Total** | **8,933** | **2,608 global** (2,611 per-class sum) | **6,322** (+3 cross-class) | 8,849 `kaggle_*`, 84 `drive_*` |

> **Duplicate note:** Because the three Kaggle datasets overlap substantially (largely mirroring the TrashNet collection), running deterministic background removal across all three produced 6,325 exact file duplicates out of 8,933 JPEGs. Future retraining runs should deduplicate images **before** creating train/validation/test splits to prevent data leakage.

## Preprocessing Pipeline

In `final_project_recyle.ipynb`:

1. External Kaggle images have their backgrounds removed via `rembg` and are composited onto a solid black (`(0, 0, 0, 255)`) canvas, converted to RGB, resized to `224x224`, and saved as JPEG.
2. Locally captured black-chamber Drive images are converted to RGB and resized to `224x224`.
3. Training uses `ImageDataGenerator` with `rescale=1./255`, `validation_split=0.2`, rotation/shift/shear/zoom/flip augmentation, and `fill_mode='constant', cval=0` so rotated corners remain black.

At inference time (`src/inference/classifier.py`), uploaded images are converted to RGB, resized to `224x224`, scaled by `1/255.0` as `float32`, and expanded to batch shape `(1, 224, 224, 3)`.

## Limitations

- Strongly biased toward single objects on a solid black background under even lighting.
- High duplicate count across the three merged Kaggle sources means random validation splits overlap with training samples.
- Third-party image licensing must be verified independently before redistribution.
