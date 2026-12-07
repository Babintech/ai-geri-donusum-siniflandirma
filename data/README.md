# Dataset Documentation

## Curated Kaggle Release (Recommended)

The deduplicated, leakage-free training dataset is hosted on Kaggle under the **MIT License** rather than committed directly to Git:

- **Kaggle Dataset:** [efecankara/smart-bin-waste-classification](https://www.kaggle.com/datasets/efecankara/smart-bin-waste-classification)
- **Leakage-Free Starter & Benchmark Notebook:** [smart-bin-waste-classification-notebook](https://www.kaggle.com/code/efecankara/smart-bin-waste-classification-notebook)

### Download Locally

```bash
pip install kagglehub
python scripts/download_dataset.py --output dataset
```

## Dataset Summary (`2,605` Unique `224x224` Images)

Starting from the original 8,933-file multi-source merge, exact MD5 hashing removed **6,325 within-class duplicates** caused by overlapping Kaggle mirrors of TrashNet and dropped **3 cross-class label conflicts**, leaving **2,605 strictly unique images** indexed in `metadata.csv`:

| `class_id` | Directory / Label | Unique Images | Provenance Breakdown |
|---:|---|---:|---|
| 0 | `cardboard` | 403 | TrashNet (MIT), `rembg` black-background composited |
| 1 | `glass` | 498 | TrashNet (MIT), `rembg` black-background composited |
| 2 | `metal` | 493 | 409 TrashNet (MIT) + **84 original Babintech chamber captures** |
| 3 | `paper` | 594 | TrashNet (MIT), `rembg` black-background composited |
| 4 | `plastic` | 480 | TrashNet (MIT), `rembg` black-background composited |
| 5 | `trash` | 137 | TrashNet (MIT), `rembg` black-background composited |
| **Total** | **6 classes** | **2,605** | **2,521 `trashnet_mit_rembg` + 84 `babintech_local_capture`** |

## Provenance & Credits

1. **Upstream Base Dataset (2,521 images):** Derived from **TrashNet** by **Gary Thung & Mindy Yang** (Stanford University, [github.com/garythung/trashnet](https://github.com/garythung/trashnet), **MIT License**), segmented with `rembg` onto solid black (`#000000`) `224x224` RGB canvases.
2. **Original Additions & Curation (84 images + deduplication):** Captured inside an enclosed black bin prototype and curated by the **Babintech** team (**Efe Can Kara**, **Mehmet Yıldız**, and **Yiğit Altundağ**).

## Known Limitations

- **Domain bias:** Optimized for single centered objects against dark/black backgrounds under controlled lighting; cluttered bright scenes degrade accuracy.
- **Class imbalance:** `trash` (137 images) is smaller than `paper` (594 images); evaluate using **Macro F1** and per-class recall alongside accuracy.
- **Historical model note:** The bundled `model/akilli_kutu_model.keras` artifact was originally trained in `final_project_recyle.ipynb` prior to deduplication; use the Kaggle starter notebook and deduplicated `metadata.csv` for clean leakage-free retraining and benchmarking.
