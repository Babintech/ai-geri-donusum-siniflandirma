# Smart Bin — AI Waste Classification

MobileNetV2-based image classifier and local Streamlit demo for sorting waste into six recycling categories. Originally developed as a university capstone project and maintained under [Babintech](https://github.com/Babintech).

**Demo Video (1080p60, 1:49):** [Watch technical walkthrough on YouTube](https://youtu.be/Q9PYTR-B6Wk)

## Overview

The local Streamlit web app accepts a single uploaded waste photo (`JPG`, `JPEG`, or `PNG`), preprocesses it to match the training pipeline, and outputs the predicted waste category along with per-class confidence scores. It operates on uploaded images rather than live webcam or video streams.

Supported classes (ordered alphabetically to match the training directory indices):

| Index | Directory | Class Label |
|------:|-----------|-------------|
| 0 | `cardboard` | Cardboard |
| 1 | `glass` | Glass |
| 2 | `metal` | Metal |
| 3 | `paper` | Paper |
| 4 | `plastic` | Plastic |
| 5 | `trash` | Trash |

## Local Setup & Usage

This application is intended to run locally on your machine.

### Prerequisites

- **Python 3.11 or 3.12** (recommended for TensorFlow 2.20+ wheel compatibility)
- The trained model file at `model/akilli_kutu_model.keras` (included in this repository)

### Installation

```bash
git clone https://github.com/Babintech/ai-geri-donusum-siniflandirma.git
cd ai-geri-donusum-siniflandirma

python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Run the Streamlit App Locally

```bash
streamlit run app.py
```

By default, the app loads `model/akilli_kutu_model.keras`. To point to weights stored elsewhere, set `WASTE_MODEL_PATH`:

```bash
WASTE_MODEL_PATH=/path/to/akilli_kutu_model.keras streamlit run app.py
```

### Programmatic Inference

```python
from PIL import Image
from src.inference.classifier import WasteClassifier

classifier = WasteClassifier(model_path="model/akilli_kutu_model.keras")

image = Image.open("sample.jpg")
label, confidence = classifier.predict(image)
print(f"{label} ({confidence:.2f}%)")

# Full per-class score breakdown:
scores = classifier.predict_proba(image)
```

> A backward-compatibility shim is kept at root `classifier.py` (`from classifier import WasteClassifier`).

## Model Architecture

```text
Input Image (RGB, 224x224x3, rescaled to [0, 1])
        │
        ▼
MobileNetV2 (ImageNet weights, include_top=False)
        │
        ▼
GlobalAveragePooling2D
        │
        ▼
Dropout(0.5)
        │
        ▼
Dense(6, activation="softmax")
```

- **Parameters:** 2,265,670 total (2,257,984 backbone + 7,686 classification head)
- **Training strategy** (`final_project_recyle.ipynb`):
  1. **Stage 1 (frozen backbone):** `Adam(lr=1e-3)` with `EarlyStopping` and `ModelCheckpoint` monitoring `val_accuracy`
  2. **Stage 2 (fine-tuning):** Unfroze the top layers of MobileNetV2 (`base_model.layers[100:]`) with `Adam(lr=1e-5)`
- **Model artifact:** `model/akilli_kutu_model.keras` (~24 MB, Keras 3.13.2 / TensorFlow 2.20.0 zip archive)
- **Computation graph:** [akilli_kutu_model_computation_graph.png](akilli_kutu_model_computation_graph.png)

## Dataset & Preprocessing

The curated, **MD5-deduplicated** dataset (`2,605` unique `224x224` solid-black-background RGB images across 6 classes, MIT License) is hosted on Kaggle instead of committed to Git:

- **Kaggle Dataset:** [efecankara/smart-bin-waste-classification](https://www.kaggle.com/datasets/efecankara/smart-bin-waste-classification)
- **Leakage-Free EDA & Baseline Notebook:** [smart-bin-waste-classification-notebook](https://www.kaggle.com/code/efecankara/smart-bin-waste-classification-notebook)

Download locally for retraining or experiments:

```bash
pip install kagglehub
python scripts/download_dataset.py --output dataset
```

The dataset combines 2,521 `rembg` black-background preprocessed images derived from **TrashNet** (Gary Thung & Mindy Yang, [MIT License](https://github.com/garythung/trashnet)) with 84 original enclosed-chamber metal photos captured by Babintech. See [data/README.md](data/README.md) for full provenance, per-class counts, and deduplication notes.

## Evaluation & Known Limitations

- **Validation results:** The training notebook narrative reports reaching `~93%+` validation accuracy after fine-tuning (`80/20` train/validation split via `ImageDataGenerator`). Because the final fine-tuning cell and classification report outputs were not saved in the committed `.ipynb` file, exact per-class precision, recall, and F1 numbers are not claimed here.
- **Graduation demo:** During the original university capstone demo ([project showcase video](https://youtu.be/Q9PYTR-B6Wk)), test samples achieved high confidence predictions (`~92%–99%`). Those were controlled demonstration checks, not an independent holdout test benchmark.
- **Limitations:**
  - Trained specifically for a dark/black bin chamber with controlled lighting; cluttered or bright backgrounds degrade accuracy.
  - Multi-material or occluded waste items are harder to classify reliably.
  - The six classes do not cover all real-world waste streams (e.g., organic waste, e-waste, textiles).
  - The bundled `model/akilli_kutu_model.keras` artifact was trained in the original capstone notebook prior to dataset deduplication; for leakage-free retraining and benchmarking, use the deduplicated [Kaggle dataset](https://www.kaggle.com/datasets/efecankara/smart-bin-waste-classification) and [starter notebook](https://www.kaggle.com/code/efecankara/smart-bin-waste-classification-notebook).

## Testing & Development

Lightweight unit tests and linting do not require TensorFlow or a GPU:

```bash
pip install -r requirements-dev.txt
python -m py_compile app.py classifier.py src/inference/classifier.py
python -m flake8 app.py classifier.py src/ tests/ --count --statistics
python -m pytest tests/ -v
```

## Project Structure

```text
.
├── .github/workflows/ci.yml                 # GitHub Actions syntax, lint, and unit test CI
├── app.py                                   # Local Streamlit web interface
├── classifier.py                            # Backward-compatibility re-export shim
├── src/
│   └── inference/
│       └── classifier.py                    # BaseClassifier, WasteClassifier, model path resolver
├── tests/
│   ├── test_inference.py                    # Model loading, inference, and archive integrity tests
│   └── test_preprocessing.py                # Image resizing, RGB conversion, and normalization tests
├── model/
│   └── akilli_kutu_model.keras              # Trained MobileNetV2 Keras 3 model (~24 MB)
├── data/
│   └── README.md                            # Kaggle dataset links, provenance, and counts
├── scripts/
│   └── download_dataset.py                  # One-command Kaggle dataset downloader (kagglehub)
├── final_project_recyle.ipynb               # Historical Google Colab capstone notebook
├── akilli_kutu_model_computation_graph.png  # Exported model layer graph
├── requirements.txt                         # Local runtime dependencies (Streamlit + TensorFlow)
├── requirements-dev.txt                     # Lightweight test and lint dependencies
├── CONTRIBUTING.md                          # Contribution workflow and standards
└── LICENSE                                  # MIT License
```

## Attribution & Project History

This project was originally built as a university capstone by the three founders of **Babintech** and later transferred to the Babintech GitHub organization:

- **Efe Can Kara** — Model architecture, training pipeline, fine-tuning, and evaluation
- **Yiğit Altundağ** — Streamlit user interface and original graduation demo deployment
- **Mehmet Yıldız** — Additional dataset contribution and code documentation

> For technical notes on GitHub contributor graph attribution for historical commits, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch naming, testing expectations, and pull request guidelines.

## License

Code in this repository is licensed under the [MIT License](LICENSE). Third-party datasets referenced in `final_project_recyle.ipynb` and `dataset/` remain subject to their respective original licenses.
