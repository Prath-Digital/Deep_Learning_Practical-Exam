# Deep Learning Practical Exam — Set A

This repository contains the complete implementation of five standalone Deep Learning and Computer Vision mini-projects in a single reproducible Jupyter notebook (`DeepLearning_Practical_Exam_SetA.ipynb`), along with trained Keras `.h5` models, OpenCV preprocessing artifacts, and a written summary report.

## Steps Covered

1. **Step 1 — ANN (`ann_diabetes_model.h5`)**: Binary classification on the [Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/kumargh/pimaindiansdiabetescsv) (`768` rows, `8` features) using median imputation for physiological zeros, `StandardScaler`, and a `16 -> 8 -> 1` Keras Sequential MLP.
2. **Step 2 — OpenCV (`outputs/`)**: Image preprocessing pipeline over 5 sample images (`scene_castle.jpg`, `flower_sunflower.jpg`, `animal_cat.jpg`, `animal_dog.jpg`, `object_coffee.jpg`) demonstrating resizing (`128×128`), grayscale conversion, `5×5` Gaussian blur, Canny edge detection, and largest-contour bounding box localisation (`25` individual outputs + `opencv_5x5_grid.png`).
3. **Step 3 — CNN (`cnn_cifar10_model.h5`)**: 10-class image classification on a `20,000` train / `4,000` test subset of [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (`tensorflow.keras.datasets.cifar10`) with two `Conv2D + MaxPooling2D` blocks and a `Dense(64) -> Dense(10, softmax)` head.
4. **Step 4 — RNN (`rnn_airline_model.h5`)**: Univariate time-series forecasting on the [Monthly Airline Passengers Dataset](https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv) (`144` months, `look_back=12`, chronological `80/20` split) using `SimpleRNN(50)` with an `LSTM(50)` comparison.
5. **Step 5 — Transformers**: Zero-shot sentiment analysis on `25` custom movie reviews (`10` positive, `10` negative, `5` ambiguous/neutral including Indian-English phrases) using Hugging Face [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english).
6. **Step 6 — Comparison & Reflection**: Cross-project metrics table, technical reflection, and `summary_report.md`.

## Results Summary

| Step / Topic | Task Type | Dataset Used | Key Metric | Result Achieved | Execution Time |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. ANN** | Tabular Binary Classification | Pima Indians Diabetes (`768` rows, `8` features) | Test Accuracy | **74.68%** (F1: `0.6214`) | `0.07 min` |
| **2. OpenCV** | Image Preprocessing | 5 Custom Images (`data/images/`) | Visual Output | `25` per-step PNGs + `5×5` grid | `0.04 min` |
| **3. CNN** | Image Multi-Class Classification | CIFAR-10 Subset (`20,000` train / `4,000` test) | Test Accuracy | **62.60%** (Loss: `1.1010`) | `0.36 min` |
| **4. RNN** | Time-Series Regression | Monthly Airline Passengers (`144` months, `look_back=12`) | Test RMSE | **45.22 passengers** (`LSTM`: `58.52`) | `0.10 min` |
| **5. Transformer** | Sentiment Inference (Zero-Shot) | 25 Custom Movie Reviews (`10` POS, `10` NEG, `5` NEU) | Clear Accuracy (`20` reviews) | **95.00%** (`19/20`) | `0.13 min` |

## Installation & How to Run

1. Clone this repository and navigate into the project directory:
   ```bash
   git clone https://github.com/Prath-Digital/Deep_Learning_Practical-Exam.git
   cd Deep_Learning_Practical-Exam
   ```
2. Install the required Python dependencies (Python `3.10+` recommended):
   ```bash
   pip install -r requirements.txt
   ```
3. Launch Jupyter or execute the notebook top-to-bottom from the command line:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace DeepLearning_Practical_Exam_SetA.ipynb
   ```

## Repository Structure

```text
├── DeepLearning_Practical_Exam_SetA.ipynb   # Executed notebook with all 6 steps & plots
├── ann_diabetes_model.h5                    # Saved Step 1 ANN model
├── cnn_cifar10_model.h5                     # Saved Step 3 CNN model
├── rnn_airline_model.h5                     # Saved Step 4 SimpleRNN model
├── data/                                    # Cached CSVs and 5 sample images
├── outputs/                                 # 25 OpenCV outputs + opencv_5x5_grid.png
├── summary_report.md                        # ~400-word summary & reflection report
├── requirements.txt                         # Python package dependencies
├── Practical Exam - Set A.docx              # Exam specification document
└── README.md
```

## Video

- **Walkthrough Video (Face + Screen):** `PENDING_VIDEO_URL — Upload Practical_Exam_YourName_GRID.mp4 to Google Drive (Anyone with link) or YouTube (Unlisted) and paste the link here.`
