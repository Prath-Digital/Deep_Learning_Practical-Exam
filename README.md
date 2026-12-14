# Deep Learning Practical Exam — Set A

## Multi-Paradigm Implementation & Empirical Evaluation Across Tabular, Vision, Sequence & Language Models

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.21-orange.svg)](https://www.tensorflow.org/)
[![Keras 3](https://img.shields.io/badge/Keras-3.x-red.svg)](https://keras.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)](https://opencv.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/🤗%20Transformers-DistilBERT-yellow.svg)](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english)
[![Git LFS](https://img.shields.io/badge/Git%20LFS-Enabled-lightgrey.svg)](https://git-lfs.com/)
[![Status: Complete](https://img.shields.io/badge/Status-100%25%20Complete-brightgreen.svg)]()

---

## 📌 Executive Overview & Project Scope

Modern applied Deep Learning requires matching architectural inductive biases to the underlying structure of the data—dense feed-forward layers for tabular clinical records, deterministic computer-vision pipelines for spatial normalisation and contour localisation, convolutional hierarchies for multi-class imagery, recurrent state transitions for chronological time series, and self-attention transformers for contextual natural language.

This repository delivers **five standalone, end-to-end mini-projects** plus a cross-paradigm synthesis inside a single reproducible notebook ([`DeepLearning_Practical_Exam_SetA.ipynb`](DeepLearning_Practical_Exam_SetA.ipynb)), accompanied by saved Keras `.h5` models tracked via **Git LFS**, exported diagnostic plots, OpenCV visual evidence, and a concise written report ([`summary_report.md`](summary_report.md)).

### Core Paradigms Implemented:

1. **Step 1 — ANN (Tabular Binary Classification):** Median imputation of physiologically impossible zeros, stratified splitting, feature standardisation, and a compact `8 -> 16 -> 8 -> 1` Keras MLP on the Pima Indians Diabetes dataset.
2. **Step 2 — OpenCV (Image Preprocessing Pipeline):** Deterministic spatial normalisation (`128×128`), grayscale luminance conversion, `5×5` Gaussian denoising, Canny edge extraction, and largest-contour bounding box localisation across 5 diverse real-world images.
3. **Step 3 — CNN (Multi-Class Image Classification):** Two-block `Conv2D + MaxPooling2D` spatial feature extractor with `Flatten -> Dense(64) -> Dense(10, softmax)` evaluated on a `20,000` train / `4,000` test CIFAR-10 subset.
4. **Step 4 — RNN (Univariate Time-Series Forecasting):** Chronological `look_back=12` sliding-window forecasting on Monthly Airline Passengers using `SimpleRNN(50)` with a direct `LSTM(50)` comparative baseline.
5. **Step 5 — Transformers (Zero-Shot Sentiment Analysis):** Inference-only evaluation of `distilbert-base-uncased-finetuned-sst-2-english` across `25` custom movie reviews—probing standard English, mixed/ambiguous statements, and Indian-English / Hinglish phrasing.
6. **Step 6 — Cross-Model Comparison & Technical Reflection:** Quantitative summary matrix and architectural trade-off synthesis.

---

## 📊 Datasets Reference & Specifications

| Step               | Dataset / Input            | Source                                                                                           | Size & Split                                           | Target / Output                 | Key Preprocessing                                                                       |
| :----------------- | :------------------------- | :----------------------------------------------------------------------------------------------- | :----------------------------------------------------- | :------------------------------ | :-------------------------------------------------------------------------------------- |
| **1. ANN**         | Pima Indians Diabetes      | [Kaggle](https://www.kaggle.com/datasets/kumargh/pimaindiansdiabetescsv)                         | `768` rows × `9` cols (`614` train / `154` test)       | Binary `Outcome` (`0`/`1`)      | Non-zero median imputation on 5 medical columns; `StandardScaler` fit on train          |
| **2. OpenCV**      | 5 Real-World Images        | `data/images/` (`scene_castle`, `flower_sunflower`, `animal_cat`, `animal_dog`, `object_coffee`) | `5` RGB images (`440×640` to `968×640`)                | `25` per-step PNGs + `5×5` grid | BGR→RGB, `128×128` resize, Grayscale, `5×5` Gaussian blur, Canny `(100, 200)`, contours |
| **3. CNN**         | CIFAR-10 Subset            | `tensorflow.keras.datasets.cifar10` / [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html)       | `20,000` train / `4,000` test (`32×32×3`)              | `10` object classes             | Pixel scaling `/ 255.0`; one-hot encoding via `to_categorical()`                        |
| **4. RNN**         | Monthly Airline Passengers | [GitHub CSV](https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv) | `144` months → `132` windows (`105` train / `27` test) | Next-month `Passengers`         | `MinMaxScaler([0, 1])`; chronological `80/20` split (`shuffle=False`)                   |
| **5. Transformer** | 25 Custom Movie Reviews    | Authored in notebook (`10 POS`, `10 NEG`, `5 NEU`)                                               | `25` sentences (inference-only)                        | `POSITIVE` / `NEGATIVE` + score | Hugging Face `WordPiece` subword tokenisation inside `pipeline()`                       |

---

## 🔬 Core Architectures & Design Rationale

### 1. Artificial Neural Network (`ann_diabetes_model.h5`)

- **Architecture:** `Input(8) -> Dense(16, relu) -> Dense(8, relu) -> Dense(1, sigmoid)` (`289` trainable parameters).
- **Design Rationale:** With only `614` training rows, a compact funnel avoids memorising noise while capturing non-linear clinical interactions (e.g., elevated `Glucose` × `BMI`). Replacing physiological zeros (`374` in `Insulin`, `227` in `SkinThickness`, `35` in `BloodPressure`) with non-zero column medians prevents artificial feature collapse before `StandardScaler` normalisation.

### 2. OpenCV Preprocessing Pipeline (`outputs/`)

- **Pipeline:** `cv2.resize(128, 128) -> cv2.cvtColor(BGR2GRAY) -> cv2.GaussianBlur(5×5) -> cv2.Canny(100, 200) -> cv2.findContours()`.
- **Design Rationale:** Resizing enforces uniform spatial tensor shapes for downstream CNNs; grayscale reduces channel dimensionality when structure dominates hue; Gaussian smoothing suppresses background texture grain before Canny gradient thresholding; largest-contour bounding boxes localise the dominant foreground subject.

### 3. Convolutional Neural Network (`cnn_cifar10_model.h5`)

- **Architecture:** `Conv2D(32, 3×3, relu) -> MaxPooling2D(2×2) -> Conv2D(64, 3×3, relu) -> MaxPooling2D(2×2) -> Flatten() -> Dense(64, relu) -> Dense(10, softmax)` (`167,562` trainable parameters).
- **Design Rationale:** Shared `3×3` convolutional kernels extract translation-equivariant edges and textures, `2×2` max-pooling halves spatial dimensions (`4×` reduction per stage), and `Flatten()` converts the `(6, 6, 64)` spatial feature volume into a `2,304`-dim vector for 10-way softmax classification.

### 4. Recurrent Neural Network (`rnn_airline_model.h5`)

- **Architecture:** `Input(12, 1) -> SimpleRNN(50, tanh) -> Dense(1)` (`2,651` trainable parameters), trained with `adam` + `mse` alongside a `LSTM(50)` baseline.
- **Design Rationale:** Recurrent hidden state $h_{t-1}$ propagates trend and 12-month seasonality across the sliding window without shuffling future observations into the training set. On just `105` short sequences, `SimpleRNN(50)` converged to a lower test RMSE (**45.22** passengers) than the higher-parameter `LSTM(50)` (**58.52** passengers).

### 5. Pre-Trained Transformer Pipeline (`distilbert-base-uncased-finetuned-sst-2-english`)

- **Architecture:** 6-layer distilled bidirectional Transformer encoder pre-trained via masked language modelling and fine-tuned on SST-2 binary sentiment.
- **Design Rationale:** Parallel self-attention connects all tokens directly in one forward pass, yielding **95.00% (`19/20`)** accuracy on clear English reviews with zero training. Probing mixed and Indian-English sentences (_"timepass only"_, _"paisa vasool"_, _"total bakwaas picture"_) highlights two key limitations: binary SST-2 lacks a `NEUTRAL` class and subword-splits unfamiliar Hinglish vocabulary.

---

## 📈 Key Visualizations & Diagnostic Findings

### Step 1: ANN Training Curves & Confusion Matrix

|                 Training vs. Validation Accuracy (50 Epochs)                 |                     Training vs. Validation Loss (BCE)                     |
| :--------------------------------------------------------------------------: | :------------------------------------------------------------------------: |
|               ![ANN Accuracy](outputs/plots/ann_accuracy.png)                |                  ![ANN Loss](outputs/plots/ann_loss.png)                   |
| _Figure 1: Smooth accuracy progression without severe train/val divergence._ | _Figure 2: Monotonic decay in binary cross-entropy loss across 50 epochs._ |

|                                   Test Set Confusion Matrix (`154` Samples)                                    |
| :------------------------------------------------------------------------------------------------------------: |
|                        ![ANN Confusion Matrix](outputs/plots/ann_confusion_matrix.png)                         |
| _Figure 3: `74.68%` test accuracy (`[[83, 17], [22, 32]]`, Precision `0.6531`, Recall `0.5926`, F1 `0.6214`)._ |

---

### Step 2: OpenCV 5×5 Image Preprocessing Grid

|     5 Images × 5 Operations (`Original`, `Resized 128×128`, `Grayscale`, `Canny Edges`, `Largest Contour`)     |
| :------------------------------------------------------------------------------------------------------------: |
|                                ![OpenCV 5x5 Grid](outputs/opencv_5x5_grid.png)                                 |
| _Figure 4: End-to-end OpenCV preprocessing and largest-contour bounding box localisation saved in `outputs/`._ |

---

### Step 3: CNN Training Curves & Test Predictions (CIFAR-10)

|                    Training vs. Validation Accuracy (10 Epochs)                     |                         Training vs. Validation Loss (Categorical CE)                         |
| :---------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------: |
|                   ![CNN Accuracy](outputs/plots/cnn_accuracy.png)                   |                            ![CNN Loss](outputs/plots/cnn_loss.png)                            |
| _Figure 5: Validation accuracy climbs steadily across 10 epochs on the 20k subset._ | _Figure 6: Cross-entropy convergence yielding `1.1010` test loss and `62.60%` test accuracy._ |

|              10 Sample Test Predictions (Green = Correct, Red = Misclassified)               |
| :------------------------------------------------------------------------------------------: |
|               ![CNN Test Predictions](outputs/plots/cnn_test_predictions.png)                |
| _Figure 7: Visual inspection of true vs. predicted CIFAR-10 labels on held-out test images._ |

---

### Step 4: RNN Sequence Forecasting (Airline Passengers)

|                    Training MSE Loss vs. Epochs                     |                    Actual vs. Train (Blue) & Test (Orange) Forecast                    |
| :-----------------------------------------------------------------: | :------------------------------------------------------------------------------------: |
|          ![RNN Loss](outputs/plots/rnn_training_loss.png)           |         ![RNN Actual vs Predicted](outputs/plots/rnn_actual_vs_predicted.png)          |
| _Figure 8: Rapid MSE convergence over 50 epochs (`batch_size=16`)._ | _Figure 9: Chronological forecast achieving `13.77` train RMSE and `45.22` test RMSE._ |

---

### Step 5: Transformer Sentiment Confidence (25 Custom Reviews)

|                         DistilBERT Sentiment Confidence Across 25 Reviews (`Green = POSITIVE`, `Red = NEGATIVE`)                         |
| :--------------------------------------------------------------------------------------------------------------------------------------: |
|                               ![Transformer Sentiment Bars](outputs/plots/transformer_sentiment_bars.png)                                |
| _Figure 10: `19/20` (`95.00%`) accuracy on clear reviews; `4/5` ambiguous/Hinglish reviews lean `NEGATIVE` with high binary confidence._ |

---

## 🏆 Full Quantitative Results Matrix

| Step / Topic       | Task Type                        | Dataset Used                                      | Key Metric            | Result Achieved             | Execution Time | Saved Artifact                                               |
| :----------------- | :------------------------------- | :------------------------------------------------ | :-------------------- | :-------------------------- | :------------: | :----------------------------------------------------------- |
| **1. ANN**         | Tabular Binary Classification    | Pima Indians Diabetes (`768` rows, `8` features)  | Test Accuracy         | **74.68%** (F1: `0.6214`)   |   `0.07 min`   | [`ann_diabetes_model.h5`](ann_diabetes_model.h5)             |
| **2. OpenCV**      | Image Preprocessing              | 5 Custom Images (`data/images/`)                  | Pipeline Output       | `25` step PNGs + `5×5` grid |   `0.04 min`   | [`outputs/opencv_5x5_grid.png`](outputs/opencv_5x5_grid.png) |
| **3. CNN**         | Image Multi-Class Classification | CIFAR-10 Subset (`20,000` train / `4,000` test)   | Test Accuracy         | **62.60%** (Loss: `1.1010`) |   `0.36 min`   | [`cnn_cifar10_model.h5`](cnn_cifar10_model.h5)               |
| **4. RNN**         | Time-Series Regression           | Airline Passengers (`144` months, `look_back=12`) | Test RMSE             | **45.22** (`LSTM`: `58.52`) |   `0.10 min`   | [`rnn_airline_model.h5`](rnn_airline_model.h5)               |
| **5. Transformer** | Zero-Shot Sentiment Inference    | 25 Custom Reviews (`10 POS`, `10 NEG`, `5 NEU`)   | Clear Accuracy (`20`) | **95.00%** (`19/20`)        |   `0.13 min`   | DistilBERT SST-2 pipeline                                    |

---

## 💡 Key Technical Insights & Takeaways

- **Effort-to-Accuracy Champion:** Hugging Face's pre-trained `distilbert-base-uncased-finetuned-sst-2-english` achieved `95.00%` accuracy on clear reviews with zero training, though binary SST-2 overcommits with high confidence (`0.9620–0.9996`) on neutral or Hinglish reviews.
- **Why CNNs Outperform ANNs on Imagery:** Spatial weight sharing (`Conv2D`) and local downsampling (`MaxPooling2D`) preserve 2D topology and translation equivariance using `167,562` parameters, whereas flattening pixels into a dense MLP destroys spatial structure.
- **Small-Data Sequence Modelling:** On `105` short `12`-month windows, `SimpleRNN(50)` (`2,651` params) generalised better (`45.22` RMSE) than `LSTM(50)` (`58.52` RMSE) because fewer parameters converged cleanly within `50` epochs.
- **Production Next Steps:** Upgrade the CNN with full `50,000`-sample CIFAR-10 training, data augmentation, `BatchNormalization`/`Dropout` (or `MobileNetV2` transfer learning), and serve via FastAPI/ONNX; fine-tune `XLM-RoBERTa` for 3-class English/Hinglish sentiment.

---

## 🎥 Video

- **Walkthrough Video (Face + Screen):**
  <video src="Practical_Exam_Prath_Udhnawala_11120.mp4" controls width="640" height="360">Your environvent doesn't support this video</video>

---

## 📁 Repository Structure

```text
Deep_Learning_Practical-Exam/
├── DeepLearning_Practical_Exam_SetA.ipynb   # Executed master notebook (all 6 steps, 0 errors)
├── ann_diabetes_model.h5                    # Saved Step 1 ANN model (tracked via Git LFS)
├── cnn_cifar10_model.h5                     # Saved Step 3 CNN model (tracked via Git LFS)
├── rnn_airline_model.h5                     # Saved Step 4 SimpleRNN model (tracked via Git LFS)
├── summary_report.md                        # ~470-word technical summary & reflection
├── requirements.txt                         # Python package dependencies
├── .gitattributes                           # Git LFS tracking configuration (*.h5)
├── .gitignore                               # Ignores checkpoints, caches & local exam prompt
├── README.md                                # Project documentation & visual benchmark report
├── data/
│   ├── diabetes.csv                         # Pima Indians Diabetes dataset (768 rows)
│   ├── airline-passengers.csv               # Monthly Airline Passengers dataset (144 months)
│   └── images/                              # 5 source images for Step 2 OpenCV pipeline
└── outputs/
    ├── opencv_5x5_grid.png                  # Combined 5x5 OpenCV preprocessing grid
    ├── *_1_original.png ... *_5_contour.png # 25 individual per-image OpenCV operation outputs
    └── plots/                               # Extracted high-res diagnostic figures from notebook
```

---

## 💻 Installation & Reproduction Guide

### Prerequisites

- Python `3.10+` (tested on Python `3.12`)
- Git + [Git LFS](https://git-lfs.com/) (to pull `.h5` model weights)

### Step 1: Clone the Repository & Pull LFS Weights

```bash
git lfs install
git clone https://github.com/Prath-Digital/Deep_Learning_Practical-Exam.git
cd Deep_Learning_Practical-Exam
```

### Step 2: Create Virtual Environment & Install Dependencies

```bash
# Windows (PowerShell)
python -m venv dl_env
.\dl_env\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Step 3: Execute the Complete Notebook

```bash
jupyter nbconvert --to notebook --execute --inplace DeepLearning_Practical_Exam_SetA.ipynb
```

---

## ✅ Submission Checklist

- [x] **Top-to-Bottom Execution:** `DeepLearning_Practical_Exam_SetA.ipynb` runs cleanly with zero errors and all plots visible.
- [x] **Step 1 (ANN):** `model.summary()`, accuracy/loss curves, confusion matrix, `74.68%` test accuracy, and `ann_diabetes_model.h5` saved.
- [x] **Step 2 (OpenCV):** `5×5` grid and `25` individual per-operation images saved in `outputs/`.
- [x] **Step 3 (CNN):** Separate accuracy/loss curves, `62.60%` test accuracy, classification report, `10` test predictions (red/green), and `cnn_cifar10_model.h5` saved.
- [x] **Step 4 (RNN):** Chronological `look_back=12` split, actual vs. predicted chart, `45.22` test RMSE (+ `LSTM` comparison), and `rnn_airline_model.h5` saved.
- [x] **Step 5 (Transformer):** `25`-sentence DataFrame (`95.00%` clear accuracy + Indian-English analysis) and horizontal confidence bar chart displayed.
- [x] **Step 6 (Summary & Report):** Results summary table, written reflection, `summary_report.md`, `requirements.txt`, and Git LFS configured.
- [x] **Video & Push:** Record `Practical_Exam_YourName_GRID.mp4`, paste link under `## Video`, commit, and push to GitHub.
