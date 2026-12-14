# Deep Learning Practical Exam — Summary Report

## Tasks and Datasets
This project implements five standalone Deep Learning and Computer Vision mini-projects inside a single reproducible notebook (`DeepLearning_Practical_Exam_SetA.ipynb`):

1. **ANN — Tabular Binary Classification:** Using the Pima Indians Diabetes dataset (`768` patient records, `8` clinical features), I replaced physiologically impossible zeros across five medical columns with non-zero column medians, standardised features on the training split, and trained a `16 -> 8 -> 1` Keras `Sequential` neural network to predict diabetes onset.
2. **OpenCV — Image Preprocessing Pipeline:** Using five diverse real-world images (`scene_castle.jpg`, `flower_sunflower.jpg`, `animal_cat.jpg`, `animal_dog.jpg`, and `object_coffee.jpg`), I built an automated OpenCV pipeline performing BGR-to-RGB conversion, `128×128` resizing, grayscale conversion, `5×5` Gaussian blurring, Canny edge detection (`100, 200`), and largest-contour bounding box localisation, saving all `25` per-operation images plus a `5×5` summary grid to `outputs/`.
3. **CNN — Multi-Class Image Classification:** Using a `20,000`-train / `4,000`-test subset of CIFAR-10 (`32×32` RGB images across `10` object classes), I built a two-block `Conv2D -> MaxPooling2D` network followed by `Flatten` and `Dense(64) -> Dense(10, softmax)` trained for `10` epochs.
4. **RNN — Univariate Time-Series Forecasting:** Using the `144`-month Monthly Airline Passengers dataset (Jan 1949 – Dec 1960), I scaled passenger counts with `MinMaxScaler`, constructed `132` chronological `12`-month sliding windows (`80%` train / `20%` test without shuffling), and trained a `SimpleRNN(50) -> Dense(1)` forecaster alongside an `LSTM(50)` comparison model.
5. **Transformers — Zero-Shot Sentiment Analysis:** Using Hugging Face's pre-trained `distilbert-base-uncased-finetuned-sst-2-english` pipeline without fine-tuning, I evaluated `25` custom movie review sentences (`10` positive, `10` negative, and `5` mixed/ambiguous sentences including Indian-English expressions such as *"timepass only"*, *"paisa vasool"*, and *"total bakwaas picture"*).

## Key Concepts Learned
Working across all five paradigms clarified how architectural inductive biases match data structure. The most insightful concept was contrasting **chronological sequence windowing in RNNs** against **parallel self-attention in Transformers**—especially observing why `SimpleRNN(50)` outperformed a higher-capacity `LSTM(50)` on just `105` short training sequences, and how binary SST-2 Transformers assign high confidence even to culturally mixed or neutral Indian-English reviews when no neutral class exists.

## Results Achieved
- **ANN (`ann_diabetes_model.h5`):** **74.68%** test accuracy (Precision `0.6531`, Recall `0.5926`, F1-Score `0.6214`).
- **OpenCV:** Complete `5×5` preprocessing grid and `26` image artifacts saved cleanly in `outputs/`.
- **CNN (`cnn_cifar10_model.h5`):** **62.60%** test accuracy (`1.1010` test loss) across `4,000` test images, well within the `55–70%` target.
- **RNN (`rnn_airline_model.h5`):** **45.22 passengers** test RMSE for `SimpleRNN(50)` (versus `58.52` passengers for `LSTM(50)`).
- **Transformer:** **95.00% (`19/20`)** accuracy on clear positive/negative reviews; `4/5` ambiguous sentences leaned `NEGATIVE` with `0.9620–0.9996` confidence.

## Next Steps with More Time and Compute
With additional time and GPU compute, I would upgrade the CIFAR-10 pipeline into a production-ready classifier using data augmentation, `BatchNormalization`, and transfer learning (`MobileNetV2` or `ResNet50`) trained on all `50,000` samples, paired with a lightweight FastAPI inference service and a fine-tuned multilingual/Hinglish sentiment classifier (`XLM-RoBERTa`) capable of three-way (`POS`/`NEU`/`NEG`) predictions.
