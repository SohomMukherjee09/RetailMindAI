# Day 01 — RetailMind: Customer Churn Prediction

## Product Vision & Objective
RetailMind AI is an end-to-end retail AI platform built incrementally. Day 1 establishes the platform's ML backbone by shipping a baseline customer-churn prediction pipeline (`notebooks/day01_churn_eda.ipynb`) to flag at-risk customers from day one.

## Pipeline Summary
- **Dataset:** `data/Telco-Customer-Churn.csv` (7,043 rows × 21 columns; target `Churn`: `No` = 5,174, `Yes` = 1,869).
- **Cleaning:** Dropped `customerID`, converted `TotalCharges` to numeric with `errors="coerce"` (11 missing values), and mapped `Churn` (`Yes` → `1`, `No` → `0`).
- **Split:** Stratified 80/20 train-test split (`random_state=42`, 1,409 test rows: 1,035 `0`, 374 `1`).
- **Preprocessing:** `ColumnTransformer` with `SimpleImputer(strategy="median")` + `StandardScaler()` for numeric features, and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` for categorical features.
- **Baseline Model:** `LogisticRegression(max_iter=200)`.
- **Saved Artifact:** `models/logistic_reg.joblib` (persisted with `joblib.dump`).

### Baseline Evaluation Metrics

| Metric               |          Result |
| -------------------- | --------------: |
| Accuracy             | 0.8055 (80.55%) |
| Churn Precision (1)  | 0.6572 (65.72%) |
| Churn Recall (1)     | 0.5588 (55.88%) |
| Churn F1-score (1)   | 0.6000 (60.00%) |
| ROC-AUC              |          0.8419 |

Confusion Matrix (`[[TN, FP], [FN, TP]]`): `[[926, 109], [165, 209]]`

### Key Takeaways
- Accuracy alone (80.55%) does not tell the full story on an imbalanced churn dataset (~26.5% churners).
- Baseline churn recall is **0.5588** (209 of 374 churners caught, 165 missed) with a strong baseline **ROC-AUC of 0.8419**.
- Subsequent days measure churn-model improvements against this Day 1 baseline.

# Day 02 — RetailMind: Customer Churn Prediction

## Objective
Train and compare three machine learning models to predict customer churn, prioritizing **recall for the churn class (`Yes`)** to identify at-risk customers.

## Models Compared
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

All models use the same stratified train-test split (`random_state=67`) and 5-fold stratified cross-validation (`random_state=42`), ensuring a fair comparison.

## Results

| Model | CV Recall (Yes) | Hold-out Recall | Precision | F1-score | Accuracy | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **SVM** | **0.5064** | 0.4989 | **0.6436** | **0.5621** | **0.7939** | 0.7973 |
| Decision Tree | 0.4993 | **0.5161** | 0.4820 | 0.4984 | 0.7246 | 0.6581 |
| Random Forest | 0.4857 | 0.4839 | 0.6209 | 0.5439 | 0.7848 | **0.8087** |

## Champion Model: SVM

SVM was selected because it achieved the **highest mean cross-validation recall for churn (`0.5064`)**, making it the best choice under our predefined selection criterion.

Although Decision Tree achieved slightly higher hold-out recall, SVM provided a better balance of recall, precision, F1-score, and accuracy. Random Forest achieved the highest ROC-AUC.

## Saved Artifacts
- `models/churn_pipeline_champion.joblib` — selected SVM pipeline
- Day 01 model artifact — preserved separately

## Day 02 Outcome
Successfully compared three models on a shared hold-out set, selected SVM using cross-validation churn recall, and documented the decision for reproducibility and auditing.

**Next:** Improve churn detection by tuning classification thresholds and analyzing false negatives.

# Day 04 — Feature Engineering & Ensembles

## Phase-1 Deliverable

Engineered four domain features: tenure bucket, charge ratio, month-to-month contract flag, and online-security flag. Each candidate uses a leakage-safe preprocessing pipeline. `SelectKBest(f_classif, k=30)` is fitted inside cross-validation folds.

| Model | CV Recall | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|
| Day 3 SVM (recorded) | **0.8355** | **0.8209** | 0.5876 | 0.8093 |
| XGBoost + SelectKBest | 0.7940 | 0.7995 | 0.6242 | **0.8405** |
| Random Forest + SelectKBest | 0.7492 | 0.7380 | 0.6216 | 0.8329 |
| Random Forest | 0.7378 | 0.7460 | **0.6277** | 0.8394 |

## Day 4 Outcome

XGBoost with SelectKBest is the strongest new Day 4 ensemble, improving test ROC-AUC and F1 over the Day 3 SVM. The Day 3 SVM remains the recall leader, so it should be retained when recall is the sole model-selection metric. The fitted Day 4 XGBoost pipeline, including preprocessing and feature selection, is saved as `models/churn_pipeline_day4.joblib`.



# Day 05 — Neural Networks & ANN (Keras)

## Deliverable

`src/day05.ipynb` contains a Keras MNIST warm-up and a churn ANN using normalized inputs, two ReLU hidden layers, a sigmoid output, dropout, and early stopping on validation loss. Run the notebook from the repository root after installing TensorFlow in the project environment. It saves `models/churn_ann_day5.keras` and writes `data/reports/day5_model_comparison.csv`.

## Benchmark status and interpretation

The historical Phase 1 champion is the Day 3 SVM, selected for cross-validation churn recall of **0.8355** and recorded test recall of **0.8209**. The available Day 4 report used a separate engineered feature set and lists XGBoost + SelectKBest at test recall **0.7995**, F1 **0.6242**, and ROC-AUC **0.8405**. Those historical figures are context, not a head-to-head result: they do not share a verified test feature schema.

The Day 5 notebook evaluates the ANN and the persisted Day 4 pipeline on the same Day 4 feature rows and split, then saves their metrics. The Day 3 SVM model artifact is not present in this repository, so its historical score cannot honestly be presented as a fresh same-row benchmark. TensorFlow is also not installed in the checked-in `.venv`; run the notebook in a TensorFlow-enabled environment to produce actual ANN metrics. No ANN outcome is claimed until that run is completed.

## When to use which

For this modest-sized structured churn dataset, start with the classical champion: it is cheaper to train, easier to inspect, and has a recorded recall advantage. Use the ANN only if its same-split results improve the business-priority metric enough to justify extra training and serving complexity. Neural networks become a stronger fit when RetailMind has substantially more rows, unstructured inputs such as product images/text, or shared representations across several tasks.

**Next:** Day 6 moves to CNN-based product-photo categorization.

# Day 6 — CNN — Image Classification

**Notebook:** `notebooks/day06_cnn_fashion_mnist.ipynb` *(Contains saved outputs)*

## Overview

Day 6 adds RetailMind AI's first computer vision module for automated product catalog tagging using TensorFlow/Keras:

1. **Fashion-MNIST Prototype (`tf.keras.datasets.fashion_mnist`):** Validated a `Conv2D(32) -> MaxPooling2D -> Conv2D(64) -> MaxPooling2D -> Flatten -> Dense(128) -> Dropout(0.3) -> Dense(10)` CNN on 28×28 grayscale images (60,000 train / 10,000 test, 5 epochs).
2. **Real Fashion Product Images (`data/fashion-product-images-small`):** Filtered to the top 10 `articleType` categories (400 samples/class on CPU = 4,000 images; 2,720 train / 480 val / 800 test) resized to `96x96`, built a `tf.data` pipeline with Keras augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`), and trained a 3-block CNN (`Conv2D(32/64/128) -> MaxPooling2D -> GlobalAveragePooling2D -> Dense(128) -> Dropout(0.35) -> Dense(10)`) for 6 epochs with `EarlyStopping`.
3. **Evaluation & Persistence:** Evaluated both models with classification reports and confusion matrices, and saved the catalog classifier to `src/models/catalog_classifier_v1.keras` along with `src/models/catalog_classifier_v1_classes.json`.

## Observed Results

| Dataset / Model | Split / Setup | Test Accuracy | Test Loss |
|---|---|---:|---:|
| Fashion-MNIST Prototype | 10 classes, 28×28 grayscale, 5 epochs | **0.8952** (89.52%) | 0.2883 |
| Fashion Product Images CNN (`catalog_classifier_v1`) | Top 10 `articleType`, 96×96 RGB, 6 epochs (CPU) | **0.4013** (40.13%) | 1.6102 |

- **Per-class highlights (Catalog CNN):** `Sunglasses` (F1 **0.64**, recall **0.99**), `Watches` (F1 **0.47**), `Sports Shoes` (F1 **0.44**), `Shirts` (F1 **0.43**), and `Tshirts` (F1 **0.43**). Visually similar or fine-grained classes like `Casual Shoes` (F1 **0.05**) and `Handbags` (F1 **0.14**) motivate upgrading to transfer learning (`MobileNetV2`) in Day 7.

# Day 8 — Explainable Vision
## RetailMind AI Increment

## Scenario

RetailMind AI is an end-to-end retail AI platform built one module at a time.

Day 7 introduced a transfer-learning image classifier for fashion products.

Day 8 makes that classifier **explainable**.

Instead of returning only:

```text
Prediction: Footwear
Confidence: 0.91
```

RetailMind can now also show **which image regions contributed to that prediction**.

---

# Objective

Add Grad-CAM explainability to the existing Day-7 transfer-learning classifier.

The workflow is:

```text
Product Image
      ↓
Day-7 Classifier
      ↓
Predicted Product Category
      ↓
Gradients
      ↓
Final Convolutional Features
      ↓
Grad-CAM
      ↓
Heatmap
      ↓
Image + Heatmap Overlay
```

No new classifier is trained during Day 8.

---

# Dataset

Reuse the dataset from Day 7:

```text
Fashion Product Images
Kaggle: paramaggarwal/fashion-product-images-small
```

Expected structure:

```text
RetailMind/
│
├── data/
│   └── fashion-product-images-small/
│       ├── styles.csv
│       └── images/
│           ├── 1163.jpg
│           ├── 1164.jpg
│           └── ...
│
├── day7_best.keras
├── day8_explainable_vision.ipynb
└── README_day8_explainable_vision.md
```

---

# Libraries

The vision and explainability workflow uses:

```text
TensorFlow
Keras
Matplotlib
```

TensorFlow/Keras handles:

- model loading;
- image preprocessing;
- inference;
- convolutional feature maps;
- gradient calculation;
- heatmap resizing; and
- artifact saving.

Matplotlib is used for visual inspection and alpha-blended overlays.

---

# Reuse Day-7 Model

Day 8 does **not** train another classifier.

The existing Day-7 model is loaded using:

```python
keras.models.load_model(...)
```

The saved model is expected to contain the transfer-learning classifier from the previous increment.

Example:

```text
Product Image
      ↓
MobileNetV2
      ↓
Feature Extraction
      ↓
Classification Head
      ↓
Product Category
```

Day 8 adds explainability around this existing prediction pipeline.

---

# Important: Class Names

The class names must have exactly the **same order used during Day-7 training**.

For example:

```python
CLASS_NAMES = [
    "Accessories",
    "Apparel",
    "Footwear",
    "Free Items",
    "Personal Care",
    "Sporting Goods"
]
```

This is only an example.

If the Day-7 classifier used different classes or a different order, update `CLASS_NAMES` before running Grad-CAM.

The number of class names must equal:

```python
model.output_shape[-1]
```

---

# Image Preprocessing

Day-8 inference preprocessing must exactly match Day 7.

If the Day-7 saved Keras model already contains:

```text
Resizing
Rescaling
MobileNetV2 preprocessing
```

then Day 8 should send the image into that model without repeating those transformations.

If Day-7 preprocessing occurred outside the saved model, `prepare_for_model()` must be updated to reproduce it.

Incorrect preprocessing can produce incorrect predictions and therefore meaningless Grad-CAM explanations.

---

# What is Grad-CAM?

Grad-CAM means:

```text
Gradient-weighted Class Activation Mapping
```

It helps answer:

> Which spatial areas of this product image contributed most strongly to the predicted category?

Suppose RetailMind predicts:

```text
Footwear
```

Grad-CAM examines how strongly different convolutional feature maps influenced the `Footwear` score.

The important feature maps are combined to create a heatmap.

---

# Grad-CAM Workflow

```text
Image
  ↓
CNN / Transfer Model
  ↓
Final Convolutional Feature Maps
  ↓
Predicted Class Score
  ↓
Calculate Gradients
  ↓
Average Gradients
  ↓
Weight Feature Maps
  ↓
Combine Maps
  ↓
ReLU
  ↓
Normalize
  ↓
Grad-CAM Heatmap
```

---

# Why the Final Convolutional Layer?

Early CNN layers usually learn simple patterns such as:

```text
edges
corners
lines
textures
```

Later convolutional layers contain higher-level spatial information about object structure.

Grad-CAM therefore commonly uses the final convolutional feature map because it combines:

```text
high-level semantic information
+
spatial information
```

---

# Gradient Calculation

The notebook uses:

```python
tf.GradientTape()
```

Conceptually we calculate:

```text
How much would the predicted class score change
if each convolutional feature map changed?
```

Large gradients indicate feature maps that strongly influence the prediction.

---

# Global Average of Gradients

The gradients are averaged spatially.

Conceptually:

```text
Feature Map 1 → weight 1
Feature Map 2 → weight 2
Feature Map 3 → weight 3
...
```

These weights tell Grad-CAM how important each feature map is for the selected class.

---

# Creating the Heatmap

The weighted feature maps are combined:

```text
Feature Map 1 × Gradient Weight 1
+
Feature Map 2 × Gradient Weight 2
+
...
```

Negative values are removed using:

```text
ReLU
```

The result is normalized to:

```text
0 → low relevance
1 → high relevance
```

---

# Heatmap Overlay

The Grad-CAM map is resized to the original model-input image size.

Matplotlib overlays it on top of the product image using alpha blending:

```text
Original Product Image
        +
Semi-Transparent Heatmap
        ↓
Explainable Prediction
```

Typical heatmap interpretation:

```text
Red / Yellow → stronger influence
Blue         → weaker influence
```

The exact colors come from Matplotlib's `jet` color map.

---

# RetailMind Explainability Function

The notebook combines classification and explanation into:

```python
explain_prediction(image_path)
```

The function:

1. loads the product image;
2. preprocesses it using the Day-7 setup;
3. predicts its class;
4. records model confidence;
5. calculates Grad-CAM;
6. resizes the heatmap;
7. displays the explanation overlay; and
8. returns structured explanation data.

Conceptually:

```text
explain_prediction("product.jpg")

        ↓

Prediction:
Footwear

Confidence:
0.91

        +

Grad-CAM overlay
```

This provides one interface for RetailMind's explainable vision functionality.

---

# Good Grad-CAM Evidence

A useful explanation should generally highlight the actual object.

Examples:

### Shoe

Expected activation:

```text
shoe body
sole
upper shape
```

### Shirt

Expected activation:

```text
torso region
sleeves
garment boundaries
```

### Watch

Expected activation:

```text
watch face
strap
```

### Bag

Expected activation:

```text
bag body
handles
overall silhouette
```

---

# Warning Signs

Grad-CAM can reveal suspicious model behaviour.

For example, if RetailMind predicts:

```text
Footwear
```

but the heatmap focuses primarily on:

```text
white background
image corner
watermark
border
```

the model may have learned a **spurious correlation**.

That means it may be predicting using irrelevant image characteristics instead of the product itself.

---

# Grad-CAM Limitations

Grad-CAM should not be interpreted as absolute proof of why a neural network produced a prediction.

It is a useful diagnostic visualization.

Limitations include:

- heatmaps can be coarse;
- different CNN layers can produce different explanations;
- high activation does not prove causation;
- explanations can look convincing even for incorrect predictions;
- low-resolution feature maps lose precise object boundaries.

Therefore Grad-CAM should be combined with:

```text
prediction accuracy
confusion matrix
manual inspection
domain knowledge
```

---

# Explain Several Images

One explanation is not enough.

The notebook evaluates multiple product images.

When reviewing Grad-CAM results, ask:

```text
Does attention consistently stay on the product?

Does it move to the correct product parts?

Does it focus on backgrounds?

Do incorrect predictions have suspicious attention?

Are different categories using reasonable visual regions?
```

This provides a basic qualitative trust check.

---

# Saved Artifact

The notebook saves a heatmap under:

```text
artifacts/day8/gradcam_heatmap.png
```

The existing Day-7 classifier remains the prediction model.

Day 8 adds explanation around that model rather than replacing it.

---

# Phase-2 Architecture

After completing Day 8, the RetailMind vision flow becomes:

```text
                     RetailMind Vision
                           │
                           ▼
                     Product Image
                           │
                           ▼
                Day-7 Transfer Classifier
                           │
                 ┌─────────┴─────────┐
                 ▼                   ▼
          Product Category        Confidence
                 │
                 ▼
          Day-8 Grad-CAM
                 │
                 ▼
         Explanation Heatmap
                 │
                 ▼
        Explainable Prediction
```

This closes the explainable-classification portion of Phase 2.

---

# Not Required for Day 8

The project specification mentions:

```text
Image Segmentation
Background Removal
```

These are concepts only for this increment.

They are **not implemented** in the Day-8 notebook.

The required implementation is:

```text
Day-7 classifier
+
Grad-CAM
+
heatmap overlay
+
combined explain_prediction() function
```

---

# Day 8 Deliverables

The completed project contains:

- loading the Day-7 transfer-learning model;
- loading Fashion Product Images;
- consistent Day-7 inference preprocessing;
- identification of convolutional feature maps;
- `tf.GradientTape` gradient calculation;
- Grad-CAM weight calculation;
- Grad-CAM heatmap generation;
- heatmap normalization;
- heatmap resizing;
- Matplotlib image overlay;
- predictions and confidence values;
- multiple-image explanation testing;
- saved explanation artifacts; and
- a reusable `explain_prediction()` function.

---

# Final Checklist

Before Git upload:

- [ ] Day-7 model loads successfully.
- [ ] No new model is trained.
- [ ] `CLASS_NAMES` matches Day-7 exactly.
- [ ] Image preprocessing matches Day-7.
- [ ] Product prediction succeeds.
- [ ] Final convolutional layer is identified.
- [ ] Grad-CAM heatmap is generated.
- [ ] Heatmap is normalized.
- [ ] Overlay displays correctly.
- [ ] Multiple images are inspected.
- [ ] Attention is checked for background shortcuts.
- [ ] `explain_prediction()` works.
- [ ] Heatmap artifact is saved.
- [ ] Notebook runs from top to bottom.

---

# Git Upload

```bash
git add day8_explainable_vision.ipynb README_day8_explainable_vision.md
git commit -m "Add Day 8 Grad-CAM explainable vision"
git push
```

If the Day-7 `.keras` model is large, keep it out of normal Git unless Git LFS is configured.

---

# Key Takeaway

Before Day 8, RetailMind could answer:

```text
What product category is this?
```

After Day 8, RetailMind can answer:

```text
What product category is this?
        +
Which part of the image influenced that decision?
```

That turns the existing classifier into a more transparent and inspectable vision module.

# Day 09 — LSTM-Based Demand Forecasting
### RetailMind AI | Time-Series Forecasting Module

## 1. Project Overview

The objective of Day 9 was to develop a time-series forecasting module using **Recurrent Neural Networks (RNNs) and Long Short-Term Memory (LSTM)** networks to predict future product demand across multiple retail stores.

Retail businesses need reliable demand forecasts to make inventory decisions. Underestimating demand can lead to stockouts and lost revenue, while overestimating demand can result in excess inventory and increased holding costs.

This increment introduces a deep-learning-based forecasting component into RetailMind AI, using historical sales patterns to predict the next sales observation for individual store-item combinations.

**Business Objective:**
- Forecast product demand using historical sales.
- Learn temporal dependencies from sequential sales data.
- Evaluate forecasting performance using regression metrics.
- Generate predictions for unseen test observations.
- Save the trained model for integration into the RetailMind inventory-planning module.

---

## 2. Dataset

**Dataset:** Store Item Demand Forecasting Challenge (Kaggle)

The dataset contains historical daily sales records for multiple stores and products.

### Dataset Features

| Feature | Description |
|---|---|
| date | Daily sales transaction date |
| store | Unique store identifier |
| item | Unique product identifier |
| sales | Number of units sold |

### Dataset Characteristics

- Training records: 912,000
- Number of stores: 10
- Number of unique products: 50
- Total store-item combinations: 500
- Granularity: Daily sales
- Target variable: `sales`

### Initial Data Inspection

Performed exploratory data analysis to understand the dataset before constructing time-series sequences.

Operations included:
- Dataset dimensions and structural inspection.
- Data type verification.
- Missing-value checks.
- Duplicate-record checks.
- Minimum and maximum sales inspection.
- Date-range inspection.
- Unique store and product identification.

The dataset was inspected for missing values and duplicate records before model preparation.

---

## 3. Technical Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations and sequence generation |
| TensorFlow | Deep learning framework |
| Keras | LSTM model construction and training |
| Matplotlib | Forecast visualization |
| Scikit-learn | MAE and MSE evaluation metrics |

---

## 4. Methodology & Implementation

The forecasting pipeline was implemented through the following stages.

### Step 1 — Data Preparation

Loaded the training and test datasets using Pandas.

The historical sales data was organized by individual store-item combinations.

Each combination represents an independent daily sales time series.

This ensures that the model learns product-specific and store-specific historical sales patterns rather than treating all sales observations as one continuous sequence.

### Step 2 — Sales Normalization

Applied Min-Max normalization to the sales target.

Formula:

\[
X_{scaled}=\frac{X-X_{min}}{X_{max}-X_{min}}
\]

Normalization helps stabilize the numerical scale of the input data and supports more effective neural network optimization.

The original sales scale was restored after prediction using the inverse transformation.

### Step 3 — Sliding Window Sequence Generation

Implemented a sliding-window approach to convert historical time-series data into supervised learning samples.

**Configuration:**
- Look-back window: 30 days
- Prediction horizon: Next observation
- Input features: Historical sales
- Target: Sales on the following day

For example:

| Input Sequence | Target |
|---|---|
| Day 1–30 | Day 31 |
| Day 2–31 | Day 32 |
| Day 3–32 | Day 33 |

Used NumPy's `sliding_window_view()` to efficiently generate overlapping sequences.

This allowed the historical time series to be transformed into input-output pairs suitable for LSTM training.

### Step 4 — Temporal Train-Validation Split

Instead of randomly splitting the time-series observations, the most recent 30 days from each store-item combination were reserved for validation.

- Training: Historical observations excluding the last 30 days.
- Validation: Last 30 days, with the preceding 30 days retained as input context.

This preserves chronological ordering and provides a more realistic evaluation of forecasting performance.

### Step 5 — LSTM Model Architecture

Implemented a Sequential neural network using TensorFlow/Keras.

**Model architecture:**

```python
model = Sequential([
    tf.keras.Input(shape=(30, 1)),
    LSTM(32),
    Dropout(0.2),
    Dense(1)
])
```

**Architecture breakdown:**

| Layer | Configuration | Purpose |
|---|---|---|
| Input | (30, 1) | Accepts 30 historical sales observations |
| LSTM | 32 units | Learns temporal dependencies |
| Dropout | 0.2 | Helps reduce overfitting |
| Dense | 1 neuron | Produces next-step sales prediction |

### Step 6 — Model Compilation

The model was compiled using:

- Optimizer: Adam
- Loss function: Mean Squared Error (MSE)
- Evaluation metric: Mean Absolute Error (MAE)

```python
model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)
```

### Step 7 — Model Training

Training configuration:

| Parameter | Value |
|---|---|
| Epochs | 15 |
| Batch size | 64 |
| Optimizer | Adam |
| Loss | MSE |
| Validation data | Chronological holdout |
| LSTM units | 32 |
| Dropout | 0.2 |

The model was trained using the generated training sequences and evaluated against the validation sequences after each epoch.

### Step 8 — Model Evaluation

Predictions were generated on the validation dataset.

The normalized predictions and actual values were converted back to their original sales scale before calculating the evaluation metrics.

Two regression metrics were used.

**Mean Absolute Error (MAE)**

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
\]

MAE measures the average absolute difference between actual and predicted sales.

**Root Mean Squared Error (RMSE)**

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}
\]

RMSE penalizes larger prediction errors more heavily than MAE.

### Step 9 — Prediction Visualization

Used Matplotlib to visualize actual versus predicted sales over the first 200 validation observations.

This provides a visual sanity check of how closely the LSTM follows the observed sales patterns.

### Step 10 — Test Prediction and Model Export

Generated predictions for the Kaggle test dataset using the most recent 30 historical observations for each store-item combination.

The normalized predictions were converted back into the original sales scale, and negative predictions were clipped to zero.

The resulting predictions were exported as:

`submission_lstm.csv`

The trained Keras model was saved as:

`demand_lstm.keras`

---

## 5. Model Performance

### Validation Results

| Evaluation Metric | Result |
|---|---:|
| MAE | **6.7457** |
| RMSE | **8.9832** |

### Training Observations

The model was trained for 15 epochs.

| Epoch | Training MAE | Validation MAE |
|---|---:|---:|
| 1 | 0.0333 | 0.0330 |
| 5 | 0.0287 | 0.0288 |
| 10 | 0.0284 | 0.0284 |
| 12 | 0.0283 | 0.0277 |
| 15 | 0.0282 | 0.0292 |

*The epoch-level MAE values are calculated on normalized sales data, whereas the final evaluation metrics are calculated after inverse transformation.*

### Interpretation

The final validation MAE of approximately 6.75 indicates that predictions differ from actual sales by around 6.75 units on average.

The RMSE of approximately 8.98 indicates that larger forecasting errors also contribute to the overall prediction error.

The training and validation metrics remained relatively close throughout training, suggesting that the model did not exhibit a substantial training-validation performance gap.

These results establish an initial LSTM forecasting baseline for RetailMind AI. Further comparisons against statistical and machine-learning baselines are necessary before considering the model suitable for production inventory decisions.

---

## 6. Engineering Challenges & Resolutions

### Challenge 1 — Converting Time Series into Supervised Learning Data

**Problem:**

LSTM networks require sequential input tensors, whereas the original dataset contains individual daily sales records.

**Resolution:**

Implemented a sliding-window sequence generator using NumPy's `sliding_window_view()`.

This converted historical sales into fixed-length 30-day sequences with the following observation as the target.

### Challenge 2 — Preventing Temporal Data Leakage

**Problem:**

Random train-validation splitting can introduce future observations into training data, resulting in unrealistic forecasting evaluation.

**Resolution:**

Used chronological splitting within each store-item group, reserving the latest 30 days for validation.

The validation inputs were constructed using the preceding 30 days as historical context.

### Challenge 3 — Handling Multiple Store-Item Time Series

**Problem:**

The dataset contains 500 independent store-item combinations. Combining them without grouping could create artificial relationships between unrelated sales observations.

**Resolution:**

Grouped the dataset by `store` and `item` and generated sequences independently for every combination.

### Challenge 4 — TensorFlow GPU Compatibility on Windows

**Problem:**

During training, TensorFlow reported that native Windows GPU support was unavailable for TensorFlow versions 2.11 and above.

Even though the development machine contained an NVIDIA GPU, the installed TensorFlow environment could not utilize it through the standard native Windows configuration.

**Resolution:**

The model was successfully trained using CPU execution.

This allowed development and experimentation to continue without blocking the forecasting implementation.

### Challenge 5 — Multi-Day Test Forecasting

**Problem:**

The Kaggle test dataset requires predictions across multiple future dates, whereas the implemented LSTM architecture predicts one next-step observation.

**Resolution:**

Implemented a simple baseline inference strategy that predicts the next sales value for each store-item combination using its latest 30 historical observations.

The resulting prediction is assigned to the corresponding test records.

**Limitation:** This is not a recursive multi-step forecasting strategy. The same forecast is assigned to every future date of a given store-item combination. It should be improved before production use.

---

## 7. Project Deliverables

| Artifact | Description |
|---|---|
| `demand_lstm.keras` | Trained LSTM model |
| `submission_lstm.csv` | Generated Kaggle test predictions |
| Day 9 notebook | Complete implementation and evaluation |
| README.md | Technical documentation |

---

## 8. Current Limitations & Future Improvements

Although the initial LSTM pipeline is implemented, several improvements can strengthen forecasting accuracy and production readiness.

**Planned improvements:**

1. **Recursive Multi-Step Forecasting:** Generate sequential predictions for every future date rather than repeating a single prediction.

2. **Feature Engineering:** Introduce day-of-week, month, seasonal and holiday-related features.

3. **Scaling Improvements:** Fit normalization parameters only on the training partition to avoid validation-data leakage.

4. **Hyperparameter Optimization:** Experiment with LSTM units, look-back windows, batch sizes and learning rates.

5. **Baseline Comparison:** Compare LSTM against persistence, moving-average and traditional forecasting models.

6. **Advanced Architectures:** Experiment with stacked LSTM, GRU and other sequence-modeling architectures.

7. **Inventory Integration:** Use predicted demand as an input to inventory replenishment and stock-level planning.

---

## 9. Business Relevance — RetailMind AI

This module establishes the forecasting foundation for the inventory-planning component of RetailMind AI.

The intended downstream workflow is:

```text
Historical Sales Data
        |
        v
Store-Item Time Series
        |
        v
Data Normalization
        |
        v
30-Day Sliding Windows
        |
        v
LSTM Demand Forecasting
        |
        v
Predicted Product Demand
        |
        v
Inventory Planning
        |
        v
Replenishment Decisions
```

The long-term objective is to transform historical retail transactions into actionable demand signals that can support inventory optimization.

---

## 10. Key Learnings

Through this increment, the following concepts were implemented and explored:

- Fundamentals of RNN and LSTM architectures.
- Sequential data preparation for deep learning.
- Sliding-window time-series transformations.
- Min-Max normalization and inverse scaling.
- Chronological validation strategies.
- LSTM model construction using Keras.
- Training with Adam optimization and MSE loss.
- Regression evaluation using MAE and RMSE.
- Model serialization using the Keras `.keras` format.
- Generating predictions for unseen time-series observations.

---

## 11. Conclusion

Day 9 successfully introduced a deep-learning-based time-series forecasting module into RetailMind AI.

An LSTM model was trained on historical sales sequences from multiple stores and products, achieving a validation MAE of **6.7457** and RMSE of **8.9832** on the original sales scale.

The implementation covers the complete initial forecasting workflow, from historical data preparation and sequence generation to model training, evaluation, visualization and test prediction generation.

The saved model provides a foundation for subsequent inventory-planning functionality.

**Status:** Initial LSTM forecasting pipeline implemented. Multi-step forecasting and further model optimization remain future improvements.

---

*RetailMind AI — An incremental end-to-end retail intelligence platform.*
# RetailMind AI — Day 10: Seq2Seq & Attention Forecasting

## Overview

Day 10 upgrades the RetailMind AI demand forecasting module from the Day 9 single-step LSTM to a **multi-horizon sequence-to-sequence (Seq2Seq) model with temporal attention**.

The model reads the previous 30 days of sales and predicts the next 14 days in one forward pass. An attention layer allows each decoder forecast step to weight the encoder's historical hidden states differently.

The implementation uses TensorFlow / Keras for neural-network modeling. Pandas and NumPy are used for data preparation and metric calculations.

## Dataset and continuity with Day 9

This increment carries forward the dataset actually used in the Day 9 implementation:

- **Dataset:** Store Item Demand Forecasting
- **Training file:** `data/store_item_demand/train.csv`
- **Test file:** `data/store_item_demand/test.csv`
- **Series identifiers:** `store`, `item`
- **Target:** daily `sales`
- **History window:** 30 days
- **Forecast horizon:** 14 days
- **Evaluation holdout:** final 30 days per series; the first 14 days are used for the comparable forecast evaluation.

The notebook also includes a basic Rossmann input branch (`Store`, `Date`, `Sales`) if that dataset is used instead. The primary configuration follows the Store Item Demand data from Day 9.

## Architecture

### Encoder

An LSTM encoder reads the 30-day historical sequence and returns:
- The full sequence of hidden states.
- The final hidden state.
- The final cell state.

### Decoder

The encoder's final hidden state is repeated across the 14 forecast positions. A decoder LSTM initialized with the encoder states produces a sequence of decoder outputs.

### Temporal attention

Keras `Attention` compares decoder outputs with all encoder hidden states. For each future time step, it generates a context vector that summarizes the relevant parts of the 30-day history.

The context vector is concatenated with the decoder output and passed through a time-distributed Dense layer to produce one sales prediction per forecast day.

**Input shape:** `(batch, 30, 1)`  
**Output shape:** `(batch, 14, 1)`

## Day 9 baseline comparison

A Day 9-style single-step LSTM is trained in the notebook using:
- 30-day look-back
- LSTM with 32 units
- Dropout of 0.2
- Dense output layer
- Adam optimizer and MSE loss

At evaluation time, the single-step model is run recursively: each predicted day is appended to the input window to forecast the next day. Both models are evaluated on the same held-out 14-day periods.

## Evaluation

The notebook calculates:
- **MAE:** mean absolute error in sales units.
- **RMSE:** root mean squared error in sales units.
- **MAPE:** percentage error over non-zero actual values.
- **Horizon-wise MAE:** separate error for each day ahead.

It also plots:
- Training and validation loss.
- Actual versus predicted demand over a 14-day example.
- Attention weights across the 30 historical input days and 14 forecast steps.

No metric values are hard-coded in this README. Run the notebook and fill in the table below with the generated results.

| Model | MAE | RMSE | MAPE (non-zero actuals) |
|---|---:|---:|---:|
| Day 9 single-step LSTM (recursive) | _Run notebook_ | _Run notebook_ | _Run notebook_ |
| Day 10 Seq2Seq + Attention | _Run notebook_ | _Run notebook_ | _Run notebook_ |

The model should be considered an improvement only if the measured errors support that conclusion. Compare horizon-wise performance as well as the overall metrics.

## Attention analysis

The attention visualization is a matrix with:
- Rows representing forecast days 1–14.
- Columns representing historical days in the 30-day encoder window.
- Cell values representing the attention weight assigned to each historical position.

The visualization helps inspect which parts of the recent history the decoder uses at different forecast horizons. Attention weights are descriptive model diagnostics; they should not be interpreted as proof of causation.

## Multi-week inference and artifacts

The trained Seq2Seq model predicts future test dates in consecutive 14-day blocks. For each block, predictions are appended to the history before the next block is generated. The final block is trimmed to match the number of requested test dates.

Generated artifacts:

```text
models/
├── demand_seq2seq_attention.keras
└── demand_lstm_day09_baseline.keras

data/reports/
├── day10_model_comparison.csv
├── day10_horizon_metrics.csv
└── day10_per_series_metrics.csv

submission_seq2seq_attention.csv
```

The saved attention model is also accompanied in the notebook by an attention-visualization model built from the trained network.

## Challenges and design considerations

1. **Multi-step error accumulation:** recursive one-step forecasts can accumulate errors as predictions are fed back into the next input window.
2. **Sequence-to-sequence learning:** the decoder must learn the full future sequence rather than a single next-day value.
3. **Attention dimensions:** attention aligns each decoder time step with the encoder's complete history; the attention matrix therefore has 14 forecast rows and 30 history columns.
4. **Scaling:** one global min-max scaler is fitted on the pre-holdout training values and reused for all series and predictions.
5. **Compute and memory:** sliding windows can create a large training set. A seven-day stride and a configurable maximum number of windows keep the lab run manageable.
6. **Limited features:** this version uses sales history only. Calendar effects, promotions, holidays, prices, and store metadata are not included.
7. **Evaluation scope:** the comparable evaluation horizon is 14 days, even though the holdout contains 30 days. The remaining holdout days are not included in the headline metrics.

## How to run

1. Place the dataset in `data/store_item_demand/` with `train.csv` and `test.csv`.
2. Open `src/day10_seq2seq_attention_forecasting.ipynb` (or the downloaded notebook location) in Jupyter or VS Code.
3. Activate the TensorFlow environment used for the RetailMind forecasting work.
4. Run all cells in order.
5. Review the overall and horizon-wise metrics, plus the attention heatmap.
6. Copy the actual metric values into the evaluation table above.
7. Inspect the generated Kaggle submission before uploading it.

If the notebook is running slowly, reduce `MAX_TRAIN_WINDOWS`, `EPOCHS`, or `BATCH_SIZE`. Keep the evaluation split and forecast horizon unchanged when comparing model variants.

## Suggested Git commit

```bash
git add src/day10_seq2seq_attention_forecasting.ipynb README_Day10.md
git commit -m "Day 10: Add Seq2Seq attention demand forecasting"
git push
```

Do not commit the raw Kaggle dataset. Follow the repository's existing `.gitignore` rules for data files and generated model weights.

## Conclusion

Day 10 introduces multi-horizon demand forecasting to RetailMind AI. An LSTM encoder–decoder with temporal attention predicts two weeks of demand from a 30-day history, while a recursively evaluated Day 9-style LSTM provides the baseline. The experiment reports overall and horizon-specific errors, visualizes attention weights, saves the Keras model, and generates multi-week test forecasts for procurement planning.
# Day 11 — GANs & VAEs: Image Augmentation
## RetailMind AI Increment

## Scenario

RetailMind AI is an end-to-end retail AI platform built incrementally, one module per day. The Day 11 increment uses a Generative Adversarial Network (GAN) to create synthetic fashion-product images for an under-represented category.

The goal is to improve class balance and then re-measure the existing Day 6/7 image classifier using per-class metrics.

## Objective

Build a TensorFlow/Keras image-augmentation workflow that:

1. Reads the Fashion Product Images dataset.
2. counts product categories;
3. identifies or accepts a rare target category;
4. trains a DCGAN on that category;
5. inspects generated samples for realism and mode collapse;
6. saves only approved synthetic images;
7. folds them into a balanced training directory; and
8. compares per-class recall before and after augmentation.

## Dataset

Use the Kaggle dataset:

```text
paramaggarwal/fashion-product-images-small
```

Expected structure after extraction:

```text
RetailMind/
├── data/
│   └── fashion-product-images-small/
│       ├── styles.csv
│       └── images/
│           ├── 1163.jpg
│           ├── 1164.jpg
│           └── ...
```

The notebook uses the `masterCategory` column by default. You may switch to `subCategory` or `articleType` if that matches the Day 6/7 classifier.

## Libraries

Model and image-processing code uses TensorFlow/Keras. Python standard-library modules are used for paths, CSV parsing, file copying, and reports.

## Approach

### 1. Identify the thin category

The notebook counts categories in `styles.csv`. Set `TARGET_CATEGORY` from the weakest class in the Phase-2 confusion matrix. If left as `None`, the notebook selects the smallest category with at least `MIN_REAL_IMAGES` usable images.

### 2. Prepare images

Images are:

- decoded with TensorFlow;
- resized to `64 × 64`;
- converted to RGB; and
- normalized to `[-1, 1]` for the generator's `tanh` output.

### 3. Train a DCGAN

The generator maps a random latent vector to a `64 × 64 × 3` image.

The discriminator learns to distinguish real target-category images from generated images.

Training alternates between:

```text
Discriminator: real images → 1, generated images → 0
Generator: generated images → discriminator should output 1
```

### 4. Quality and mode-collapse checks

The notebook saves sample grids during training and calculates a simple diversity score from pairwise distances between generated images.

This score is only a warning signal. Final retention requires visual inspection. Reject images with severe artifacts, repeated near-identical samples, incorrect silhouettes, or unrealistic colors/backgrounds.

### 5. Build the augmented training set

Approved images are saved under:

```text
artifacts/day11/approved_synthetic/<target-category>/
```

The notebook can then copy them into a separate balanced training directory. It does not overwrite the original dataset.

### 6. Re-measure fairness and accuracy

Use the same Day 6/7 classifier architecture, split, preprocessing, random seed, and training settings before and after augmentation. Compare:

- overall accuracy;
- per-class recall;
- macro-average recall;
- target-category recall; and
- confusion matrices.

A fair comparison changes only the training images, not the test set.

## Suggested repository structure

```text
RetailMind/
├── data/
│   └── fashion-product-images-small/
├── artifacts/
│   └── day11/
│       ├── checkpoints/
│       ├── sample_grids/
│       ├── generated_candidates/
│       ├── approved_synthetic/
│       └── augmentation_report.csv
├── notebooks/
│   └── RetailMind_Day11_GAN_Image_Augmentation.ipynb
└── README_Day11_GAN_Image_Augmentation.md
```

## Important configuration

Update these notebook variables before running:

```python
DATASET_ROOT = PROJECT_ROOT / "data" / "fashion-product-images-small"
CATEGORY_COLUMN = "masterCategory"
TARGET_CATEGORY = None
MIN_REAL_IMAGES = 50
IMAGE_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 50
```

For a serious run, 50 epochs is a starting point rather than a guarantee. GAN quality depends on category size, visual variability, and training stability.

## Acceptance criteria

- A target category is selected from the Phase-2 evidence.
- Only target-category images train the GAN.
- Generated sample grids are inspected.
- Mode-collapse evidence is documented.
- Synthetic images are stored separately from originals.
- The original test set remains unchanged.
- Per-class metrics are compared before and after augmentation.
- Accuracy/fairness claims are based on recorded metrics, not visual impression alone.

## Caveats

Synthetic images can reinforce dataset bias, create duplicates, or reduce classifier quality. Do not assume that more images automatically improve fairness. Keep synthetic-to-real ratios conservative at first, such as 25% to 50% additional samples for the thin category, then validate against the unchanged test set.

## Git upload

```bash
git add README_Day11_GAN_Image_Augmentation.md notebooks/RetailMind_Day11_GAN_Image_Augmentation.ipynb
git add artifacts/day11/augmentation_report.csv
git commit -m "Add Day 11 GAN image augmentation increment"
git push
```

Avoid committing large checkpoints or thousands of generated images unless Git LFS is configured.

# RetailMind AI — Day 12: Transformers & BERT

## Overview

This increment upgrades RetailMind AI's text-intelligence capability using a pretrained **BERT (`bert-base-uncased`)** model from Hugging Face Transformers.

The notebook covers two NLP tasks:

1. **Amazon review sentiment classification** — fine-tune BERT to classify reviews as positive or negative.
2. **Support-ticket routing** — derive a small set of ticket categories from review text, then fine-tune the same BERT backbone for multi-class routing.

It also builds TF-IDF + Logistic Regression baselines so the transformer can be evaluated against a lighter classical approach.

## Dataset

- **Source:** Hugging Face `fancyzhx/amazon_polarity` (Amazon Polarity).
- **Fields used:** `title`, `content`, and `label`.
- **Target:** `0 = negative`, `1 = positive`.
- **Sampling:** the notebook uses a reproducible subset (12,000 training examples and 3,000 test examples by default) to keep the exercise manageable in a 60-minute lab.
- **Text preparation:** title and review content are concatenated into one text field.

The full Amazon Polarity dataset is substantially larger. Increase the sample sizes only when compute resources allow.

## Implementation

### 1. Classical sentiment baseline

A scikit-learn pipeline applies:
- TF-IDF vectorization (unigrams and bigrams)
- Logistic Regression

This establishes a reference score on the same sampled train/test data.

### 2. BERT sentiment classifier

- Load `bert-base-uncased` tokenizer.
- Tokenize review text with truncation and a maximum sequence length of 128.
- Convert token IDs and attention masks into PyTorch datasets.
- Fine-tune `AutoModelForSequenceClassification` with two output classes.
- Evaluate accuracy, precision, recall, F1-score, and the confusion matrix.

### 3. Support-ticket routing

Amazon Polarity does not contain support-ticket categories. To demonstrate the routing workflow, the notebook creates **weak labels** using keyword rules for four categories:

| Category | Example matching terms |
|---|---|
| `delivery` | shipping, delivery, arrived, late, tracking |
| `billing` | price, charged, payment, refund, cost |
| `product_quality` | broken, defective, damaged, faulty, quality |
| `account_support` | account, login, password, customer service |

Rows that do not match any category are excluded. A TF-IDF baseline and a multi-class BERT model are trained on the resulting data.

**Data-quality warning:** these are heuristic labels, not verified support-ticket annotations. Their evaluation scores measure agreement with the keyword-derived labels and should not be presented as real-world ticket-routing accuracy. A production system should use actual support tickets with human-reviewed labels.

### 4. Model persistence and pipeline integration

The notebook saves model/tokenizer artifacts under:

```text
artifacts/day12/
├── bert_sentiment/
└── bert_ticket_router/
```

It also exports:

```text
artifacts/day12/day12_model_comparison.csv
```

The `predict_sentiment()` function demonstrates replacing the previous classical sentiment predictor with BERT inference. The ticket model is exposed through `predict_ticket_category()`.

For a deployed service, load each model once at application startup rather than reloading it for every request. Keep the tokenizer, model, label mapping, and preprocessing logic versioned together.

## Evaluation

The notebook reports:
- Accuracy for TF-IDF and BERT sentiment models.
- Per-class precision, recall, and F1 for sentiment.
- Confusion matrix for sentiment.
- Accuracy and per-class precision, recall, and F1 for ticket routing.
- A CSV comparison of both models across both tasks.

**Results are generated when the notebook is executed.** No metric values are hard-coded in this README because they depend on the sampled data, package versions, hardware, and training run. Add your actual results below after execution.

| Task | Model | Accuracy |
|---|---|---:|
| Review sentiment | TF-IDF + Logistic Regression | _Fill after run_ |
| Review sentiment | Fine-tuned BERT | _Fill after run_ |
| Ticket routing | TF-IDF + Logistic Regression | _Fill after run_ |
| Ticket routing | Fine-tuned BERT | _Fill after run_ |

Compare the measured BERT lift with the added training/inference cost. BERT is justified only if the quality improvement is meaningful for the product's requirements.

## Challenges and considerations

1. **Dataset size:** the complete Amazon Polarity corpus is large, so a subset is used for a time-boxed lab.
2. **Compute requirements:** fine-tuning BERT is much heavier than fitting TF-IDF. A CUDA GPU is recommended; CPU execution may take significantly longer.
3. **Sequence length:** limiting inputs to 128 tokens controls memory and training time, but truncates some long reviews.
4. **Synthetic ticket labels:** review text is not the same as real support-ticket text. Keyword-derived labels are suitable for demonstrating the workflow, not production validation.
5. **Class imbalance:** category counts and per-class metrics should be checked. Accuracy alone can hide poor performance on minority classes.
6. **Deployment cost:** model size, latency, memory, and throughput should be measured before replacing a lightweight model in a production service.

## How to run

1. Open `day12_transformers_bert_text_intelligence.ipynb` in Jupyter or VS Code.
2. Use a Python environment with PyTorch installed.
3. Install the required packages if needed:

```bash
pip install -U transformers datasets accelerate scikit-learn pandas numpy
```

4. Run the notebook from top to bottom.
5. Review the metrics and weak-label examples.
6. Copy the actual metric values into the evaluation table above.
7. Integrate the saved sentiment model into the existing RetailMind sentiment module.

## Suggested Git commit

```bash
git add day12_transformers_bert_text_intelligence.ipynb README_Day12.md
git commit -m "Add Day 12 BERT sentiment and ticket routing"
git push
```

## Conclusion

Day 12 adds a transformer-based text classification path to RetailMind AI. BERT is fine-tuned for review sentiment and reused as the backbone for a support-ticket routing demonstration. The notebook benchmarks both tasks against TF-IDF and persists the trained artifacts for integration. The final model choice should be based on measured quality gains, verified ticket labels, and deployment cost—not accuracy alone.
# Day 13 — NLP & Classical Text Processing
## RetailMind AI Increment

## Scenario

RetailMind AI is an end-to-end retail AI platform built incrementally, one module per day.

Each daily increment adds a new AI/ML capability to the same RetailMind codebase.

For **Day 13**, the goal is to add a **review analytics and sentiment analysis module** using classical Natural Language Processing techniques.

Customer reviews contain valuable information about:

- Customer satisfaction
- Product quality
- Product issues
- Delivery experience
- Common complaints
- Positive product features
- Overall customer sentiment

This increment converts raw customer review text into useful sentiment signals.

---

# Objective

Build a classical NLP pipeline that processes Amazon product reviews and predicts whether a review has **positive or negative sentiment**.

The complete workflow is:

```text
Amazon Reviews
      ↓
Text Cleaning
      ↓
Lowercasing
      ↓
Noise Removal
      ↓
Tokenization
      ↓
Stopword Removal
      ↓
TF-IDF Vectorization
      ↓
Classical ML Classifier
      ↓
Sentiment Prediction
      ↓
Model Evaluation
      ↓
Informative Terms
      ↓
Persist Model
```

This model acts as the **classical sentiment baseline** for RetailMind.

Later increments can replace or compare this model with more advanced NLP models such as BERT.

---

# Dataset

The recommended dataset is:

## Amazon Product Reviews

Dataset:

```text
amazon_polarity
```

The dataset contains Amazon customer reviews labelled by sentiment.

A Kaggle Amazon reviews dataset may also be used.

Example:

```text
Review:
"This product is excellent and works perfectly."

Sentiment:
Positive
```

Another example:

```text
Review:
"Very poor quality. It stopped working after two days."

Sentiment:
Negative
```

---

# Dataset Features

Depending on the version of the dataset, columns may include:

```text
title
content
label
```

For this project, the main inputs are:

```text
content → customer review
label   → sentiment
```

The notebook renames these internally as:

```text
review
sentiment
```

If the dataset uses different column names, update:

```python
TEXT_COLUMN = "content"
LABEL_COLUMN = "label"
```

---

# Libraries Used

The Day 13 increment focuses on:

```text
NLTK
scikit-learn
```

The notebook also uses:

```text
pandas
re
pickle
```

for dataset handling, text cleaning, and model persistence.

---

# 1. Text Cleaning

Raw customer reviews contain unnecessary information such as:

```text
URLs
HTML tags
punctuation
numbers
special characters
uppercase/lowercase variations
```

Example raw review:

```text
"This Product is AMAZING!!! I loved it :) https://example.com"
```

After cleaning:

```text
product amazing loved
```

The cleaning pipeline performs:

```text
Raw Review
    ↓
Convert to lowercase
    ↓
Remove URLs
    ↓
Remove HTML
    ↓
Remove numbers
    ↓
Remove punctuation
    ↓
Tokenize words
    ↓
Remove stopwords
    ↓
Clean Review
```

---

# 2. Lowercasing

All text is converted to lowercase.

Example:

```text
"This PRODUCT Is Amazing"
```

becomes:

```text
"this product is amazing"
```

This prevents words such as:

```text
Product
PRODUCT
product
```

from being treated as different words.

---

# 3. Noise Removal

Regular expressions are used to remove unwanted characters.

For example:

```text
"This product is AMAZING!!! 100% recommended."
```

may become:

```text
this product is amazing recommended
```

This reduces unnecessary variation in the text.

---

# 4. Tokenization

Tokenization splits a sentence into individual words or tokens.

Example:

```text
"This product is really good"
```

becomes:

```text
["This", "product", "is", "really", "good"]
```

NLTK tokenization is used for this step.

---

# 5. Stopword Removal

Stopwords are common words that often provide little sentiment information.

Examples:

```text
the
is
a
an
and
of
to
in
```

Example:

```text
"this product is really good"
```

After stopword removal:

```text
"product really good"
```

This allows the model to focus more on meaningful terms.

---

# 6. TF-IDF Vectorization

Machine-learning models cannot directly understand text.

The cleaned reviews therefore need to be converted into numerical features.

This project uses:

```text
TF-IDF
```

TF-IDF stands for:

```text
Term Frequency - Inverse Document Frequency
```

It gives more importance to useful terms while reducing the importance of extremely common words.

Example:

```text
Review 1:
"excellent product"

Review 2:
"poor product"
```

TF-IDF converts these reviews into numerical feature vectors that can be provided to the machine-learning model.

---

# 7. N-Grams

The TF-IDF vectorizer uses:

```python
ngram_range=(1, 2)
```

This means the model can learn:

### Unigrams

Single words:

```text
excellent
broken
quality
waste
```

### Bigrams

Two-word combinations:

```text
very good
poor quality
highly recommend
waste money
```

Bigrams can provide additional sentiment information compared with individual words alone.

---

# 8. Train/Test Split

The dataset is divided into:

```text
Training Data
Testing Data
```

Example split:

```text
80% → Training
20% → Testing
```

The training data is used to learn the sentiment model.

The testing data is kept separate and used to evaluate how well the trained model performs on unseen reviews.

A fixed:

```python
random_state=42
```

is used to make the split reproducible.

Stratification is also used to preserve the sentiment class distribution.

---

# 9. Sentiment Classification Model

The classical baseline classifier used in this project is:

```text
Logistic Regression
```

The complete machine-learning pipeline is:

```text
Clean Review
      ↓
TF-IDF
      ↓
Logistic Regression
      ↓
Positive / Negative
```

Logistic Regression works well as a baseline for sparse TF-IDF text features.

It also provides model coefficients that can be inspected to understand which terms contribute strongly to positive or negative predictions.

---

# 10. Scikit-Learn Pipeline

TF-IDF and Logistic Regression are combined using a scikit-learn Pipeline.

Conceptually:

```text
Review
   ↓
TfidfVectorizer
   ↓
LogisticRegression
   ↓
Prediction
```

Using a Pipeline keeps preprocessing and prediction together.

It also helps prevent incorrect preprocessing of test data.

The TF-IDF vectorizer is fitted using training data.

The test data is only transformed using the vocabulary learned from the training data.

---

# 11. Model Training

The model learns relationships between TF-IDF features and sentiment labels.

For example, the model may learn that words such as:

```text
excellent
perfect
amazing
love
great
```

are more strongly associated with positive sentiment.

Words such as:

```text
broken
waste
poor
worst
disappointed
```

may be more strongly associated with negative sentiment.

The actual terms depend on the training dataset.

---

# 12. Model Evaluation

The trained sentiment model is evaluated using multiple classification metrics.

The project calculates:

```text
Accuracy
Precision
Recall
F1 Score
Classification Report
Confusion Matrix
```

---

# 13. Accuracy

Accuracy measures the proportion of predictions that were correct.

Formula:

```text
Accuracy = Correct Predictions / Total Predictions
```

Accuracy is useful for an overall view of model performance.

---

# 14. Precision

Precision measures:

```text
Out of the reviews predicted as a class,
how many predictions were correct?
```

For the positive class:

```text
Precision = TP / (TP + FP)
```

High precision means the model produces relatively few false-positive predictions.

---

# 15. Recall

Recall measures:

```text
Out of the reviews that actually belong to a class,
how many did the model correctly identify?
```

For the positive class:

```text
Recall = TP / (TP + FN)
```

High recall means the model misses relatively few positive reviews.

---

# 16. F1 Score

F1 combines Precision and Recall.

Formula:

```text
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

F1 is useful when both precision and recall matter.

---

# 17. Confusion Matrix

The confusion matrix shows:

```text
True Negative
False Positive
False Negative
True Positive
```

It provides more detail than accuracy alone.

It helps identify whether the model is making more errors on positive or negative sentiment.

---

# 18. Informative Terms

One important goal of the RetailMind review analytics module is not just predicting sentiment.

It should also help understand **why customers are happy or unhappy**.

Logistic Regression assigns coefficients to TF-IDF features.

Terms with large positive coefficients are strongly associated with positive sentiment.

Terms with large negative coefficients are strongly associated with negative sentiment.

Example positive terms might include:

```text
excellent
perfect
amazing
great
love
highly recommend
```

Example negative terms might include:

```text
waste
broken
poor
disappointed
worst
poor quality
```

These terms can provide useful product-level insights.

However, model coefficients show **association rather than causation**. Important findings should be checked against the original customer reviews.

---

# 19. Predicting New Reviews

After training, RetailMind can classify previously unseen reviews.

Example:

```text
Input:
"This product is excellent and works perfectly"

Prediction:
Positive
```

Another example:

```text
Input:
"Poor quality and completely useless"

Prediction:
Negative
```

This capability can later be integrated into a RetailMind API or dashboard.

---

# 20. Model Persistence

Retraining the sentiment model every time RetailMind starts would be inefficient.

Therefore, the trained pipeline is persisted.

The saved artifact is:

```text
review_sentiment_model.pkl
```

The persisted object contains:

```text
TF-IDF Vectorizer
+
Logistic Regression Model
```

The saved pipeline can later be loaded and used to predict new reviews without retraining.

---

# 21. RetailMind Integration

The Day 13 increment adds a new review analytics capability to RetailMind.

Conceptually:

```text
RetailMind AI
    |
    |-- Previous AI/ML modules
    |
    |-- Review Analytics
            |
            |-- Text Cleaning
            |-- Tokenization
            |-- Stopword Removal
            |-- TF-IDF
            |-- Sentiment Classifier
            |-- Product Insights
            |-- Persisted Model
```

This module remains part of the RetailMind codebase and can be reused by future increments.

---

# 22. Future BERT Upgrade

Day 13 establishes the **classical NLP baseline**.

A later increment can replace:

```text
TF-IDF
+
Logistic Regression
```

with a transformer model such as:

```text
BERT
```

The classical model remains useful because it provides:

- A performance baseline
- Faster training
- Lower computational requirements
- Easier interpretation
- Informative feature coefficients

The future transformer model can then be compared against this baseline.

---

# Project Structure

A simple project structure is:

```text
RetailMind/
│
├── amazon_reviews.csv
│
├── day13_nlp_classical_text_processing.ipynb
│
├── review_sentiment_model.pkl
│
└── README.md
```

As RetailMind grows, the model and review-processing functions can be moved into dedicated modules.

---

# Day 13 Workflow

```text
1. Load Amazon reviews
        ↓
2. Inspect dataset
        ↓
3. Handle missing reviews
        ↓
4. Lowercase text
        ↓
5. Remove noise
        ↓
6. Tokenize
        ↓
7. Remove stopwords
        ↓
8. Create cleaned reviews
        ↓
9. Train/Test split
        ↓
10. TF-IDF vectorization
        ↓
11. Train Logistic Regression
        ↓
12. Predict test sentiment
        ↓
13. Evaluate model
        ↓
14. Extract informative terms
        ↓
15. Predict new reviews
        ↓
16. Save trained pipeline
        ↓
17. Reload and test model
```

---

# Day 13 Deliverables

The completed increment contains:

- Amazon review dataset loading
- Text cleaning
- Lowercasing
- URL removal
- HTML removal
- Punctuation and noise removal
- NLTK tokenization
- NLTK stopword removal
- TF-IDF feature extraction
- Unigrams
- Bigrams
- Train/test splitting
- Logistic Regression sentiment classifier
- Accuracy
- Precision
- Recall
- F1 score
- Classification report
- Confusion matrix
- Informative positive terms
- Informative negative terms
- New-review sentiment prediction
- Saved review sentiment model
- Reloadable review-processing pipeline

---

# Conclusion

In Day 13 of RetailMind AI, a complete classical NLP sentiment-analysis baseline was added to the platform.

Raw Amazon customer reviews are transformed from unstructured text into numerical TF-IDF features and classified using Logistic Regression.

The module not only predicts whether reviews are positive or negative but also exposes informative terms that can help identify customer satisfaction signals and recurring product issues.

The trained pipeline is persisted so other RetailMind components can reuse it.

This classical NLP baseline also prepares RetailMind for a future upgrade to transformer-based sentiment analysis using BERT.


---

# Day 14 — Pretrained Summarization & Grounded Support LLM

**Notebook:** `notebooks/day14.ipynb` *(Contains saved outputs)*

## What Is Happening

Day 14 expands RetailMind AI into **generative text summarization** and **grounded conversational customer support** across two parts:

1. **Pretrained Review Summarization (`facebook/bart-large-cnn`):**
   - Loads all `.parquet` files from `data/amazon_reviews/`, maps `label` (`0` → `Negative`, `1` → `Positive`), strips whitespace, drops empty reviews, and concatenates `title + ". " + content` into `review_text`.
   - Total cleaned dataset shape: **`(1,300,000, 4)`** (**654,514** Positive, **645,486** Negative, **0** missing titles/reviews).
   - Uses Hugging Face `pipeline("summarization", model="facebook/bart-large-cnn")` on CPU. `summarize_reviews()` takes the first `max_reviews=10` reviews, slices each to 300 characters (`" | ".join(selected)`), and generates a summary (`max_length=120`, `min_length=30`, `do_sample=False`).
   - **Observed limitation:** Because `bart-large-cnn` is fine-tuned on single CNN/DailyMail news articles, joining 10 unrelated product reviews causes the model to copy a few sentences nearly verbatim rather than synthesizing themes across all 10 products.

2. **Grounded Customer Support Bot (`gemini-3.5-flash-lite`):**
   - Wraps the `google-genai` SDK in `LLMClient` (`model="gemini-3.5-flash-lite"`, `temperature=0.2`, `max_output_tokens=300`).
   - Implements `RetailSupportBot`, which loads `data/product_catalog.json` into a strict system prompt (`build_support_system_prompt`) instructing the model to answer *only* from store policies and the product catalog and never invent prices, specs, or policy exceptions.
   - Maintains a sliding `max_turns=10` conversation history (`[system_message] + last 20 messages`).

## Observed Outputs

- **BART Summarization Output:**
  - **Positive Summary:** *"This CD just oozes LIFE. Vocals are jusat STUUNNING and lyrics just kil. One of the best game music soundtracks - for a game I didn't really play."*
  - **Negative Summary:** *"DVD player crapped out after one year. Batteries died within a year .... I bought this charger in Jul 2003 and it worked OK for a while. The design is nice and convenient."*
- **`LLMClient` Single-Turn Return Policy Check:**
  - Confirmed RetailMind's **30-day return policy** for items in original condition with receipt/proof of purchase.
- **`RetailSupportBot` Multi-Turn Grounded Test:**
  1. *"Is the AeroBrew Smart Coffee Maker in stock and how much is it?"* → Confirmed in stock at **$89.99**.
  2. *"Does it qualify for free shipping?"* → Confirmed it qualifies for free standard shipping (orders over **$50**, 3–5 business days).
  3. *"Do you offer a 5-year warranty?"* → Correctly declined a 5-year warranty, cited the **1-year limited manufacturer warranty**, and referred to `support@retailmind.ai`.

---

# Day 15 — Text-to-Image Product Marketing (Stable Diffusion)

**Notebook:** `notebooks/day15.ipynb` *(Contains partial output: device check only; generation cells not executed)*

## What Is Happening

Day 15 introduces **generative product photography** for RetailMind marketing campaigns using `diffusers`:

- **Catalog & Prompt Engineering:** Loads `data/product_catalog.json` (with a 3-SKU fallback: `RM-101` AeroBrew Smart Coffee Maker, `RM-102` PulseQuiet Wireless Headphones, `RM-103` HydroTrack Insulated Water Bottle). Defines `BRAND_STYLES` (`editorial`, `lifestyle`, `minimal_studio`), `CATEGORY_SETTINGS`, `DEFAULT_NEGATIVE_PROMPT`, and `build_product_prompt()` to construct consistent brand prompts.
- **Diffusion Pipeline:** Configures `AutoPipelineForText2Image` with `stable-diffusion-v1-5/stable-diffusion-v1-5` and `DPMSolverMultistepScheduler` (`torch.float16` + `enable_model_cpu_offload()` + `enable_attention_slicing()` on CUDA; `torch.float32` on CPU).
- **Campaign Generation Plan:** Generates `512x512` hero images (`num_inference_steps=25`) for `RM-101` (`editorial`, `seed=101`, `guidance_scale=7.5`), `RM-102` (`minimal_studio`, `seed=202`, `guidance_scale=8.0`), and `RM-103` (`lifestyle`, `seed=303`, `guidance_scale=7.5`), saving outputs and metadata to `outputs/day15_marketing/prompt_library.json`.
- **CFG Sweep & Reproducibility:** Sweeps `guidance_scale` across `[5.0, 7.5, 10.0]` on `RM-101` (`RM-101_cfg_comparison.png`) and verifies deterministic reproduction from `prompt_library.json`.

## Observed Outputs

- **Cell 0 (`torch` device check):** `Running on: cpu`
- **Cells 1–7:** No saved outputs (the Stable Diffusion image generation cells were not executed on CPU).

---

# Day 16 — Image-to-Image Campaign Variations & Promo Clip

**Notebook:** `notebooks/day16.ipynb` *(No saved outputs — 0/1 cells)*

## What Is Happening

Day 16 is a single-cell **image-to-image (img2img) campaign variation and video assembly** pipeline built on `AutoPipelineForImage2Image`:

1. **Setup & Catalog Init Image:** Auto-locates `data/fashion-product*/images/*.jpg`, resizes the first catalog image to `512x512` (LANCZOS), and saves `outputs/day16_campaign/00_original_catalog.png`. Uses `steps=20` (`float16`) on CUDA or `steps=8` (`float32`) on CPU.
2. **2D Parameter Sweep (`strength` × `guidance_scale`):** Loads `stable-diffusion-v1-5/stable-diffusion-v1-5` with `DPMSolverMultistepScheduler` and applies a luxury editorial marble-backdrop prompt across `strength = [0.35, 0.55, 0.75]` and `guidance_scale = [6.0, 8.5]` (`seed=42`, 6 total variations). Saves individual images and a `3x2` comparison grid at `outputs/day16_campaign/sweep/sweep_grid.png`.
3. **Curation:** Filters balanced variations (`0.35 <= strength <= 0.60`) into `outputs/day16_campaign/curated/` to preserve product fidelity while applying on-brand styling.
4. **Promo Clip Assembly:** Creates smooth transition frames between keyframes (`hold_frames=8`, `steps_between=12` using `PIL.Image.blend`) and exports `outputs/day16_campaign/promo_clip.mp4` at `12 fps` (falling back to `promo_clip.gif` if video encoding is unavailable).
5. **Asset Manifest:** Writes `outputs/day16_campaign/campaign_manifest.json` indexing the source image, prompt, sweep grid, curated paths, and promo clip.

---

# Day 17 — Multimodal Catalog Search (CLIP) & Voice Reply (MMS-TTS)

**Notebook:** `notebooks/day17.ipynb` *(No saved outputs — 0/2 cells)*

## What Is Happening

Day 17 builds a **multimodal product search and voice-response prototype** combining OpenAI CLIP and Meta MMS-TTS:

1. **Multimodal Indexing (`openai/clip-vit-base-patch32`):**
   - Loads `styles.csv` and `images/` from `data/fashion-product*/`.
   - Encodes up to `max_items = 80` catalog products using `CLIPModel` and `CLIPProcessor`: extracts L2-normalized image features (`get_image_features`) and text features (`get_text_features` on `"{productDisplayName} - {baseColour} {subCategory}"`), then combines them via `0.7 * img_vec + 0.3 * txt_vec` and re-normalizes.
2. **Dual-Mode Retrieval (`rank_results`, `top_k=3`):**
   - **Text Search:** Embeds `"blue casual men shirt"` with CLIP's text encoder and ranks catalog items by cosine similarity.
   - **Image Search:** Embeds the first indexed catalog photo (`items[0]["image_path"]`) with CLIP's image encoder and retrieves the top-3 visually/semantically similar items.
3. **Text-to-Speech Voice Reply (`facebook/mms-tts-eng`):**
   - Formats a spoken recommendation using the top text-search hit, synthesizes audio with `VitsModel` (`set_seed(42)`), saves `outputs/day17_voice/recommendation.wav`, and displays an inline `IPython.display.Audio` widget.

---

# Day 18 — Vector Knowledge Base & FAISS Indexing

**Notebook:** `notebooks/day18.ipynb` *(Contains saved outputs)*

## What Is Happening

Day 18 constructs RetailMind AI's unified **FAISS vector knowledge base**:

- **Document Ingestion:** Combines three sources into LangChain `Document` objects:
  1. **Store Policies (`product_catalog.json`):** 5 policy documents (`shipping`, `returns`, `exchanges`, `warranty`, `cancellation`) with `source="policy"`.
  2. **Core Products (`product_catalog.json`):** 5 appliance/electronics/lifestyle products (`RM-101` through `RM-105`) with `source="products"`.
  3. **Fashion Catalog (`fashion-product-images-small/styles.csv`):** Each row formatted with product name, gender, category, article type, color, season, and usage with `source="fashion_styles"`.
- **Embeddings & Persistence:** Initializes `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`, CPU, `normalize_embeddings=True`), builds `FAISS.from_documents(documents=docs, embedding=embeddings)`, saves the index to `data/faiss_retailmind_kb`, and reloads it for similarity search (`k=3`). *(Also imports and tests `RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)`.)*

## Observed Outputs

`reloaded_db.similarity_search_with_score(q, k=3)` (L2 distance on normalized embeddings — lower is closer):

| Query | Rank 1 | Rank 2 | Rank 3 |
|---|---|---|---|
| `"What is the return and refund policy?"` | `dist=0.8326` \| `policy` (30-day hassle-free returns) | `dist=1.4446` \| `policy` (1-year limited warranty) | `dist=1.5512` \| `fashion_styles` (Reebok Men Reeplay Perfume & Deodorant Set) |
| `"casual blue shirt for men"` | `dist=0.4370` \| `fashion_styles` (Status Quo Men Blue T-shirt) | `dist=0.4370` \| `fashion_styles` (Status Quo Men Blue T-shirt) | `dist=0.4372` \| `fashion_styles` (Basics Men Blue Printed T-shirt) |
| `"coffee maker with timer and dishwasher safe carafe"` | `dist=0.6902` \| `products` (AeroBrew Smart Coffee Maker, $89.99) | `dist=1.3828` \| `products` (HydroTrack Insulated Water Bottle, $34.50) | `dist=1.4098` \| `products` (CrispAir 5L Digital Air Fryer, $114.99) |

---

# Day 19 — Grounded RAG Pipeline with Citations

**Notebook:** `notebooks/day19.ipynb` *(Contains saved outputs)*

## What Is Happening

Day 19 turns the Day 18 FAISS index into a **grounded Retrieval-Augmented Generation (RAG)** pipeline using LangChain Expression Language (LCEL):

- Loads `data/faiss_retailmind_kb` with `all-MiniLM-L6-v2` (`k=4` retriever) and `ChatGoogleGenerativeAI` (`gemini-3.5-flash-lite`).
- Uses `RunnableParallel({"sources": retriever, "question": RunnablePassthrough()}).assign(answer=...)` to pass formatted `[Source i]` context passages into `ChatPromptTemplate`.
- System prompt enforces inline `[Source N]` citations, forbids inventing prices/policies/warranties, and requires an explicit fallback when context is insufficient.

## Observed Outputs & Comparison with Day 18

| Question | Answer Summary | Retrieval Behavior & Notes |
|---|---|---|
| `"What is the return policy and how long do refunds take?"` | 30-day hassle-free returns (unused, original packaging, receipt); refunds in 5 business days `[Source 1]`. | Top 3 sources are policies; `[Source 4]` pulls in an unrelated `fashion_styles` perfume set. |
| `"Tell me about the AeroBrew Smart Coffee Maker price and care instructions."` | **$89.99**; top-rack dishwasher-safe carafe/filter basket; descale monthly with 1:1 water & white vinegar `[Source 1]`. | All 4 sources are `products` documents, with AeroBrew ranked #1. |
| `"Do you have any casual blue shirts for men?"` | Lists `Status Quo Men Blue T-shirt` `[Source 1]` and `Status Quo Men Printed Blue T-shirt` `[Source 3]`. | Pure dense retrieval returns **T-shirts** (with duplicate entries in top-4) rather than button-down casual shirts. |
| `"Do you sell electric cars or offer a 10-year lifetime warranty?"` | *"I don't have enough information in the RetailMind knowledge base to answer that."* | **Hallucination check passed** — refuses cleanly despite 1-year warranty appearing in `[Source 1]`. |

---

# Day 20 — Hybrid Retrieval, Cross-Encoder Reranking & RAGAS Evaluation

**Notebook:** `notebooks/day20.ipynb` *(Contains saved outputs)*

## What Is Happening

Day 20 upgrades Day 19's dense-only RAG pipeline with **hybrid retrieval, cross-encoder reranking, and automated RAGAS evaluation**:

1. **Hybrid Retrieval (`EnsembleRetriever`):** Combines `BM25Retriever` (`k=10`, weight `0.4`) with the FAISS vector retriever (`k=10`, weight `0.6`) over all documents in `data/faiss_retailmind_kb`.
2. **Cross-Encoder Reranking:** Scores all `(question, doc.page_content)` pairs using `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")` and keeps the top `4` passages (`retrieve_and_rerank`).
3. **Generation & Evaluation:** Generates answers with `gemini-3.5-flash-lite` (`temperature=0`), evaluates `faithfulness` and `answer_relevancy` via `ragas.evaluate()`, saves results to `data/day20_ragas_evaluation.csv`, and lists available Gemini/Gemma models via `google-genai`.

## Observed Outputs & Comparison with Day 19

- **RAGAS Evaluation Scores (3 test questions):**
  - **`faithfulness`:** **0.8889**
  - **`answer_relevancy`:** **0.7989**
- **Retrieval Quality Comparison (Day 19 Dense-Only vs. Day 20 Hybrid + Cross-Encoder):**
  - **Return Policy Query:** Day 19's `[Source 4]` was an unrelated perfume set; Day 20 returned **4/4 relevant store policies** (returns, exchanges, cancellation, shipping).
  - **Casual Blue Shirts Query:** Day 19 returned only T-shirts (`Status Quo Men Blue T-shirt`); Day 20 surfaced actual casual shirts — **`Peter England Men Blue Casual Shirt`** `[Source 2]` and **`Peter England Men Navy Blue Casual Shirt`** `[Source 3]` — alongside T-shirts (`s.Oliver`, `Status Quo`).
  - **AeroBrew Query:** Correctly retrieved AeroBrew at `[Source 1]` (`$89.99`, dishwasher-safe carafe/filter basket, monthly 1:1 water/vinegar descaling).

---

# Day 21 — Single-Agent Tool Calling with LangChain

**Notebook:** `notebooks/day21.ipynb` *(Contains saved outputs)*

## What Is Happening

Day 21 moves from static RAG to an **autonomous tool-calling agent** (`langchain.agents.create_agent` with `gemini-3.5-flash-lite`):

- **Data Sources:** Loads all sheets from `data/online_retail_data/online_retail.xlsx` (**`1,067,371` rows × `8` columns**) and the FAISS knowledge base (`data/faiss_retailmind_kb`).
- **Tools Defined:**
  1. `check_order_status(invoice_number)`: Looks up an invoice, flags `C`-prefixed invoices as `CANCELLED` (otherwise `RECORDED - shipping status unavailable`), and computes total items and transaction value.
  2. `check_inventory(product)`: Searches `StockCode` or `Description`, groups up to 5 stock codes, and reports historical units sold (excluding cancelled invoices) and average price while explicitly noting live stock-on-hand is unavailable.
  3. `search_knowledge_base(question)`: Queries `faiss_retailmind_kb` (`k=4`) for policies and catalog info.

## Observed Outputs

1. **`"Check order status for invoice 536365"`** → Calls `check_order_status`. Reports invoice `536365` is recorded, **80 items**, transaction value **£278.24**, and notes shipping/delivery status is unavailable.
2. **`"Find information about WHITE HANGING HEART T-LIGHT HOLDER"`** → Calls `check_inventory`. Returns two stock-code variants:
   - `85123A`: **96,091** historical units sold, average price **3.07**
   - `85123a`: **597** historical units sold, average price **6.55**
   - Includes disclaimer that the dataset reflects historical sales, not real-time stock-on-hand.
3. **`"What is the return policy?"`** → Calls `search_knowledge_base`. Reports the 30-day hassle-free return policy and 5-business-day refund processing.
4. **`"Check order 536365 and also find information about the product WHITE HANGING HEART T-LIGHT HOLDER"`** → Successfully executes **multi-tool calling** (`check_order_status` + `check_inventory`) and combines both results into a structured response.

---

# Day 22 — Multi-Agent Orchestration with LangGraph

**Notebook:** `notebooks/day22_multi_agent_langgraph.ipynb` *(Contains saved outputs)*

## What Is Happening

Day 22 refactors Day 21's single tool-calling agent into a **supervisor-orchestrated multi-agent graph** using `langgraph.graph.StateGraph` and `gemini-3.5-flash-lite`:

- **Shared State (`RetailState`):** Tracks `user_request`, `required_agents`, `completed_agents` (accumulated via `operator.add`), `results` (merged via `operator.or_`), and `next_agent`.
- **Specialized Agent Nodes:**
  1. `support_agent`: Invokes `search_policy` (keyword lookup over 6 core policies: `returns`, `refunds`, `exchange`, `cancellation`, `shipping`, `damaged`) and produces a grounded policy answer.
  2. `order_agent`: Extracts a 6-digit invoice number via regex (`\b\d{6}\b`), invokes `check_order_status` (returns up to 10 line items + cancellation flag as JSON), and summarizes historical transaction records without claiming live tracking.
  3. `inventory_agent`: Tokenizes the query (removing stopwords), invokes `search_inventory` (exact `StockCode` or keyword match on `Description`, returning top 10 by `Quantity`), and reports historical quantities while explicitly forbidding live-stock claims.
- **Supervisor & Routing:**
  - `supervisor` computes `pending = [a for a in required if a not in completed]`. If empty, it routes to `"done"` (`END`); otherwise it prompts the LLM to choose one pending agent (with regex sanitization and fallback to `pending[0]`).
  - Conditional edges route `supervisor` → `support` | `order` | `inventory` | `END`, and every specialized agent returns control to `supervisor`.
- **End-to-End Test & Visualization:** Picks the first valid 6-digit invoice and product from the Online Retail II dataset (`sheet_name=0`), infers `required_agents` by keyword matching, runs `app.invoke(initial_state, config={"recursion_limit": 20})`, synthesizes all agent outputs into a final customer response, and prints/renders the LangGraph Mermaid diagram.
- **Comparison with Day 21:** Day 21 relies on a single `create_agent` loop with 3 tools and FAISS-backed policy search; Day 22 introduces explicit state management, deterministic supervisor routing, and isolated specialist agents (using an in-memory policy dictionary for `search_policy` instead of FAISS).

## Observed Outputs

- **Dataset Loaded:** Online Retail II (`sheet_name=0`), **`(525,461, 8)`** rows/columns.
- **Supervisor Routing Trace:** `SUPERVISOR -> SUPPORT -> SUPERVISOR -> ORDER -> SUPERVISOR -> INVENTORY -> SUPERVISOR (All tasks completed)`.
- **Test Query (`Invoice 489434`, Product `15CM CHRISTMAS GLASS BALL 20 LIGHTS`, + Return/Refund Policy):**
  - **Order Agent:** Retrieved historical invoice `489434` (8 distinct items, not cancelled, including `15CM CHRISTMAS GLASS BALL 20 LIGHTS` StockCode `85048`, qty `12`, price `$6.95`) while explicitly noting no live delivery tracking.
  - **Inventory Agent:** Confirmed StockCode `85048` in historical records without claiming live warehouse stock.
  - **Support Agent:** Provided grounded 30-day return & inspection-based refund policy.
  - **Workflow Graph:** Rendered both PNG (`display(Image(...))`) and Mermaid flowchart (`__start__ -> supervisor <-> {support, order, inventory} -> __end__`).
