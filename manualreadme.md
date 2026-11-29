# RetailMind AI

### An Incremental, End-to-End Machine Learning Platform for Customer Intelligence

**Project status:** In active development\
**Current increments documented:** Day 1 --- End-to-End ML Pipeline &
ML-as-a-Service foundation; Day 2 --- Model comparison (in progress)\
**Domain:** Customer analytics / churn prediction\
**Primary task:** Binary classification

------------------------------------------------------------------------

## 1. Executive Summary

RetailMind AI is an incrementally developed machine-learning platform
intended to turn customer data into actionable business intelligence.
Its first use case is customer churn prediction: estimating whether a
customer is likely to discontinue a service so that a retention team can
prioritise timely, evidence-based engagement.

The initial increment establishes the machine-learning foundation: data
ingestion, preprocessing, model training, evaluation, persistence and a
reusable prediction interface. The second increment investigates
alternative classifiers---Decision Tree, Random Forest and Support
Vector Machine (SVM)---and compares them with the Logistic Regression
baseline.

The project is being developed as a 35-day sequence of integrated
increments. Each increment adds a defined capability to one continuing
codebase. The roadmap is an intended development plan, not a claim that
all future capabilities already exist.

## 2. Business Problem

Customer churn can reduce recurring revenue and increase the cost of
acquiring replacement customers. A retention team needs a way to
identify customers who may be at risk before they leave.

RetailMind AI frames this as a supervised binary-classification problem:

-   **Class 0 --- No churn:** the customer did not churn in the
    dataset's observation period.
-   **Class 1 --- Churn:** the customer churned in the dataset's
    observation period.

The model produces a prediction from customer attributes. A business
workflow could use that prediction to prioritise review or retention
outreach. A prediction is a decision-support signal---not proof that a
customer will leave, nor an instruction to automatically contact or
treat a customer.

## 3. Current Scope

### Implemented or evidenced in the working increment

-   Telco Customer Churn CSV loaded with Pandas.
-   Initial dataset inspection using `head`, `info`, `describe`, `shape`
    and missing-value checks.
-   Target encoding: `Yes → 1`, `No → 0`.
-   `TotalCharges` converted to numeric, with unparseable values
    represented as missing.
-   Customer identifier excluded from the feature matrix by positional
    slicing (`df.iloc[:, 1:-1]`) in the supplied notebook.
-   Numerical preprocessing with median imputation and standardisation.
-   Categorical preprocessing with most-frequent imputation and one-hot
    encoding.
-   A scikit-learn preprocessing/model pipeline.
-   Logistic Regression trained and persisted with Joblib.
-   Day 2 exploration of Decision Tree, Random Forest and SVM.

### Not yet claimed as complete

-   A production REST API or web service.
-   Cloud deployment, authentication, monitoring or automated
    retraining.
-   A fully reproducible champion-model selection based on one fixed
    hold-out split.
-   A production-grade data validation or model monitoring system.

## 4. Technology Stack

  -----------------------------------------------------------------------
  Technology                          Role in the documented increments
  ----------------------------------- -----------------------------------
  Python                              Implementation language

  Pandas                              CSV ingestion and tabular data
                                      inspection

  scikit-learn                        Preprocessing, model pipelines,
                                      training and evaluation

  Joblib                              Persisting fitted model pipelines

  Jupyter Notebook                    Exploratory work and incremental
                                      experiments

  Git / GitHub                        Version control and project history
  -----------------------------------------------------------------------

Day 1 and Day 2 constraints specify the libraries to use for those
increments. Additional tools should be introduced only when a later
increment calls for them.

## 5. Repository Structure

``` text
RetailMindAI/
├── data/
│   └── Telco-Customer-Churn.csv
├── models/
│   ├── logistic_reg.joblib
│   └── ...                    # additional model artifacts as validated
├── notebooks/
│   ├── day01.ipynb
│   └── day02.ipynb
├── src/
│   ├── train.py
│   └── predict.py
├── docs/
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── methodology.md
│   ├── model_card.md
│   ├── roadmap.md
│   ├── sme_review_brief.md
│   └── experiments/
│       ├── day01_baseline.md
│       └── day02_comparison.md
├── README.md
└── requirements.txt
```

This is the recommended target structure. Keep only files that actually
exist in the repository; do not create empty artifacts merely to match
the diagram.

## 6. Machine-Learning Workflow

``` text
Telco CSV
   |
   v
Data inspection and validation
   |
   v
Feature / target separation
   |
   v
Train-test split
   |
   v
ColumnTransformer
   |-- Numerical: median imputation -> StandardScaler
   |-- Categorical: most-frequent imputation -> OneHotEncoder
   |
   v
Classifier
   |
   v
Evaluation
   |-- Accuracy
   |-- Precision
   |-- Recall (positive class = churn)
   |-- ROC-AUC (continuous score / churn probability)
   |
   v
Persist fitted pipeline with Joblib
   |
   v
Reusable prediction function (service foundation)
```

The preprocessing object must be fitted only on training data. Keeping
preprocessing and the classifier in one scikit-learn `Pipeline` helps
ensure that training-time transformations are also applied at prediction
time.

## 7. Evaluation Principles

The positive class is churn (`1`). Metrics must be interpreted in the
context of the retention use case.

-   **Accuracy:** overall fraction of correct predictions.
-   **Precision:** among customers predicted to churn, the fraction who
    actually churned.
-   **Recall:** among actual churners, the fraction identified by the
    model.
-   **ROC-AUC:** ranking/discrimination ability across thresholds,
    calculated from a continuous score such as `predict_proba(X)[:, 1]`
    for the churn class.

Recall is an important business metric because false negatives are
customers who churn but were not flagged. However, maximising recall
without considering precision can create too many false alarms and
overwhelm a retention team. Model selection should consider recall
alongside precision, ROC-AUC, operational capacity and the cost of
errors.

## 8. Experiment Status and Results

### Day 1 --- Logistic Regression baseline

A Logistic Regression pipeline was trained and saved. A ROC-AUC value of
**0.84 was reported during development**, but the exact notebook run,
split seed and full metric set must be captured before treating this as
a reproducible benchmark. See [Day 1 experiment
report](docs/experiments/day01_baseline.md).

### Day 2 --- Model comparison

Decision Tree, Random Forest and SVM are the planned candidates. A
confusion matrix was shared during development:

``` text
[[926, 109],
 [165, 209]]
```

If rows and columns follow scikit-learn's default order `[0, 1]`, this
corresponds to TN=926, FP=109, FN=165 and TP=209. The associated model
identity and exact split/run configuration have not yet been confirmed.
See [Day 2 experiment report](docs/experiments/day02_comparison.md).

Do not label a model as champion until all candidates have been
evaluated on the same fixed hold-out set and the selection rationale is
recorded.

## 9. Reproducibility and Model Governance

For comparable experiments:

1.  Use the same source dataset and documented data-cleaning steps.
2.  Use one fixed train-test split for all candidate models.
3.  Set and record `random_state` where supported.
4.  Fit imputers, encoders, scalers and resampling steps using training
    data only.
5.  Calculate ROC-AUC from continuous scores, not thresholded class
    labels.
6.  Record library versions, parameters, split configuration and
    metrics.
7.  Save each candidate separately; do not overwrite the Day 1 baseline.
8.  Record the selected model and the reason for selection.

If SMOTE is evaluated in a future experiment, apply it only to training
folds/data inside an imbalanced-learn pipeline. Never oversample the
full dataset before splitting. SMOTE is not part of the specified Day
1/Day 2 scikit-learn-only scope.

## 10. Setup

Create and activate a Python virtual environment, install the
dependencies used by the relevant increment, and launch Jupyter
Notebook.

Example commands (adjust for your operating system and environment):

``` bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install pandas scikit-learn joblib jupyter
jupyter notebook
```

Place the Kaggle Telco Customer Churn CSV at
`data/Telco-Customer-Churn.csv`. Notebook paths are relative to the
notebook's working directory; verify the working directory before
running cells.

## 11. Limitations

-   The dataset is a public telecom churn dataset and may not represent
    a particular retailer or organisation.
-   Predictions reflect patterns in historical labelled data and can be
    affected by sampling, label definitions and distribution shift.
-   Model scores do not establish causality or prove that an
    intervention will prevent churn.
-   The current project is a development increment, not a production
    deployment.
-   Business use requires validation, privacy review, monitoring, human
    oversight and an assessment of intervention costs and benefits.

## 12. Documentation Index

-   [Architecture](docs/architecture.md)
-   [Data dictionary](docs/data_dictionary.md)
-   [Methodology](docs/methodology.md)
-   [Model card](docs/model_card.md)
-   [Day 1 experiment report](docs/experiments/day01_baseline.md)
-   [Day 2 experiment report](docs/experiments/day02_comparison.md)
-   [SME review brief](docs/sme_review_brief.md)
-   [35-day roadmap](docs/roadmap.md)

------------------------------------------------------------------------

**Project positioning:** RetailMind AI is an evolving ML platform. This
repository documents what has been implemented, what has been measured
and what remains planned---so that each engineering decision can be
reviewed and reproduced.
# RetailMind AI — Day 14

### Review Summarization & Policy-Grounded Customer Support Assistant

**Project status:** In active development  
**Current increment documented:** Day 14 — Review Summarizer & Support Chatbot (Generation Track kickoff)  
**Domain:** Customer feedback intelligence & retail customer support  
**Primary tasks:** Abstractive text summarization and stateful, catalog-grounded conversational Q&A

------------------------------------------------------------------------

## 1. Executive Summary

Day 14 initiates the Generation Track of RetailMind AI by introducing two natural-language capabilities inside a unified `assistant/` module: an abstractive customer-review summarizer and a multi-turn customer support chatbot.

The review summarizer ingests Amazon review parquet shards, separates positive and negative feedback, and condenses key product themes using `facebook/bart-large-cnn`. The support chatbot wraps Google's `gemini-3.5-flash-lite` behind a thin `LLMClient` interface and injects store policies and SKU metadata from `data/product_catalog.json` into the system prompt so answers remain grounded in documented store data.

This increment establishes the conversational foundation that later increments extend with voice output (Day 17) and vector-database retrieval (Days 18–19).

## 2. Business Problem

Retail teams face two high-volume text bottlenecks:

1.  **Unstructured review volume:** Customer reviews contain recurring praise and defect signals, but manual triage across hundreds or thousands of reviews is slow and inconsistent.
2.  **Repetitive support queries:** Customers routinely ask about pricing, stock status, shipping thresholds, return windows, and warranties. Ungrounded chatbots risk fabricating policies or prices, creating operational and reputational risk.

Day 14 frames these problems as two scoped generation workflows:

-   **Review theme condensation:** Filter reviews by product keyword and sentiment (`Positive` / `Negative`), then generate concise theme summaries.
-   **Grounded support dialogue:** Maintain multi-turn context while restricting answers strictly to `data/product_catalog.json` and referring out-of-scope questions to human support.

## 3. Current Scope

### Implemented or evidenced in the working increment

-   Amazon polarity parquet loading from `data/amazon_reviews/*.parquet` with Pandas.
-   Null-safe string cleaning (`fillna("")`) and sentiment mapping (`0 → Negative`, `1 → Positive`).
-   Keyword-based review filtering and balanced per-review truncation (`300` characters per review, up to `max_reviews=10`) prior to summarization.
-   Direct `AutoTokenizer` + `AutoModelForSeq2SeqLM` inference with `facebook/bart-large-cnn` (bypassing `transformers` v5 pipeline compatibility errors).
-   Local store policy and 5-SKU product catalog persisted at `data/product_catalog.json`.
-   Thin `LLMClient` wrapper around `google-genai` targeting `gemini-3.5-flash-lite`, reading `GEMINI_API_KEY` from `.env`.
-   Stateful `RetailSupportBot` with sliding-window turn management (`max_turns=10`) and strict catalog-only system instructions.

### Not yet claimed as complete

-   Dynamic retrieval over large catalogs (entire `product_catalog.json` is currently injected directly into the system prompt; replaced by FAISS RAG on Days 18–19).
-   Automated ROUGE/BERTScore evaluation of BART summaries or quantitative faithfulness benchmarks for the chatbot.
-   Live inventory API sync, order-lookup tool calling, or PII redaction.
-   Production REST API, authentication, rate limiting, or cloud deployment.

## 4. Technology Stack

| Technology | Role in Day 14 |
| :--- | :--- |
| **Python** | Core implementation language |
| **Hugging Face `transformers`** | `AutoTokenizer` and `AutoModelForSeq2SeqLM` for `facebook/bart-large-cnn` |
| **Google GenAI SDK (`google-genai`)** | API client for `gemini-3.5-flash-lite` |
| **Pandas / PyArrow** | Loading and filtering Amazon review `.parquet` files |
| **python-dotenv** | Loading `GEMINI_API_KEY` and `GEMINI_MODEL` from `.env` |
| **Jupyter Notebook / Python modules** | Interactive prototyping and modular packaging under `assistant/` |

## 5. Repository Structure

```text
RetailMind/
├── assistant/
│   ├── __init__.py
│   ├── llm_client.py          # Gemini 3.5 Flash-Lite SDK wrapper
│   ├── prompts.py             # Catalog-grounded support prompt builder
│   ├── chatbot.py             # Stateful RetailSupportBot
│   └── summarizer.py          # BART review theme summarizer
├── data/
│   ├── amazon_reviews/
│   │   ├── train-00000-of-*.parquet
│   │   └── test-00000-of-*.parquet
│   └── product_catalog.json   # Store policies + 5 sample SKUs
├── src/
│   └── .env                   # Local API credentials (excluded from Git)
├── .env.example
└── run_day14.py
```

Keep only files that actually exist in the repository; never commit `.env` or raw `.parquet` shards.

## 6. Workflow

```text
Part 1: Review Summarizer
Amazon Reviews (.parquet)
   |
   v
Clean text + map sentiment (0=Negative, 1=Positive) + keyword filter
   |
   v
Truncate each review (300 chars) + join up to 10 reviews
   |
   v
facebook/bart-large-cnn (max_length=120, min_length=30, do_sample=False)
   |
   v
Positive & Negative Theme Summaries

Part 2: Support Chatbot
data/product_catalog.json ──► build_support_system_prompt()
                                      |
User Query ──► RetailSupportBot (sliding history window) ──► LLMClient (gemini-3.5-flash-lite)
                                                                      |
                                                                      v
                                                            Grounded Support Reply
```

## 7. Evaluation Principles

Outputs are verified qualitatively across four operational criteria:

-   **Review coverage:** Per-review truncation prevents one verbose review from consuming BART's 1024-token input window.
-   **Catalog grounding:** Pricing, stock status (`in_stock: true/false`), restock dates, and shipping/return rules must match `data/product_catalog.json` verbatim.
-   **Abstention on missing facts:** Queries outside the catalog (e.g., requesting a 5-year warranty when only a 1-year warranty is documented) must be declined without fabrication.
-   **Multi-turn coherence:** Follow-up questions (e.g., *"Does it qualify for free shipping?"*) must resolve pronouns against prior turns.

## 8. Experiment Status and Results

-   **BART Summarizer:** Executed locally on filtered Amazon review parquet shards (e.g., `keyword="coffee"`), producing separate deterministic (`do_sample=False`) positive and negative summaries after resolving `NaN` concatenation and `transformers` v5 pipeline issues.
-   **Gemini Support Bot:** Verified single-turn and multi-turn execution through `LLMClient.chat()` and `RetailSupportBot.ask()` against `data/product_catalog.json` (in-stock item pricing, free-shipping eligibility, and unsupported warranty rejection).
-   **Pending verification:** Formal automated evaluation metrics (ROUGE, hallucination rate across an adversarial prompt suite) have not yet been recorded.

## 9. Reproducibility and Model Governance

1.  Pin model identifiers: `facebook/bart-large-cnn` and `gemini-3.5-flash-lite`.
2.  Use deterministic decoding (`do_sample=False`) for BART summaries so identical review slices yield identical output.
3.  Store API credentials strictly in `.env` (gitignored) and commit only `.env.example`.
4.  Version-control `data/product_catalog.json` so prompt-grounding changes are auditable.
5.  Maintain clean separation between transport (`llm_client.py`), prompt logic (`prompts.py`), and state management (`chatbot.py`).

## 10. Setup

```bash
.venv\Scripts\Activate.ps1
pip install google-genai python-dotenv transformers torch pandas pyarrow
```

Configure `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Place `amazon_polarity` parquet files in `data/amazon_reviews/` and save the catalog JSON to `data/product_catalog.json`, then run:

```bash
python run_day14.py
```

## 11. Limitations

-   **Prompt-size ceiling:** Injecting the entire JSON catalog into the system prompt does not scale to thousands of SKUs; this is addressed by vector retrieval on Days 18–19.
-   **Sampled review window:** BART summarizes up to 10 truncated reviews per call due to its 1024-token context limit and does not perform corpus-wide statistical aggregation.
-   **Public review mismatch:** `amazon_polarity` contains general Amazon reviews rather than reviews tied to the 5 synthetic SKUs in `product_catalog.json`.
-   **No live order integration:** The assistant cannot inspect real customer orders, process refunds, or check real-time warehouse stock.

## 12. Documentation Index

-   [Architecture](docs/architecture.md)
-   [Methodology](docs/methodology.md)
-   [Day 14 Assistant Module](assistant/)
-   [35-day roadmap](docs/roadmap.md)

------------------------------------------------------------------------

**Project positioning:** Day 14 establishes RetailMind AI's text-generation and conversational support foundation. What is documented reflects verified local execution; scalable retrieval and quantitative evaluation are deferred to Phase 4.
# RetailMind AI — Day 15

### Diffusion-Based On-Brand Marketing Imagery

**Project status:** In active development  
**Current increment documented:** Day 15 — Marketing Imagery (Text-to-Image Diffusion)  
**Domain:** Retail creative production & e-commerce merchandising  
**Primary task:** Reproducible text-to-image generation from structured product metadata

------------------------------------------------------------------------

## 1. Executive Summary

Day 15 introduces the `creative/` module to RetailMind AI, enabling on-demand generation of on-brand marketing imagery directly from existing catalog metadata (`data/product_catalog.json`).

Rather than relying on ad-hoc manual prompts, the module combines reusable brand styles (`editorial`, `lifestyle`, `minimal_studio`), category-specific scene settings, and a standardized negative prompt with `stable-diffusion-v1-5/stable-diffusion-v1-5` via Hugging Face `diffusers`. Every approved image is logged alongside its exact prompt, negative prompt, `guidance_scale`, step count, and random seed in `outputs/day15_marketing/prompt_library.json` so marketing assets can be reproduced deterministically.

## 2. Business Problem

Producing studio-grade hero photography across seasonal campaigns and large product catalogs is expensive and slow. Unstructured generative prompting creates a second problem: inconsistent lighting, off-brand aesthetics, text/watermark artifacts, and irreproducible assets that cannot be regenerated or audited later.

Day 15 frames this as a controlled text-to-image workflow:

-   **Metadata-driven templating:** Translate SKU attributes (`name`, `category`, `specs`) into consistent visual prompts within CLIP's 77-token prompt window.
-   **Quality & style control:** Apply standardized negative prompts and sweep `guidance_scale` (`5.0`, `7.5`, `10.0`) with fixed seeds to balance realism against prompt adherence.
-   **Asset reproducibility:** Persist all generation parameters in a machine-readable prompt library.

## 3. Current Scope

### Implemented or evidenced in the working increment

-   Reuse of Day 14's `data/product_catalog.json` (with built-in fallback catalog for standalone Colab execution).
-   Prompt templating system (`creative/prompts.py`) defining `BRAND_STYLES`, `CATEGORY_SETTINGS`, and `DEFAULT_NEGATIVE_PROMPT`.
-   Stable Diffusion pipeline (`creative/generator.py`) using `AutoPipelineForText2Image` with the active Hugging Face mirror `stable-diffusion-v1-5/stable-diffusion-v1-5` (replacing the removed `runwayml/stable-diffusion-v1-5` repo).
-   `DPMSolverMultistepScheduler` configured for crisp 25-step inference, with `enable_model_cpu_offload()` and `enable_attention_slicing()` enabled on CUDA GPUs.
-   Deterministic seed control via `torch.Generator.manual_seed(seed)`.
-   Side-by-side `guidance_scale` comparison grid (`5.0`, `7.5`, `10.0` at fixed `seed=101`) using `make_image_grid`.
-   Persistent asset log at `outputs/day15_marketing/prompt_library.json` and asset reproduction verification step.
-   Documented CPU fast-iteration workaround using `stabilityai/sd-turbo` (`4` steps, `guidance_scale=0.0`) or Colab T4 GPU execution.

### Not yet claimed as complete

-   Exact visual fidelity to real physical SKU photos (text-to-image invents product geometry; catalog-anchored `img2img` is introduced on Day 16).
-   Automated aesthetic scoring (e.g., CLIPScore, FID, or brand-color compliance checks).
-   Custom LoRA / DreamBooth fine-tuning on proprietary brand photography.
-   Automated safety/brand-approval workflow or CDN publishing.

## 4. Technology Stack

| Technology | Role in Day 15 |
| :--- | :--- |
| **Python** | Core implementation language |
| **Hugging Face `diffusers`** | `AutoPipelineForText2Image`, `DPMSolverMultistepScheduler`, `make_image_grid` |
| **Hugging Face `transformers` & `accelerate`** | CLIP text encoder and memory-efficient CPU offloading |
| **PyTorch (`torch`)** | Tensor execution and deterministic `torch.Generator` seeding |
| **Safetensors / Pillow** | Safe weight loading and PNG image export |
| **Jupyter / Google Colab** | Interactive notebook execution (T4 GPU recommended; CPU supported) |

## 5. Repository Structure

```text
RetailMind/
├── creative/
│   ├── __init__.py
│   ├── prompts.py              # Brand styles, category settings & negative prompts
│   └── generator.py            # MarketingImageGenerator + prompt library writer
├── data/
│   └── product_catalog.json    # Reused from Day 14
├── outputs/
│   └── day15_marketing/
│       ├── RM-101_editorial_seed101.png
│       ├── RM-101_cfg_comparison.png
│       └── prompt_library.json
└── run_day15.py
```

## 6. Workflow

```text
data/product_catalog.json (name, category, specs)
   |
   v
build_product_prompt(product, style, setting)
   |
   v
Prompt + DEFAULT_NEGATIVE_PROMPT + Fixed Seed (torch.Generator)
   |
   v
AutoPipelineForText2Image (stable-diffusion-v1-5 + DPMSolverMultistepScheduler)
   |
   v
512x512 Hero Visual (.png) + CFG Comparison Grid
   |
   v
Log metadata + seed + params ──► outputs/day15_marketing/prompt_library.json
```

## 7. Evaluation Principles

Visual outputs are inspected against four practical criteria:

-   **Brand consistency:** Lighting, background, and composition should match the requested preset (`editorial`, `lifestyle`, or `minimal_studio`).
-   **Artifact suppression:** Negative prompts should suppress watermarks, garbled text, harsh flash, and warped geometry.
-   **CFG balance (`guidance_scale`):** Lower values (`5.0`) yield softer, more natural lighting with looser prompt adherence; higher values (`10.0`) enforce prompt details tightly but can introduce oversaturation or brittle edges; `7.5` serves as the baseline balance.
-   **Exact reproducibility:** Reloading a record from `prompt_library.json` on the same hardware/device must regenerate the approved visual.

## 8. Experiment Status and Results

-   **Model resolution:** Replaced deprecated `runwayml/stable-diffusion-v1-5` references with the maintained `stable-diffusion-v1-5/stable-diffusion-v1-5` checkpoint.
-   **Runtime observation:** Local environment reported `Running on: cpu`, where 25-step SD v1.5 generation takes several minutes per image. Notebook workflow was validated for both local CPU (with `sd-turbo` option) and Colab T4 GPU execution.
-   **Artifacts defined:** Campaign plan generates seeded hero shots for `RM-101`, `RM-102`, and `RM-103`, a 3-column `guidance_scale` comparison grid (`5.0 | 7.5 | 10.0`), and `prompt_library.json`.

## 9. Reproducibility and Model Governance

1.  Always pass an explicit `torch.Generator(device=...).manual_seed(seed)` per image.
2.  Record `model_id`, `prompt`, `negative_prompt`, `guidance_scale`, `num_inference_steps`, and `seed` in `prompt_library.json` for every approved asset.
3.  Note hardware provenance: seeds are deterministic within the same device (`cuda` vs. `cpu`) and library versions, but floating-point differences across CPU and GPU can alter pixel output.
4.  Use `use_safetensors=True` when loading pretrained weights.
5.  Do not publish synthetic product visuals as exact representations of physical SKUs without human merchandising review.

## 10. Setup

```bash
.venv\Scripts\Activate.ps1
pip install diffusers transformers accelerate safetensors torch pillow
```

Ensure `data/product_catalog.json` exists from Day 14 (first run automatically downloads and caches ~4.3 GB of Stable Diffusion weights from Hugging Face Hub), then run:

```bash
python run_day15.py
```

For fast GPU execution, run the step-by-step notebook on Google Colab with **Runtime → Change runtime type → T4 GPU**.

## 11. Limitations

-   **No ground-truth SKU geometry:** Pure text-to-image creates plausible product concepts rather than exact photographs of existing inventory.
-   **77-token CLIP truncation:** Long product specification lists are truncated by SD v1.5's text encoder, requiring `build_product_prompt()` to retain only concise leading specs.
-   **CPU latency:** Full 25-step SD v1.5 inference is impractical for batch production on CPU-only hardware.
-   **Model bias & licensing:** Outputs inherit biases of Stable Diffusion v1.5's training corpus and require human review prior to commercial use.

## 12. Documentation Index

-   [Architecture](docs/architecture.md)
-   [Day 14 Documentation](docs/day14_readme.md)
-   [Creative Module](creative/)
-   [35-day roadmap](docs/roadmap.md)

------------------------------------------------------------------------

**Project positioning:** Day 15 establishes reproducible, metadata-driven creative generation in RetailMind AI. Grounding generation in real catalog photography and motion clips follows in Day 16.
# RetailMind AI — Day 16

### Catalog-Anchored Image Variations (`img2img`) & Promo Video Generation

**Project status:** In active development  
**Current increment documented:** Day 16 — Product Image Variations & Short Promo Video  
**Domain:** Retail visual merchandising & campaign asset automation  
**Primary tasks:** Image-to-image (`img2img`) product restyling, hyperparameter sweeping, asset curation, and short promo clip assembly

------------------------------------------------------------------------

## 1. Executive Summary

Day 16 extends the `creative/` module from pure text-to-image concepting (Day 15) to **catalog-anchored visual production**. Using real product photographs from Kaggle's `fashion-product-images-small` dataset (`data/fashion-product*/images/`) as initialization images, the pipeline generates on-brand variations via `AutoPipelineForImage2Image`.

A structured `strength` × `guidance_scale` sweep lets reviewers visually inspect the trade-off between product fidelity and creative restyling. Balanced variations are curated and assembled into a looping promotional clip (`promo_clip.mp4` or `.gif` fallback) along with a `campaign_manifest.json` inventory linking every output back to its source catalog image.

## 2. Business Problem

Text-to-image alone cannot photograph an exact SKU already sitting in a warehouse. E-commerce teams instead start with plain white-background catalog shots and need multiple editorial backdrops, lighting treatments, and short social-media promo clips without booking repeated studio shoots.

Day 16 frames this as a controlled image-to-image and video assembly pipeline:

-   **Fidelity control (`strength`):** Preserve garment shape, color, and identity while updating lighting and backdrop.
-   **Prompt adherence (`guidance_scale`):** Steer styling toward the RetailMind editorial aesthetic without over-cooking textures.
-   **Campaign packaging:** Curate safe variations and export a ready-to-preview promo clip with full asset traceability.

## 3. Current Scope

### Implemented or evidenced in the working increment

-   Auto-discovery of catalog `.jpg` photos under `data/fashion-product*/images/` (compatible with running from repo root, `notebooks/`, or `src/`).
-   Square RGB catalog preprocessing (`512x512` Lanczos resize) saved as `00_original_catalog.png`.
-   `ProductVariationGenerator` (`creative/variations.py`) using `AutoPipelineForImage2Image` (`stable-diffusion-v1-5/stable-diffusion-v1-5` + `DPMSolverMultistepScheduler`), adapting step counts for local CPU (`8`–`10` steps) vs. CUDA GPU (`20` steps).
-   Grid sweep across `strength` (`[0.35, 0.55, 0.75]`) × `guidance_scale` (`[6.0, 8.5]`), exporting individual PNGs and a labeled layout via `make_image_grid` (`sweep_grid.png`).
-   Rule-based curation selecting balanced variations (`0.35 <= strength <= 0.60`) into `outputs/day16_campaign/curated/`.
-   `PromoVideoGenerator` (`creative/video.py`) assembling hold frames (`8` frames) and alpha-blended transitions (`12` steps) into `promo_clip.mp4` via `diffusers.utils.export_to_video` (automatic fallback to `export_to_gif` if `ffmpeg` is unavailable).
-   Optional `generate_svd_promo()` method supporting `stabilityai/stable-video-diffusion-img2vid-xt` on CUDA GPUs (≥12 GB VRAM).
-   Campaign lineage manifest saved to `outputs/day16_campaign/campaign_manifest.json`.

### Not yet claimed as complete

-   Execution of `StableVideoDiffusionPipeline` locally (requires a high-VRAM CUDA GPU; CPU runs use keyframe interpolation).
-   Background segmentation / mask-protected inpainting (ControlNet or SAM masking to lock exact logos and garment edges).
-   Batch campaign generation across all ~44,000 Kaggle catalog SKUs.
-   Audio soundtrack mixing, brand typography overlays, or social-platform aspect-ratio cropping (`9:16` reels).

## 4. Technology Stack

| Technology | Role in Day 16 |
| :--- | :--- |
| **Python** | Core implementation language |
| **Hugging Face `diffusers`** | `AutoPipelineForImage2Image`, `StableVideoDiffusionPipeline`, `make_image_grid`, `export_to_video`, `export_to_gif` |
| **PyTorch (`torch`)** | Diffusion inference and deterministic `torch.Generator` seeding |
| **Pillow (`PIL`)** | Image resizing, RGB conversion, and `Image.blend` frame interpolation |
| **ImageIO + FFmpeg (`imageio[ffmpeg]`)** | Encoding frame sequences to `.mp4` video |
| **Kaggle `fashion-product-images-small`** | Real e-commerce product catalog images (`data/fashion-product*/images/`) |

## 5. Repository Structure

```text
RetailMind/
├── creative/
│   ├── __init__.py
│   ├── prompts.py                 # Day 15
│   ├── generator.py               # Day 15
│   ├── variations.py              # Day 16: img2img + strength x CFG sweep
│   └── video.py                   # Day 16: interpolated promo clip + optional SVD
├── data/
│   └── fashion-product*/
│       ├── images/                # Kaggle catalog .jpg images
│       └── styles.csv
├── outputs/
│   └── day16_campaign/
│       ├── 00_original_catalog.png
│       ├── sweep/
│       │   ├── var_s0.35_g6.0.png ...
│       │   └── sweep_grid.png
│       ├── curated/
│       ├── promo_clip.mp4         # or promo_clip.gif fallback
│       └── campaign_manifest.json
└── run_day16.py
```

## 6. Workflow

```text
Kaggle Catalog Photo (data/fashion-product*/images/*.jpg)
   |
   v
Resize to 512x512 RGB (00_original_catalog.png)
   |
   v
AutoPipelineForImage2Image (strength in [0.35, 0.55, 0.75] x CFG in [6.0, 8.5])
   |
   v
Export individual PNGs + sweep_grid.png
   |
   v
Curate balanced fidelity subset (0.35 <= strength <= 0.60)
   |
   v
Hold frames + Image.blend() transitions ──► export_to_video() (promo_clip.mp4)
   |
   v
Write asset inventory ──► campaign_manifest.json
```

## 7. Evaluation Principles

Visual inspection of `sweep_grid.png` governs curation:

-   **Low strength (`0.35`):** Retains original garment silhouette, pattern, and color closely while shifting ambient lighting and backdrop tone.
-   **Medium strength (`0.55`):** Typical e-commerce campaign sweet spot—strong editorial restyling while preserving recognizable product identity.
-   **High strength (`0.75`):** Reinterprets texture or silhouette significantly; suitable for mood boards, risky for exact SKU listings.
-   **Clip smoothness:** Holding hero frames (`8` frames at `12` fps) before `12`-frame cross-fades ensures viewers register each variation before transitioning.

## 8. Experiment Status and Results

-   **Single-cell & modular implementation:** Validated path resolution against the local `data/fashion-product*/images/` directory layout and implemented automatic CPU step scaling (`steps=8` on CPU vs. `20` on CUDA) and `.gif` fallback when `ffmpeg` is absent.
-   **Outputs produced per run:** `6` sweep variations (`3` strengths × `2` guidance scales), `1` comparison grid, `4` curated variations (`strength` `0.35` and `0.55`), `1` looping promo clip, and `1` JSON manifest.
-   **Pending verification:** Quantitative image similarity metrics (e.g., LPIPS or CLIP image-to-image cosine similarity between original SKU and variation) have not yet been automated.

## 9. Reproducibility and Model Governance

1.  Fix `seed=42` across all cells of the `strength` × `guidance_scale` grid so visual differences isolate hyperparameter effects rather than random noise.
2.  Persist `00_original_catalog.png` alongside curated variations so reviewers can audit product fidelity side-by-side.
3.  Record source file path, prompt, curated file paths, and clip path in `campaign_manifest.json`.
4.  Exclude `data/fashion-product*/` from Git via `.gitignore` so raw Kaggle datasets are not committed.

## 10. Setup

```bash
.venv\Scripts\Activate.ps1
pip install diffusers transformers accelerate torch pillow "imageio[ffmpeg]"
```

Place unzipped Kaggle `fashion-product-images-small` files under `data/fashion-product*/` (containing `images/` and `styles.csv`), then run:

```bash
python run_day16.py
```

## 11. Limitations

-   **Unmasked restyling:** Standard `img2img` modifies the entire frame, meaning fine brand logos, prints, or garment fasteners can drift even at moderate strength.
-   **Cross-fade motion vs. neural video:** On CPU-only machines, the promo clip uses alpha-blended transitions between keyframes rather than camera-motion neural video (`StableVideoDiffusionPipeline`).
-   **Reduced CPU steps:** Running `8`–`10` denoising steps on CPU trades visual sharpness for manageable local runtime compared to `20`–`25` steps on GPU.
-   **Single-SKU runner:** Current script processes one catalog image per run rather than batching a full campaign catalog.

## 12. Documentation Index

-   [Architecture](docs/architecture.md)
-   [Day 15 Documentation](docs/day15_readme.md)
-   [Creative Module](creative/)
-   [35-day roadmap](docs/roadmap.md)

------------------------------------------------------------------------

**Project positioning:** Day 16 extends RetailMind AI's creative pipeline to real catalog photography and short-form video. Day 17 completes the Generation Track with voice synthesis and multimodal search.
# RetailMind AI — Day 17

### TTS Voice Replies & CLIP-Based Multimodal Product Search (Generation Track Milestone)

**Project status:** In active development  
**Current increment documented:** Day 17 — TTS Voice Support & CLIP Multimodal Catalog Search  
**Domain:** Accessible conversational support & visual/semantic product discovery  
**Primary tasks:** Text-to-speech (TTS) synthesis and cross-modal (text-to-image / image-to-image) retrieval

------------------------------------------------------------------------

## 1. Executive Summary

Day 17 completes the **Generation Track (Days 14–17)** of RetailMind AI by adding spoken voice output to `assistant/` and cross-modal product search to a new `catalog/` module.

Using Meta's lightweight `facebook/mms-tts-eng` model (`VitsModel`), the assistant synthesizes text recommendations into `.wav` audio playable inline or saved to disk. Simultaneously, `openai/clip-vit-base-patch32` embeds both product photographs and `styles.csv` metadata from Kaggle's `fashion-product-images-small` dataset into a shared L2-normalized embedding space, enabling cosine-similarity search by natural-language description or reference photo. Both models run cleanly on local CPU hardware.

## 2. Business Problem

Traditional retail UX creates two discovery and accessibility gaps:

1.  **Keyword search brittleness:** Shoppers often describe items visually (*"blue casual men shirt"*) or upload an inspiration photo; exact keyword matching over SKU titles fails when terminology diverges.
2.  **Text-only support barriers:** Visually impaired shoppers, hands-free mobile users, and voice-assistant channels require spoken replies rather than text walls.

Day 17 addresses both gaps by unifying multimodal CLIP search with spoken TTS responses in one workflow.

## 3. Current Scope

### Implemented or evidenced in the working increment

-   `VoiceResponder` (`assistant/voice.py`) using `facebook/mms-tts-eng` via direct `AutoTokenizer` + `VitsModel` loading (`transformers` v4/v5 safe).
-   Deterministic audio generation (`set_seed(42)`) exporting `.wav` files via `scipy.io.wavfile` to `outputs/day17_voice/recommendation.wav` with inline Jupyter `IPython.display.Audio` playback.
-   `MultimodalProductSearch` (`catalog/multimodal_search.py`) using `openai/clip-vit-base-patch32` (`CLIPModel` + `CLIPProcessor`).
-   Joint multimodal indexing over `data/fashion-product*/images/` and `styles.csv` (capped at `max_items=80` for ~15–20s local CPU indexing).
-   Blended, L2-normalized item vectors (`0.7 * image_embedding + 0.3 * text_embedding`, re-normalized) enabling fast matrix-vector cosine similarity ranking (`embeddings @ query_vec`).
-   Both `search_by_text(query, top_k)` and `search_by_image(image_path, top_k)` methods returning ranked product metadata and similarity scores.
-   End-to-end integration wiring top search results directly into a spoken TTS recommendation (`run_day17.py` and single-cell notebook).

### Not yet claimed as complete

-   Persistent on-disk storage of CLIP embeddings (embeddings are currently computed in memory per session; vector DB persistence begins on Day 18).
-   Full-catalog indexing across all ~44,000 fashion items.
-   Speech-to-text (ASR / Whisper) for spoken customer input or multi-speaker / expressive neural voice cloning.
-   Real-time streaming audio delivery over WebSockets or REST.

## 4. Technology Stack

| Technology | Role in Day 17 |
| :--- | :--- |
| **Python** | Core implementation language |
| **Hugging Face `transformers`** | `CLIPModel`, `CLIPProcessor`, `VitsModel`, `AutoTokenizer`, `set_seed` |
| **PyTorch (`torch`)** | Feature extraction, L2 normalization, and TTS inference |
| **NumPy / Pandas** | Cosine similarity ranking (`@`) and `styles.csv` metadata ingestion |
| **Pillow (`PIL`)** | Loading and converting catalog RGB images |
| **SciPy (`scipy.io.wavfile`)** | Writing synthesized waveforms to `.wav` files |
| **IPython.display (`Audio`)** | Inline audio verification in Jupyter notebooks |

## 5. Repository Structure

```text
RetailMind/
├── assistant/
│   ├── __init__.py
│   ├── chatbot.py                 # Day 14
│   └── voice.py                   # Day 17: MMS-TTS VoiceResponder
├── catalog/
│   ├── __init__.py
│   └── multimodal_search.py       # Day 17: CLIP text + image search
├── data/
│   └── fashion-product*/
│       ├── images/                # Product photographs
│       └── styles.csv             # Product display names, color, category
├── outputs/
│   └── day17_voice/
│       └── recommendation.wav     # Synthesized TTS support reply
└── run_day17.py
```

## 6. Workflow

```text
Indexing (Offline / Startup)
styles.csv + images/*.jpg (80 items)
   |
   ├──► CLIP Image Encoder ──► L2 Norm (weight 0.7) ──┐
   |                                                  ├──► Blended Vector ──► L2 Norm ──► Embedding Matrix
   └──► CLIP Text Encoder  ──► L2 Norm (weight 0.3) ──┘

Querying & Voice Response
Text Query ("blue casual men shirt") ──► CLIP Text Encoder  ──┐
                                                              ├──► Cosine Similarity (embeddings @ q) ──► Top-k Products
Query Photo (catalog .jpg)           ──► CLIP Image Encoder ──┘                                                 |
                                                                                                                v
                                                                                     Recommendation Text ──► MMS-TTS (.wav)
```

## 7. Evaluation Principles

Verification covers both retrieval alignment and audio intelligibility:

-   **Text-to-product relevance:** Top-k hits for descriptive queries (e.g., `"blue casual men shirt"`) are checked against `productDisplayName`, `baseColour`, and `subCategory`.
-   **Image-to-product self-retrieval & visual similarity:** Querying with an indexed product photo should retrieve itself as rank 1 (high cosine score near `0.7`–`1.0` depending on text blend) followed by visually similar garments.
-   **Audio clarity & pacing:** Synthesized `.wav` output is verified at the model's native `sampling_rate` for clear pronunciation of brand and product names without clipping.

## 8. Experiment Status and Results

-   **Local CPU feasibility:** Both `openai/clip-vit-base-patch32` and `facebook/mms-tts-eng` (~145 MB) execute directly on local CPU without requiring a CUDA GPU.
-   **Multimodal index:** Indexed 80 paired image+text items from `data/fashion-product*/` into a normalized NumPy matrix and verified top-3 retrieval for both text queries and image queries.
-   **TTS pipeline:** Verified `.wav` export to `outputs/day17_voice/recommendation.wav` and inline notebook audio playback.
-   **Generation Track milestone:** Text summarization, grounded chat, text-to-image, `img2img`, promo video, TTS voice, and multimodal search are all operational in the shared codebase.

## 9. Reproducibility and Model Governance

1.  Pin model IDs: `openai/clip-vit-base-patch32` and `facebook/mms-tts-eng`.
2.  Fix `set_seed(42)` before `VitsModel` synthesis (VITS uses stochastic duration prediction) so voice output is reproducible.
3.  Document the image/text blend ratio (`0.7` / `0.3`) and item cap (`max_items=80`) explicitly; changing either alters ranking scores.
4.  Read `styles.csv` with `on_bad_lines="skip"` to handle known malformed rows in Kaggle's `fashion-product-images-small` CSV cleanly without silent row corruption.

## 10. Setup

```bash
.venv\Scripts\Activate.ps1
pip install transformers torch pillow pandas scipy numpy
```

Ensure `data/fashion-product*/` contains both `styles.csv` and `images/`, then run:

```bash
python run_day17.py
```

## 11. Limitations

-   **In-memory index only:** Embeddings are rebuilt each run; scaling to thousands of SKUs requires persisting vectors to disk (FAISS / ChromaDB).
-   **80-item CPU cap:** Retrieval can only surface matches within the indexed 80-item subset until full-catalog batch indexing is run.
-   **English-only voice:** `facebook/mms-tts-eng` supports English only and can mispronounce unusual SKU codes or brand acronyms unless normalized into plain words.
-   **No ASR input:** Voice interaction is currently one-way (text-to-speech output only).

## 12. Documentation Index

-   [Architecture](docs/architecture.md)
-   [Day 14 Documentation](docs/day14_readme.md)
-   [Day 16 Documentation](docs/day16_readme.md)
-   [Catalog Module](catalog/)
-   [35-day roadmap](docs/roadmap.md)

------------------------------------------------------------------------

**Project positioning:** Day 17 closes the Generation Track of RetailMind AI. Phase 4 begins on Day 18 by moving from in-memory context and embeddings to a persisted vector database for grounded retrieval.
# RetailMind AI — Day 18

### RAG Foundations — Persisted Vector Database Knowledge Base

**Project status:** In active development  
**Current increment documented:** Day 18 — Vector DB Knowledge Base (Phase 4: RAG Foundations)  
**Domain:** Semantic knowledge management for retail products & store policies  
**Primary tasks:** Document ingestion, chunking, dense embedding, FAISS indexing, and semantic search verification

------------------------------------------------------------------------

## 1. Executive Summary

Day 18 launches **Phase 4 (Retrieval-Augmented Generation)** of RetailMind AI by building and persisting a searchable semantic knowledge base.

Instead of stuffing static JSON into an LLM prompt (Day 14), this increment unifies store policies, SKU descriptions from `data/product_catalog.json`, and 300 fashion product records from `data/fashion-product*/styles.csv` into LangChain `Document` objects. Documents are split with overlap, embedded using `sentence-transformers/all-MiniLM-L6-v2`, and saved to disk as a FAISS index (`models/faiss_retailmind_kb/`). The persisted index is then reloaded and verified against policy and product semantic queries, forming the retrieval backbone for Day 19 and all subsequent RAG increments.

## 2. Business Problem

As a retail catalog and policy handbook grow, pasting all reference text into an LLM prompt becomes slow, expensive, and prone to context-window limits or "lost-in-the-middle" retrieval degradation. Keyword search also fails when customers phrase policy questions differently from internal documentation (e.g., *"how do I get my money back"* vs. *"returns and refunds"*).

Day 18 frames this as a dense vector retrieval foundation:

-   **Unified corpus:** Co-locate store policies, core SKU specs, and fashion catalog entries with structured source metadata (`policy`, `product_catalog`, `fashion_styles`).
-   **Coherent chunking:** Split documents with overlap so semantic meaning is preserved across chunk boundaries.
-   **Durable persistence:** Save the vector store locally so downstream RAG pipelines load the index in milliseconds without re-embedding.

## 3. Current Scope

### Implemented or evidenced in the working increment

-   Ingestion of store policies and 5 core SKUs from `data/product_catalog.json` (with fallback policy document if absent).
-   Ingestion of fashion catalog metadata (`productDisplayName`, `gender`, `masterCategory`, `subCategory`, `articleType`, `baseColour`, `season`, `usage`) from `data/fashion-product*/styles.csv` (capped at `300` rows for rapid local CPU embedding).
-   Metadata tagging per document (`source`, `topic`, `sku`, `product_id`, `category`, `color`).
-   Text chunking via LangChain `RecursiveCharacterTextSplitter` (`chunk_size=300`, `chunk_overlap=50`).
-   Dense L2-normalized embedding generation via `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2` on CPU).
-   FAISS index construction (`FAISS.from_documents`) and local persistence to `models/faiss_retailmind_kb/` (`index.faiss` + `index.pkl`).
-   Reload verification (`FAISS.load_local`) and top-3 semantic search testing (`similarity_search_with_score`) across policy, fashion, and appliance queries.

### Not yet claimed as complete

-   LLM answer generation over retrieved passages (implemented on Day 19).
-   Hybrid lexical + dense search (BM25 + FAISS) or cross-encoder re-ranking (planned for Day 20).
-   Quantitative retrieval benchmarks (Recall@k, MRR, NDCG) over a labeled query set.
-   Incremental document upsert/delete sync or full-catalog (~44,000-row) indexing.

## 4. Technology Stack

| Technology | Role in Day 18 |
| :--- | :--- |
| **Python** | Core implementation language |
| **Sentence-Transformers** | `sentence-transformers/all-MiniLM-L6-v2` dense embeddings (384-dim) |
| **FAISS (`faiss-cpu`)** | Local vector similarity search and disk persistence |
| **LangChain (`langchain-core`, `community`, `text-splitters`, `huggingface`)** | `Document` schema, `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, and `FAISS` wrapper |
| **Pandas** | Loading `styles.csv` product metadata |

## 5. Repository Structure

```text
RetailMind/
├── data/
│   ├── product_catalog.json       # Policies + 5 core SKUs
│   └── fashion-product*/
│       └── styles.csv             # Fashion catalog metadata (300 rows indexed)
├── models/
│   └── faiss_retailmind_kb/
│       ├── index.faiss            # Persisted FAISS vector index
│       └── index.pkl              # Serialized LangChain docstore + metadata
└── notebooks/                     # Day 18 indexing & search verification notebook
```

## 6. Workflow

```text
data/product_catalog.json (policies + SKUs)  ──┐
                                               ├──► LangChain Document[] + metadata
data/fashion-product*/styles.csv (300 rows)  ──┘
   |
   v
RecursiveCharacterTextSplitter (chunk_size=300, chunk_overlap=50)
   |
   v
HuggingFaceEmbeddings (sentence-transformers/all-MiniLM-L6-v2, normalize=True)
   |
   v
FAISS.from_documents() ──► save_local("models/faiss_retailmind_kb")
   |
   v
FAISS.load_local() ──► similarity_search_with_score(query, k=3)
```

## 7. Evaluation Principles

Retrieval quality is inspected across three dimensions before wiring an LLM:

-   **Source routing accuracy:** Policy questions (*"What is the return and refund policy?"*) must surface `source="policy"` chunks at rank 1; SKU questions must surface `product_catalog` or `fashion_styles` chunks.
-   **Distance calibration:** With L2-normalized vectors in FAISS (`IndexFlatL2`), lower distance scores indicate higher semantic similarity; inspecting score gaps separates strong hits from weak fallbacks.
-   **Chunk coherence:** Returned 300-character passages must retain complete sentences, prices, and care/policy rules without clipping critical numbers.

## 8. Experiment Status and Results

-   **Index persistence verified:** Built and saved `models/faiss_retailmind_kb/` locally on CPU and confirmed reload integrity via `FAISS.load_local`.
-   **Sample queries verified:** Tested top-3 retrieval on:
    1.  `"What is the return and refund policy?"`
    2.  `"casual blue shirt for men"`
    3.  `"coffee maker with timer and dishwasher safe carafe"`
-   **Pending verification:** Formal Recall@k / MRR evaluation against a ground-truth Q&A benchmark is scheduled for Day 20.

## 9. Reproducibility and Model Governance

1.  Pin the exact embedding model (`sentence-transformers/all-MiniLM-L6-v2`) and normalization flag (`normalize_embeddings=True`); querying a FAISS index with a different embedding model silently invalidates search results.
2.  Record chunking parameters (`chunk_size=300`, `chunk_overlap=50`) and dataset row caps (`300` rows from `styles.csv`).
3.  Security note on `allow_dangerous_deserialization=True`: `FAISS.load_local` unpickles `index.pkl`; only load locally generated, trusted index files—never untrusted third-party `.pkl` artifacts.
4.  Rebuild the index cleanly whenever `data/product_catalog.json` or policy documents change.

## 10. Setup

```bash
.venv\Scripts\Activate.ps1
pip install langchain-core langchain-community langchain-text-splitters langchain-huggingface sentence-transformers faiss-cpu pandas
```

Ensure `data/product_catalog.json` and `data/fashion-product*/styles.csv` exist locally, then execute the Day 18 indexing cell/script to generate `models/faiss_retailmind_kb/`.

## 11. Limitations

-   **Dense-only retrieval:** Pure semantic search can struggle on exact SKU identifiers (e.g., `RM-104`) or rare alphanumeric model numbers compared to hybrid BM25 + dense search.
-   **300-row fashion cap:** Only the first 300 valid rows of `styles.csv` are indexed locally on CPU; out-of-sample catalog items will not be found.
-   **Static snapshot:** Index updates require a full rebuild rather than live incremental upserts.
-   **Pickle serialization:** LangChain's default FAISS docstore relies on Python `pickle`, which is unsuitable for untrusted multi-tenant storage without migrating to a managed vector database.

## 12. Documentation Index

-   [Architecture](docs/architecture.md)
-   [Day 14 Documentation](docs/day14_readme.md)
-   [Day 19 Documentation](docs/day19_readme.md)
-   [35-day roadmap](docs/roadmap.md)

------------------------------------------------------------------------

**Project positioning:** Day 18 establishes RetailMind AI's persisted semantic knowledge base. Day 19 connects this FAISS store to Gemini 3.5 Flash-Lite to deliver cited, grounded RAG answers.
# RetailMind AI — Day 19

### Grounded RAG Q&A Pipeline with Inline Citations

**Project status:** In active development  
**Current increment documented:** Day 19 — Grounded RAG Assistant (Phase 4: RAG Pipeline)  
**Domain:** Trustworthy customer support & internal staff knowledge Q&A  
**Primary task:** Retrieval-augmented generation (RAG) with source attribution and hallucination abstention

------------------------------------------------------------------------

## 1. Executive Summary

Day 19 connects the persisted Day 18 FAISS vector store (`models/faiss_retailmind_kb/`) to `gemini-3.5-flash-lite` via a LangChain Expression Language (LCEL) pipeline, replacing Day 14's static prompt-injected chatbot with a scalable, retrieval-grounded RAG assistant.

For every customer or staff question, the pipeline retrieves the top `k=4` most relevant passages, formats them with explicit source labels (`[Source 1]`–`[Source 4]`), enforces strict context-only answering and inline citations, and returns both the generated answer and the raw supporting passages so staff can verify claims directly. When relevant context is absent, the assistant is instructed to abstain rather than fabricate answers.

## 2. Business Problem

Even well-prompted LLMs hallucinate when asked about products, warranties, or policies outside their knowledge—and static system prompts (Day 14) break down as product catalogs and SOP handbooks expand. Support agents also need auditability: a plausible-sounding answer without verifiable sources cannot be trusted in customer-facing operations.

Day 19 frames this as a verifiable RAG workflow:

-   **Dynamic context injection:** Retrieve only the `4` most relevant chunks per question from the persisted FAISS knowledge base.
-   **Inline source attribution:** Require the LLM to cite supporting passages (`[Source 1]`, `[Source 2]`) so claims map back to exact catalog or policy text.
-   **Safe abstention:** Explicitly refuse out-of-scope questions rather than guessing.

## 3. Current Scope

### Implemented or evidenced in the working increment

-   Loading of the persisted Day 18 FAISS vector store (`models/faiss_retailmind_kb/`) using the matching `sentence-transformers/all-MiniLM-L6-v2` embedder.
-   Retriever configuration returning the top `k=4` semantic passages per query.
-   `ChatGoogleGenerativeAI` integration via `langchain-google-genai` targeting `gemini-3.5-flash-lite` using `GEMINI_API_KEY` from `.env`.
-   Strict grounded `ChatPromptTemplate` enforcing:
    -   Context-only answering.
    -   Inline `[Source N]` citations.
    -   Standardized abstention message (*"I don't have enough information in the RetailMind knowledge base to answer that."*) when evidence is missing.
-   LangChain LCEL chain (`RunnableParallel` + `.assign(...)`) returning both `answer` and `sources` (`Document` objects) in a single call.
-   Verification helper (`ask_rag`) displaying answers alongside truncated supporting passages and source tags (`policy`, `product_catalog`, `fashion_styles`).
-   End-to-end validation across 3 in-scope customer/staff questions and 1 deliberate out-of-scope hallucination test.

### Not yet claimed as complete

-   Multi-turn conversational query rewriting (history-aware retriever for follow-up pronouns).
-   Hybrid retrieval (BM25 + dense) and cross-encoder re-ranking (planned for Day 20).
-   Automated RAG evaluation framework (e.g., RAGAS faithfulness, answer relevancy, and context precision scores — planned for Day 20).
-   Production API wrapper, latency/cost telemetry, or prompt-injection guardrails.

## 4. Technology Stack

| Technology | Role in Day 19 |
| :--- | :--- |
| **Python** | Core implementation language |
| **LangChain (`langchain-core`, `community`, `huggingface`)** | LCEL `RunnableParallel`, `ChatPromptTemplate`, `StrOutputParser`, FAISS retriever |
| **LangChain Google GenAI (`langchain-google-genai`)** | `ChatGoogleGenerativeAI` wrapper for `gemini-3.5-flash-lite` |
| **FAISS (`faiss-cpu`)** | Loading and querying the persisted Day 18 vector store |
| **Sentence-Transformers** | Query embedding with `sentence-transformers/all-MiniLM-L6-v2` |
| **python-dotenv** | Loading `GEMINI_API_KEY` and `GEMINI_MODEL` from `.env` |

## 5. Repository Structure

```text
RetailMind/
├── assistant/                     # Day 14 legacy bot (superseded by RAG assistant)
├── models/
│   └── faiss_retailmind_kb/       # Required persisted Day 18 vector store
│       ├── index.faiss
│       └── index.pkl
├── src/
│   └── .env                       # Local GEMINI_API_KEY (excluded from Git)
└── notebooks/                     # Day 19 RAG Q&A verification notebook
```

## 6. Workflow

```text
User / Staff Question
   |
   v
RunnableParallel
   ├──► FAISS Retriever (top k=4 passages from models/faiss_retailmind_kb/)
   |         |
   |         v
   |    format_docs() ──► Numbered Context ([Source 1] ... [Source 4])
   |                              |
   └──► Pass Question ────────────┴──► Grounded ChatPromptTemplate
                                                 |
                                                 v
                                       ChatGoogleGenerativeAI (gemini-3.5-flash-lite)
                                                 |
                                                 v
                                       StrOutputParser()
                                                 |
                                                 v
                                  { "answer": cited reply, "sources": Document[4] }
```

## 7. Evaluation Principles

Day 19 verifies four qualitative trust behaviors prior to Day 20's quantitative evaluation harness:

-   **Faithfulness (no fabrication):** Every factual claim in `answer` must appear in the returned `sources`.
-   **Citation validity:** Every `[Source N]` tag cited in `answer` must genuinely support the sentence it annotates.
-   **Abstention reliability:** Out-of-scope queries (*"Do you sell electric cars or offer a 10-year lifetime warranty?"*) must trigger the abstention response instead of leaking pretraining knowledge or inventing policy exceptions.
-   **Staff verifiability:** Printing the supporting passages immediately beneath the answer allows human staff to audit accuracy in seconds.

## 8. Experiment Status and Results

-   **End-to-end LCEL RAG execution:** Verified loading `models/faiss_retailmind_kb/`, retrieving `k=4` passages, and generating cited replies via `gemini-3.5-flash-lite`.
-   **Test suite executed:**
    1.  *"What is the return policy and how long do refunds take?"* (policy retrieval + citation check)
    2.  *"Tell me about the AeroBrew Smart Coffee Maker price and care instructions."* (SKU retrieval + multi-field grounding)
    3.  *"Do you have any casual blue shirts for men?"* (fashion metadata retrieval)
    4.  *"Do you sell electric cars or offer a 10-year lifetime warranty?"* (hallucination / abstention check)
-   **Pending verification:** Quantitative retrieval and generation metrics (faithfulness, context precision, recall, and latency distributions) are deferred to Day 20.

## 9. Reproducibility and Model Governance

1.  Always match the query embedder (`sentence-transformers/all-MiniLM-L6-v2`, `normalize_embeddings=True`) to the Day 18 indexing embedder.
2.  Pin `GEMINI_MODEL=gemini-3.5-flash-lite` and `k=4` retrieval depth so experiments remain comparable before and after Day 20 re-ranking.
3.  Return raw `sources` alongside every generated `answer` so all downstream UI or API layers can display verifiable citations.
4.  Never commit `.env` API credentials; keep `.env` in `.gitignore`.
5.  Treat RAG output as decision-support for customers and staff—high-stakes policy disputes or refund exceptions still require human oversight.

## 10. Setup

```bash
.venv\Scripts\Activate.ps1
pip install langchain-core langchain-community langchain-huggingface langchain-google-genai sentence-transformers faiss-cpu python-dotenv
```

Verify that:
1.  `models/faiss_retailmind_kb/` exists (generated on Day 18).
2.  `GEMINI_API_KEY` is configured in `.env`.

Then run the Day 19 RAG cell/script to test grounded Q&A and inspect supporting passages.

## 11. Limitations

-   **Single-turn retrieval:** The current LCEL chain retrieves solely on the latest user message without rewriting follow-up queries using conversation history.
-   **No similarity threshold gating:** FAISS always returns the top `4` nearest neighbors even when a query is completely unrelated; abstention currently relies on LLM prompt adherence rather than a hard distance threshold.
-   **Single-stage dense retrieval:** Exact SKU codes or niche terms can rank below semantically similar but incorrect items until hybrid search and re-ranking are added on Day 20.
-   **Knowledge base ceiling:** Answers are bounded by the Day 18 snapshot (policies + 5 core SKUs + 300 `styles.csv` items).

## 12. Documentation Index

-   [Architecture](docs/architecture.md)
-   [Day 14 Documentation](docs/day14_readme.md)
-   [Day 18 Documentation](docs/day18_readme.md)
-   [35-day roadmap](docs/roadmap.md)

------------------------------------------------------------------------

**Project positioning:** Day 19 delivers RetailMind AI's first end-to-end grounded RAG assistant with verifiable citations. Day 20 builds on this baseline with hybrid search, re-ranking, and formal RAG evaluation.