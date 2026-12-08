# Model Selection Engine

A structured benchmarking and decision engine built with **scikit-learn** and **pandas** that evaluates machine learning models across **accuracy**, **training time**, and **inference speed**—and recommends the best model for a given production constraint rather than choosing blindly by accuracy alone.

## Problem Statement

A common mistake in applied machine learning is selecting whichever algorithm achieves the highest accuracy score without considering compute cost. In real-world systems, a 0.5% accuracy gain is rarely worth a 50x jump in prediction latency or training overhead.

This project replaces guesswork with repeatable measurements by comparing three algorithms with distinct computational profiles:

| Model | Preprocessing | Training Cost | Inference Speed | Primary Trade-off |
| :--- | :--- | :--- | :--- | :--- |
| **k-Nearest Neighbors (kNN)** | `StandardScaler` inside Pipeline | Near-instant (lazy learner) | Slow (distance search per query) | Fast to fit, expensive at query time |
| **Decision Tree** | None (scale-invariant) | Fast | Very fast (shallow rule traversal) | Ultra-low latency, higher variance |
| **Random Forest** | None (scale-invariant) | Slow (fits ensemble of trees) | Moderate (aggregates all trees) | Strong generalization, higher compute cost |

## Key Features

* **Leak-Free Pipelines:** Wraps feature scaling (`StandardScaler`) inside a scikit-learn `Pipeline` for kNN so test-set statistics never leak into training.
* **High-Resolution Timing:** Uses `time.perf_counter()` across repeated trials and reports the **median** to eliminate OS scheduling jitter.
* **Fair Hardware Control:** Runs all models single-threaded (`n_jobs=1`) by default so parallel thread overhead does not skew comparisons.
* **Dual Inference Profiling:** Captures both **batch throughput** (samples/sec across the test set) and **atomic latency** (single-row prediction time in ms, simulating live API requests).
* **Constraint-Aware Recommendation:** Normalizes metrics onto a `0–1` scale and ranks models using configurable deployment profiles (`accuracy_first`, `realtime_api`, `fast_retrain`).
* **Visual Trade-off Reporting:** Exports CSV benchmark tables and an accuracy-vs-latency scatter plot to `outputs/`.

## Project Structure

```text
model-selection-engine/
├── data/               # Raw or downloaded datasets
├── src/
│   ├── data_loader.py  # Dataset loading and stratified train/test split
│   ├── benchmark.py    # Model training, timing, and metric logging
│   ├── selector.py     # Min-max normalization and weighted ranking
│   └── visualizer.py   # Accuracy vs. inference speed plots
├── outputs/            # Generated CSV reports and charts
├── main.py             # Entry point to run the full pipeline
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Clone the repository

```bash
git clone [https://github.com/](https://github.com/)<your-username>/model-selection-engine.git
cd model-selection-engine
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the benchmark and selection engine

```bash
python main.py
```

Running `main.py` trains all models, logs timing and accuracy metrics to `outputs/benchmark_results.csv`, prints profile-based recommendations to the terminal, and saves trade-off plots in `outputs/`.

## Benchmark Results *(Replace with your actual run)*

> Dataset: `[Insert Dataset Name — e.g., 25,000 rows, 20 features, 80/20 stratified split]`  
> Trials: `Median of 3 runs | n_jobs=1`

| Model | Accuracy | Macro F1 | Train Time (s) | Batch Inference (ms) | Throughput (samples/s) | Single-Row Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **kNN (k=5)** | `0.8920` | `0.8918` | `0.0142` | `612.40` | `8,164.6` | `1.420` |
| **Decision Tree** | `0.8745` | `0.8741` | `0.3810` | `1.85` | `2,702,702.7` | `0.095` |
| **Random Forest** | `0.9310` | `0.9308` | `4.9250` | `68.10` | `73,421.4` | `4.850` |

![Accuracy vs. Inference Latency Trade-off](outputs/tradeoff_plot.png)

## Deployment Profiles & Selection Logic

Each metric is normalized to `[0, 1]` (higher is better for accuracy; lower is better for training time and inference latency), then combined into a weighted composite score:

| Profile | Accuracy Weight | Train Time Weight | Inference Weight | Typical Winner |
| :--- | :---: | :---: | :---: | :--- |
| **`accuracy_first`** (offline batch scoring) | `0.70` | `0.10` | `0.20` | Random Forest |
| **`realtime_api`** (strict latency budget) | `0.35` | `0.10` | `0.55` | Decision Tree |
| **`fast_retrain`** (frequent model refreshes) | `0.40` | `0.45` | `0.15` | Decision Tree / kNN |

## Key Takeaways

* **No universally "best" model exists:** Random Forest delivers the highest predictive performance, while Decision Tree dominates real-time latency by orders of magnitude.
* **kNN shifts cost from training to inference:** Its near-zero fit time looks attractive on paper, but inference latency scales poorly as dataset size grows.
* **Single-row latency differs from batch throughput:** Ensembles amortize overhead well in large batches, yet incur noticeable per-request overhead for single predictions.

## Environment & Reproducibility *(Replace with your specs)*

* **Python:** `3.11.x`
* **scikit-learn:** `1.5.x`
* **pandas:** `2.2.x`
* **Hardware:** `[e.g., Intel Core i5 / Apple M2, 16 GB RAM]`
* **Random Seed:** `42` (fixed across splits and tree estimators)

## License

This project is licensed under the MIT License.
