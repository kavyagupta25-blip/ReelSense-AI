# ReelSense AI

### A Personalized Short-Video Recommendation System

ReelSense AI is a machine learning project that explores how short-video
platforms can recommend relevant content using user interaction and
engagement signals. Built around the KuaiRec short-video recommendation
dataset, the system analyses viewing behaviour and develops
recommendation models to rank videos for individual users.

The goal is to go beyond popularity-only recommendations by combining
signals such as viewing history, engagement, video characteristics, and
interaction patterns.

------------------------------------------------------------------------

## Overview

Short-video platforms must rank a large catalogue of videos for users
with different interests. A useful recommendation system needs to
identify relevant content, account for implicit feedback, and avoid
repeatedly recommending only the most popular videos.

ReelSense AI approaches this problem through data analysis, engagement
feature engineering, recommendation modelling, and offline evaluation.

## Key Capabilities

-   **Personalized recommendations** based on observed user--video
    interactions.
-   **Engagement-aware ranking** using viewing and interaction signals
    rather than treating every interaction as an explicit rating.
-   **Collaborative filtering** to discover patterns across users and
    videos.
-   **Popularity-aware recommendations** that provide a baseline while
    allowing less-exposed videos to be considered.
-   **Offline model evaluation** using top-K recommendation metrics.
-   **Recommendation API** for requesting ranked video recommendations.
-   **Interactive application** for exploring recommendation results.

> The exact recommendation methods, evaluation results, and application
> details should be updated to match the final implemented system before
> publishing the completed project.

## Dataset

This project uses the **KuaiRec dataset**, a short-video recommendation
dataset containing user--video interaction records.

The primary interaction file used during analysis is `big_matrix.csv`.

Dataset characteristics observed during preprocessing:

  Measure                                      Value
  ------------------------------------- ------------
  Original interactions                   12,530,806
  Cleaned interactions                    11,564,987
  Unique users                                 7,176
  Unique videos                               10,728
  Distinct user--video pairs              10,300,969
  Observed interaction-matrix density         13.38%

The interaction data contains implicit feedback, including play
duration, video duration, timestamps, and watch ratio. Repeated
interactions are meaningful and are treated separately from unique
user--video pairs. Watch ratios above 1 are retained as they may
represent replay behaviour.

**Dataset source:** [KuaiRec: A Fully-observed Dataset for Recommender
Systems](https://kuairec.com/)

Please review the dataset's official terms and citation requirements
when redistributing or publishing derived data.

## Methodology

The system is organised around the following workflow:

1.  **Data preparation** -- inspect, validate, and clean interaction
    records while preserving meaningful repeat-view behaviour.
2.  **Exploratory analysis** -- study user activity, video popularity,
    engagement distributions, repeat viewing, and temporal patterns.
3.  **Feature engineering** -- construct user, video, interaction, and
    temporal features; transform highly skewed engagement signals where
    appropriate.
4.  **Recommendation modelling** -- train and compare recommendation
    approaches, including a popularity baseline and
    collaborative-filtering methods.
5.  **Evaluation** -- assess ranked recommendations on chronological
    holdout data to reduce temporal leakage.
6.  **Serving and application** -- expose recommendation functionality
    through an API and connect it to an interactive interface.

## Evaluation

Recommendation quality should be evaluated on held-out future
interactions rather than only on randomly selected records.

Top-K ranking metrics used for evaluation include:

-   **Precision@K** -- proportion of recommended items that are
    relevant.
-   **Recall@K** -- proportion of relevant items recovered in the
    recommendation list.
-   **NDCG@K** -- ranking quality with greater weight assigned to
    relevant items appearing near the top.

The final results section should report the actual metrics, test
protocol, baseline comparison, and selected model after experiments are
complete. No performance figures are stated here because they must come
from the final reproducible evaluation.

## Technology Stack

The project uses Python for data processing and machine learning.

  Area                         Technologies
  ---------------------------- --------------------------------------------------
  Programming                  Python
  Data processing              Pandas, NumPy, PyArrow
  Analysis and visualisation   Matplotlib, Seaborn
  Machine learning             Scikit-learn and selected recommendation methods
  API                          FastAPI
  Interactive application      Streamlit
  Development                  Jupyter Notebook, VS Code, Git, GitHub

Keep this list aligned with the packages and tools actually used in the
final implementation.

## Repository Structure

A typical project layout is:

``` text
ReelSense-AI/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── reports/
│   ├── data_cleaning_report.txt
│   └── eda_report/
│       ├── eda_report.txt
│       ├── figures/
│       └── tables/
├── src/
│   ├── data/
│   ├── analysis/
│   ├── features/
│   ├── models/
│   └── api/
├── app/
├── requirements.txt
├── .gitignore
└── README.md
```

The folders shown for modelling, features, API, and application code
represent the intended final organisation; adjust the tree to match the
actual repository.

## Getting Started

### 1. Clone the repository

``` bash
git clone https://github.com/kavyagupta25-blip/ReelSense-AI.git
cd ReelSense-AI
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Configure the dataset

Download the KuaiRec dataset from its official source and place the
required files in the expected data directory. Follow the repository's
data-preparation instructions and ensure paths match the project
configuration.

### 5. Run the application

Once the final API and interface entry points are implemented, add their
exact commands here. For example:

``` bash
# API example — update the module path to the final entry point
uvicorn src.api.main:app --reload

# Streamlit example — update the path to the final application file
streamlit run app/app.py
```

## Reproducibility and Data Handling

-   Keep original raw data unchanged.
-   Store generated and processed data separately from raw data.
-   Do not commit large datasets, credentials, virtual environments, or
    machine-specific files to GitHub.
-   Record the train, validation, and test time boundaries used for
    model evaluation.
-   Fix random seeds where sampling or model training involves
    randomness.
-   Report results from the same evaluation protocol when comparing
    models.

## Results

Add a concise results table after the final experiments have been
completed. Include the baseline and each evaluated model, the evaluation
split, and the relevant Precision@K, Recall@K, and NDCG@K values.

  Model                       Precision@K   Recall@K   NDCG@K
  ------------------------- ------------- ---------- --------
  Popularity baseline                 ---        ---      ---
  Collaborative filtering             ---        ---      ---
  Final selected model                ---        ---      ---

Replace the placeholders with measured results; do not publish estimated
or illustrative scores as experimental results.

## Future Improvements

Potential extensions include improved cold-start handling,
diversity-aware re-ranking, recommendation explanations, model
monitoring, and evaluation on additional datasets.

## Acknowledgements

This project uses the KuaiRec dataset for academic and experimental
recommendation-system development. Please cite the original dataset
publication and comply with its usage terms.

------------------------------------------------------------------------

**ReelSense AI** --- exploring more relevant, engagement-aware
recommendations for short-form video.
