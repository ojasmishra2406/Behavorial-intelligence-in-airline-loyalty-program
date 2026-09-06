# Airline Loyalty Behavioral Intelligence

## Project Overview

This repository contains a comprehensive behavioral intelligence system designed for a Canadian airline's loyalty program (spanning data from 2012 to 2018). Unlike traditional models that only track formal account cancellations, this project predicts "soft churn"—identifying members who are behaviorally disengaging long before they formally leave the program. 

The system utilizes machine learning (XGBoost, K-Means) to predict churn risk, segment users into five distinct behavioral archetypes, and provide actionable marketing interventions. These insights are exposed via an interactive Streamlit dashboard known as the **Loyalty Intelligence Hub**, enabling marketing managers and business analysts to build high-ROI retention campaigns without writing any code.

## Features

- **Soft Churn Prediction**: Predicts disengagement using a custom Behavioral Disengagement Score (BDS) that factors in flight inactivity, redemption dormancy, and point momentum.
- **Loyalty Segmentation**: Groups members into five behavioral archetypes: *Crown Holders, Silent Investors, Budget Explorers, Drifting Stars, and Ghost Members*.
- **Loyalty Intelligence Hub**: An interactive, multi-page Streamlit application with:
  - **Mission Control**: Portfolio health and risk heatmaps.
  - **Member Risk Scanner**: Individual customer lookup for personalized churn diagnostics based on SHAP values.
  - **Segment Explorer**: Insights into each loyalty archetype.
  - **Campaign Builder**: Interactive ROI calculator for retention campaigns.
- **Survival Analysis**: Kaplan-Meier and Cox Proportional Hazards modeling to understand time-to-churn across different customer tiers.

## Architecture & How It Works

The pipeline is structured into independent scripts that process data, engineer features, train models, and output artifacts for the frontend:

1. **Data Processing (`load_and_merge.py`, `build_model_dataset.py`)**: Loads flight activity, loyalty history, and calendar data, merges them, and cleans anomalies.
2. **Feature Engineering (`feature_engineering_*.py`)**: Extracts temporal features (like flight recency and earning velocity) and demographic details.
3. **Segmentation (`segmentation_*.py`)**: Applies K-Means clustering on RFMET (Recency, Frequency, Monetary, Engagement, Tier) features to create behavioral archetypes, visualized with UMAP.
4. **Churn Modeling (`train_models.py`)**: A time-based train/test split trains a Logistic Regression baseline and an optimized XGBoost classifier to predict behavioral churn.
5. **Insights & Explainability (`shap_explainability.py`, `survival_analysis.py`)**: Generates SHAP values for model interpretability and conducts survival analysis to evaluate customer lifetimes.
6. **Web Dashboard (`airline_loyalty_app/app.py`)**: Consumes the precomputed CSVs, JSON playbooks, and serialized models from the `outputs/` directory to serve an interactive UI.

## Tech Stack

- **Data Processing & Analysis**: Python, Pandas, NumPy
- **Machine Learning**: Scikit-Learn, XGBoost, UMAP (umap-learn), Lifelines (Survival Analysis)
- **Model Explainability**: SHAP
- **Visualization**: Plotly
- **Web Dashboard**: Streamlit

## Project Structure

```text
.
├── airline_loyalty_app/        # Streamlit dashboard application
│   ├── app.py                  # Main entry point for the dashboard
│   ├── pages/                  # Streamlit multi-page structure
│   ├── utils/                  # Helper functions for the app
│   ├── data/                   # Data consumed by the app
│   ├── models/                 # Serialized models used by the app
│   ├── assets/                 # Images/CSS
│   └── requirements.txt        # App dependencies
├── load_and_merge.py           # Data ingestion
├── anomaly_audit.py            # Data auditing
├── build_model_dataset.py      # Preprocessing
├── feature_engineering_*.py    # Feature generation (temporal, demographics)
├── segmentation_*.py           # K-Means clustering & UMAP visualization
├── train_models.py             # Logistic Regression & XGBoost churn models
├── survival_analysis.py        # Kaplan-Meier & Cox Proportional Hazards
├── shap_explainability.py      # SHAP feature importance
├── outputs/                    # Generated datasets, HTML plots, and serialized models
├── run_tests.py                # Verification tests for the app and data
├── README.md                   # Project documentation
└── Howtouse.md                 # Setup and usage guide
```

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/your-repository-name.git
   cd your-repository-name
   ```

2. **Set up the Python Environment:**
   Create and activate a virtual environment.
   ```bash
   python -m venv venv
   # On Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   # On Mac/Linux:
   source venv/bin/activate
   ```

3. **Install Requirements:**
   ```bash
   pip install -r airline_loyalty_app/requirements.txt
   ```

## Usage

**Running the Web Dashboard:**
Start the Loyalty Intelligence Hub locally via Streamlit:
```bash
python -m streamlit run airline_loyalty_app/app.py
```
Your browser will open automatically to `http://localhost:8501`.

**Running the ML Pipeline:**
To regenerate models and data artifacts from scratch, execute the root-level Python scripts sequentially starting with data ingestion (`load_and_merge.py`) all the way through to modeling (`train_models.py`) and explainability.

## Testing

A test suite is included to verify the Streamlit app components and data dependencies. Run the tests using:
```bash
python run_tests.py
```
This will check for required data artifacts (`members_scored.csv`, `shap_values_per_member.csv`, etc.), ensure Streamlit pages compile correctly, and validate data integrity (e.g., no null probabilities).

## Benchmarks & Results

- **Model Performance**: The XGBoost classifier outperforms the baseline with an **ROC-AUC of 0.7325** and an F1-Score of 0.5793. The optimal probability threshold for detection is tuned to 0.35.
- **Early Detection**: Identifies approximately 50% of churners 6 to 12 months before they officially cancel.
- **Key Churn Driver**: SHAP analysis identifies "months since last activity" as the single strongest predictor of churn.
- **Business Impact**: High-risk members hold $7.67 million in Customer Lifetime Value. Implementing targeted retention campaigns is estimated to yield an ~427x ROI on direct campaign spend.

## Limitations

- **Cohort Restriction**: Only operational on members who enrolled before June 2017 to ensure sufficient tenure for reliable behavioral signals.
- **Temporal Split Considerations**: Hard cancellations from 2017 were excluded from training to maintain strict time-based evaluation integrity and predict purely "soft churn."
- **Overfitting in Cox Model**: The Cox Proportional Hazards model exhibited signs of overfitting on the limited number of hard cancellations, making Kaplan-Meier the preferred methodology for survival insights.
- **Geographic Scope**: Trained exclusively on the 2012–2018 Canadian cohort.

## Future Improvements

- **Real-Time API**: Transition from batch script processing to a real-time prediction API for live platform integration.
- **Expanded Labels**: Incorporate 2017 hard cancellations into the training set in future iterations to improve model recall.
- **Onboarding Interventions**: Develop specific strategies to prevent "Ghost Members" (users who sign up but never fly), potentially via automated onboarding sequences.
- **Global Rollout**: Expand training and evaluation to include loyalty members from other global regions.
