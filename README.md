# Industrial Machine Health & Maintenance Priority Scoring System

<p align="center">
  <b>Machine Learning-Based Predictive Maintenance Application</b>
</p>

## Project Overview

The Industrial Machine Health & Maintenance Priority Scoring System is a Machine Learning-based project developed using Python and Streamlit.

The application analyzes industrial machine operating conditions and sensor readings to predict potential machine failures, detect abnormal conditions, calculate machine health scores, and prioritize machines that require maintenance.

The main goal is to help manufacturing industries reduce unexpected machine breakdowns and improve maintenance planning.

## Project Objectives

- Predict potential machine failures using Machine Learning.
- Calculate machine health scores.
- Detect abnormal machine operating conditions.
- Analyze different types of machine failures.
- Identify important sensor readings associated with failures.
- Rank machines based on maintenance priority.

## Dataset

**AI4I 2020 Predictive Maintenance Dataset**

The project uses the AI4I 2020 dataset containing 10,000 machine records.

Important features include:

- Air Temperature [K]
- Process Temperature [K]
- Rotational Speed [rpm]
- Torque [Nm]
- Tool Wear [min]
- Machine Failure (Target)
- Failure Type

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Matplotlib
- Seaborn

## Machine Learning Algorithms

### 1. Random Forest Classifier
Used to predict whether a machine is likely to experience failure based on its operating conditions.

### 2. Isolation Forest
Used to identify unusual operating conditions and detect machine anomalies.

## Key Features

- Interactive Streamlit dashboard.
- Machine failure prediction.
- Machine health score calculation.
- Anomaly detection.
- Maintenance Priority Score calculation.
- Risk classification.
- Failure type analysis.
- Machine maintenance ranking.
- ML model performance evaluation.
- Downloadable maintenance analysis results.

## Maintenance Priority Scoring

The project calculates a Maintenance Priority Score (MPS) using four factors:

**Maintenance Priority Score:**

MPS = (0.50 × Failure Probability) + (0.25 × Anomaly Score) + (0.15 × Tool Wear) + (0.10 × Operating Stress)

**Machine Health Score:**

Health Score = 100 − MPS

### Risk Classification

| Risk Level | Priority Score |
|---|---|
| Critical | 80 and above |
| High | 60–79 |
| Medium | 40–59 |
| Low | Below 40 |

*Note: The scoring formula and risk thresholds are project-defined heuristics for demonstration, not validated industrial maintenance standards.*

## Project Structure

```text
industrial-machine-health-prediction/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/athulrr4/industrial-machine-health-prediction.git
```

### Step 2: Navigate to the Project Folder

```bash
cd industrial-machine-health-prediction
```

### Step 3: Create a Virtual Environment

```bash
python3 -m venv venv
```

### Step 4: Activate the Virtual Environment

```bash
source venv/bin/activate
```

### Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 6: Run the Streamlit Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

`http://localhost:8501`

## Application Modules

1. **Dashboard** – Displays machine health and risk distribution.
2. **Failure Analysis** – Analyzes machine failures and failure types.
3. **Maintenance Ranking** – Ranks machines according to maintenance priority.
4. **ML Model Performance** – Displays model evaluation metrics.
5. **Download Results** – Allows users to download analysis results.

## Future Enhancements

- Real-time IoT sensor integration.
- Real-time machine monitoring.
- Automated maintenance alerts.
- Advanced deep learning models.
- Cloud-based deployment.
- Integration with industrial monitoring systems.

## Disclaimer

This project is developed for educational and demonstration purposes. Predictions and maintenance priority scores should not be used as the sole basis for real-world industrial maintenance decisions.

## GitHub Repository

[Industrial Machine Health & Maintenance Priority Scoring System](https://github.com/athulrr4/industrial-machine-health-prediction)

## Author

Developed as a Data Science and Machine Learning project.
