# Multiple Disease Prediction System

A Streamlit web app that estimates the risk of **diabetes**, **heart disease** and
**Parkinson's disease** from clinical measurements. It uses machine-learning models
that are evaluated honestly and that explain *why* they reached each result.

![Home page](docs/home.png)

> **Medical disclaimer:** this project is for education and research only. It is not a
> medical device and cannot diagnose any condition.

## Features

- **Three risk checkers** with validated inputs: plain-language labels, units, allowed
  ranges, dropdowns for categorical answers and help text on every field.
- **A probability, not just yes/no.** Each result is a 0–100% risk score with a risk
  level (Low / Moderate / Elevated / High) and the model's real sensitivity and
  specificity for context.
- **Explanations.** A chart shows which of your values pushed the risk up or down
  compared with a typical patient.
- **Example patients.** One click loads a real low-risk or high-risk case from the
  dataset. For Parkinson's you can also paste a whole row of 22 voice measurements.
- **Batch prediction.** Upload a CSV with many patients and download the scored results.
  Includes a template and a "try it with sample data" mode.
- **Model performance page.** Shows ROC curve, confusion matrix, feature importance and
  a comparison of every model that was tried.
- **Downloadable report** for each prediction (Markdown).
- **Warnings for out-of-range inputs** that fall outside anything the model was trained on.

![Prediction result with explanation](docs/prediction.png)

## Model results

All numbers are **out-of-sample**: they come from nested 5-fold cross-validation, so every
patient is scored by a model that was trained *and tuned* without them.

| Condition | Model used | ROC-AUC | Accuracy | Sensitivity | Specificity | Baseline accuracy* | Records |
|---|---|---|---|---|---|---|---|
| Diabetes | Random Forest | 0.84 | 77.0% | 65.3% | 83.2% | 65.1% | 768 |
| Heart disease | Random Forest | 0.91 | 85.1% | 80.4% | 89.0% | 54.3% | 302 |
| Parkinson's | Logistic Regression | 0.80 | 84.1% | 96.6% | 45.8% | 75.4% | 195 (32 people) |

\*Accuracy you would get by always predicting the most common outcome.

The Parkinson's model is good at catching people with Parkinson's, but it often flags
healthy people too. Only 8 of the 32 people in that dataset are healthy, so treat that
model with particular caution.

![Model performance page](docs/performance.png)

## What changed from the original version

The first version of this project had a few problems. Some of them gave wrong answers.

| Problem in the original | Fix |
|---|---|
| **Heart disease predictions were reversed.** In the Kaggle `heart.csv`, `target = 1` means *no* disease (it is inverted relative to the UCI source). The data itself confirms it: exercise angina and blocked vessels go with `target = 0`. The app told high-risk patients they were healthy. | The label is flipped before training and a regression test guards against it. Categorical codes (chest pain, ECG, slope, thal) were also decoded and shown as words. |
| **Parkinson's accuracy was inflated.** Each person has about 6 recordings, and a random split put the same voices in both training and test data. | Every split is made *by person*. |
| **Impossible zeros in the diabetes data** (BMI 0, glucose 0, insulin 0 for half the rows) were treated as real measurements. | They are treated as missing and filled with the median inside the model. |
| **The app crashed** on an empty field or a typo, because every input was free text. | Every input is a typed number field or dropdown, and values are validated. |
| **No scaling and one hard-coded model per disease.** | Each disease gets a scikit-learn pipeline (cleaning, imputation, scaling, one-hot encoding). Logistic regression, random forest and gradient boosting are compared and the best is kept. |
| **The reported accuracy came from one random split** and could not be reproduced (notebooks read from Colab paths). | One reproducible command retrains everything and records the metrics in `models/metrics.json`. |
| The background image CSS never showed, requirements listed only 2 packages, and there were no tests. | Removed. There is now a full requirements file, 51 automated tests and a GitHub Actions workflow. |

Measured the same fair way, the new models are about as accurate as the original
algorithms. Overall accuracy was never the main problem. The improvements are that heart
predictions now point the right way, the reported numbers can be trusted, and the app
gives probabilities and explanations instead of a bare yes/no.

## Getting started

Requires Python 3.11+.

```bash
git clone https://github.com/Og13570/Multiple-Disease-Prediction-System.git
cd Multiple-Disease-Prediction-System
pip install -r requirements.txt
streamlit run multiplediseaseprediction.py
```

Then open http://localhost:8501.

Trained models are included in `models/`. They were saved with scikit-learn 1.9.1. If you
run a different version, the app retrains them automatically the first time it starts,
which takes about a minute.

### Deploy to Streamlit Community Cloud

Push the repository to GitHub, create a new app at <https://share.streamlit.io>, and set
the main file to `multiplediseaseprediction.py`.

## Retraining the models

```bash
python -m mdps.training              # all three diseases (~1.5 minutes)
python -m mdps.training heart        # just one
python -m mdps.training --fast       # tiny model grid, for quick checks
```

This rewrites `models/<disease>.joblib` and `models/metrics.json`. The performance page
and README numbers come from that file.

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover data cleaning (including the heart-label fix and the split by person),
input validation, predictions and explanations, batch scoring, and headless runs of every
Streamlit page.

## Project structure

```
├── multiplediseaseprediction.py   # Streamlit entry point
├── mdps/
│   ├── config.py                  # feature definitions, labels, ranges, risk bands
│   ├── data.py                    # loading + cleaning (zeros, missing codes, heart label)
│   ├── training.py                # model comparison, nested CV, saving
│   ├── inference.py               # loading, validation, prediction, explanations, batch
│   ├── charts.py                  # Plotly figures
│   └── pages.py                   # the app's pages
├── data/                          # the three source datasets (CSV)
├── models/                        # trained pipelines + metrics.json
├── notebooks/                     # original exploration notebooks (kept for reference)
├── tests/                         # pytest suite
└── docs/                          # screenshots
```

## How the explanations work

For each input, the app swaps your value for a typical value from the training data (the
median, or the most common answer for dropdowns). Everything else stays the same, and the
app measures how much the predicted risk changes. A bar of +12 means your value raised the
risk by 12 percentage points compared with a typical value. This works with every model
type. Correlated inputs, such as the many jitter and shimmer measures for Parkinson's, can
each show a small effect even when together they matter a lot.

## Datasets

- **Diabetes:** [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database). 768 women of Pima heritage aged 21+.
- **Heart disease:** [UCI Heart Disease, Cleveland](https://archive.ics.uci.edu/dataset/45/heart+disease), using the Kaggle `heart.csv` version.
- **Parkinson's:** [Oxford Parkinson's Disease Detection Dataset](https://archive.ics.uci.edu/dataset/174/parkinsons) (Little et al., 2007). 195 voice recordings from 32 people.

### Limitations

The datasets are small, old and come from specific populations. Each condition is far
more common in these datasets than in the general population, so the probabilities are
higher than they would be for a random person. The Parkinson's features come from
lab-grade voice analysis software, not a phone microphone.

## Credits

Based on the original
[Multiple Disease Prediction System](https://github.com/shaadclt/Multiple-Disease-Prediction-System)
by Mohamed Shaad.
