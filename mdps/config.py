"""Feature and disease definitions shared by training, inference and the UI.

Everything the app needs to know about a disease - which columns the model
uses, what each one means, sensible input bounds, and how categorical codes
map to human-readable labels - lives here, so the training code and the web
app can never disagree about the feature order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
DECISION_THRESHOLD = 0.5


@dataclass(frozen=True)
class Feature:
    """One model input."""

    name: str  # column name in the CSV (and model input)
    label: str  # short human-readable label
    help: str = ""
    unit: str = ""
    min: float = 0.0
    max: float = 1.0
    step: float = 1.0
    default: float = 0.0
    fmt: str = "%d"
    # For categorical features: code -> label. Empty for numeric features.
    options: dict[int, str] = field(default_factory=dict)
    # Optional section heading used to group inputs in the UI.
    group: str = ""
    # True when a 0 in the raw data means "not measured" (diabetes dataset).
    zero_is_missing: bool = False
    # True when the model one-hot encodes this feature instead of scaling it.
    one_hot: bool = False

    @property
    def is_choice(self) -> bool:
        return bool(self.options)

    @property
    def display(self) -> str:
        return f"{self.label} ({self.unit})" if self.unit else self.label


@dataclass(frozen=True)
class Disease:
    key: str
    name: str
    icon: str
    csv: str
    target: str
    description: str
    positive_label: str
    negative_label: str
    features: tuple[Feature, ...]
    source: str
    source_url: str

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]

    @property
    def csv_path(self) -> Path:
        return DATA_DIR / self.csv

    @property
    def model_path(self) -> Path:
        return MODELS_DIR / f"{self.key}.joblib"

    def feature(self, name: str) -> Feature:
        for f in self.features:
            if f.name == name:
                return f
        raise KeyError(name)


# ---------------------------------------------------------------------------
# Diabetes - Pima Indians Diabetes Database
# ---------------------------------------------------------------------------
DIABETES = Disease(
    key="diabetes",
    name="Diabetes",
    icon=":material/glucose:",
    csv="diabetes.csv",
    target="Outcome",
    description=(
        "Estimates the likelihood of type 2 diabetes from routine clinical "
        "measurements such as glucose, BMI and age."
    ),
    positive_label="Signs consistent with diabetes",
    negative_label="No strong signs of diabetes",
    source="Pima Indians Diabetes Database (National Institute of Diabetes and "
    "Digestive and Kidney Diseases)",
    source_url="https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database",
    features=(
        Feature("Pregnancies", "Pregnancies", "Number of times pregnant (0 if never or not applicable).",
                min=0, max=20, step=1, default=1),
        Feature("Glucose", "Glucose", "Plasma glucose concentration 2 hours into an oral glucose tolerance test.",
                unit="mg/dL", min=40, max=250, step=1, default=110, zero_is_missing=True),
        Feature("BloodPressure", "Blood pressure", "Diastolic (lower number) blood pressure. Enter 0 if unknown.",
                unit="mm Hg", min=0, max=140, step=1, default=72, zero_is_missing=True),
        Feature("SkinThickness", "Skin thickness", "Triceps skin-fold thickness. Enter 0 if not measured.",
                unit="mm", min=0, max=100, step=1, default=0, zero_is_missing=True),
        Feature("Insulin", "Insulin", "2-hour serum insulin. Enter 0 if not measured.",
                unit="µU/mL", min=0, max=900, step=1, default=0, zero_is_missing=True),
        Feature("BMI", "BMI", "Body-mass index: weight in kg / (height in m)².",
                unit="kg/m²", min=10, max=70, step=0.1, default=27.5, fmt="%.1f", zero_is_missing=True),
        Feature("DiabetesPedigreeFunction", "Diabetes pedigree",
                "A score of family history of diabetes (higher = more relatives with diabetes). "
                "Typical values are 0.1-1.0; the population median is about 0.37.",
                min=0.05, max=2.5, step=0.01, default=0.37, fmt="%.3f"),
        Feature("Age", "Age", unit="years", min=18, max=100, step=1, default=35),
    ),
)

# ---------------------------------------------------------------------------
# Heart disease - Cleveland heart disease data (Kaggle "heart.csv" variant)
#
# The Kaggle file re-codes several UCI columns. The mappings below were
# recovered by matching the category counts to the original UCI file and are
# confirmed by the data itself (e.g. exercise angina and blocked vessels are
# associated with target == 0). In this file target == 1 means *no* disease,
# so `data.load_dataset` flips it: the models predict 1 = heart disease.
# ---------------------------------------------------------------------------
HEART = Disease(
    key="heart",
    name="Heart Disease",
    icon=":material/cardiology:",
    csv="heart.csv",
    target="target",
    description=(
        "Estimates the likelihood of coronary heart disease from age, symptoms "
        "and cardiac test results (ECG, exercise test, fluoroscopy)."
    ),
    positive_label="Signs consistent with heart disease",
    negative_label="No strong signs of heart disease",
    source="UCI Heart Disease - Cleveland Clinic Foundation",
    source_url="https://archive.ics.uci.edu/dataset/45/heart+disease",
    features=(
        Feature("age", "Age", unit="years", min=18, max=100, step=1, default=54),
        Feature("sex", "Sex", options={1: "Male", 0: "Female"}, default=1),
        Feature("cp", "Chest pain type", "The kind of chest pain the patient reports.",
                options={3: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 0: "Asymptomatic"},
                default=2, one_hot=True),
        Feature("trestbps", "Resting blood pressure", "Systolic blood pressure at rest.",
                unit="mm Hg", min=80, max=220, step=1, default=130),
        Feature("chol", "Cholesterol", "Serum cholesterol.", unit="mg/dL", min=100, max=600, step=1, default=240),
        Feature("fbs", "Fasting blood sugar > 120 mg/dL", options={0: "No", 1: "Yes"}, default=0),
        Feature("restecg", "Resting ECG", "Resting electrocardiogram result.",
                options={1: "Normal", 2: "ST-T wave abnormality", 0: "Left ventricular hypertrophy"},
                default=1, one_hot=True),
        Feature("thalach", "Max heart rate", "Maximum heart rate achieved during an exercise test.",
                unit="bpm", min=60, max=220, step=1, default=150),
        Feature("exang", "Exercise-induced angina", "Chest pain brought on by the exercise test.",
                options={0: "No", 1: "Yes"}, default=0),
        Feature("oldpeak", "ST depression", "ST depression induced by exercise relative to rest.",
                unit="mm", min=0, max=7, step=0.1, default=0.8, fmt="%.1f"),
        Feature("slope", "ST slope", "Slope of the peak-exercise ST segment.",
                options={2: "Upsloping", 1: "Flat", 0: "Downsloping"}, default=2, one_hot=True),
        Feature("ca", "Major vessels (fluoroscopy)", "Number of major vessels (0-3) coloured by fluoroscopy.",
                options={0: "0", 1: "1", 2: "2", 3: "3"}, default=0),
        Feature("thal", "Thallium stress test", "Result of the thallium heart scan.",
                options={2: "Normal", 1: "Fixed defect", 3: "Reversible defect"}, default=2, one_hot=True),
    ),
)

# ---------------------------------------------------------------------------
# Parkinson's - Oxford Parkinson's Disease Detection (voice recordings)
# ---------------------------------------------------------------------------
_F, _J, _S, _N, _X = (
    "Vocal frequency",
    "Jitter (frequency variation)",
    "Shimmer (amplitude variation)",
    "Noise ratios",
    "Nonlinear dynamics",
)


def _pk(name: str, label: str, group: str, lo: float, hi: float, default: float, step: float, fmt: str,
        help_: str = "", unit: str = "") -> Feature:
    return Feature(name, label, help_, unit=unit, min=lo, max=hi, step=step, default=default, fmt=fmt, group=group)


PARKINSONS = Disease(
    key="parkinsons",
    name="Parkinson's Disease",
    icon=":material/neurology:",
    csv="parkinsons.csv",
    target="status",
    description=(
        "Estimates the likelihood of Parkinson's disease from 22 measurements of "
        "a sustained voice recording (pitch, jitter, shimmer and noise)."
    ),
    positive_label="Voice pattern consistent with Parkinson's",
    negative_label="Voice pattern not typical of Parkinson's",
    source="Oxford Parkinson's Disease Detection Dataset (Little et al., 2007)",
    source_url="https://archive.ics.uci.edu/dataset/174/parkinsons",
    features=(
        _pk("MDVP:Fo(Hz)", "Average pitch Fo", _F, 50, 400, 148.79, 0.01, "%.3f", "Average vocal fundamental frequency.", "Hz"),
        _pk("MDVP:Fhi(Hz)", "Maximum pitch Fhi", _F, 50, 700, 175.83, 0.01, "%.3f", "Maximum vocal fundamental frequency.", "Hz"),
        _pk("MDVP:Flo(Hz)", "Minimum pitch Flo", _F, 40, 400, 104.32, 0.01, "%.3f", "Minimum vocal fundamental frequency.", "Hz"),
        _pk("MDVP:Jitter(%)", "Jitter %", _J, 0.0, 0.1, 0.00494, 0.00001, "%.5f"),
        _pk("MDVP:Jitter(Abs)", "Absolute jitter", _J, 0.0, 0.001, 0.00003, 0.000001, "%.6f", unit="s"),
        _pk("MDVP:RAP", "RAP", _J, 0.0, 0.1, 0.0025, 0.00001, "%.5f", "Relative amplitude perturbation."),
        _pk("MDVP:PPQ", "PPQ", _J, 0.0, 0.1, 0.00269, 0.00001, "%.5f", "Five-point period perturbation quotient."),
        _pk("Jitter:DDP", "DDP", _J, 0.0, 0.2, 0.00749, 0.00001, "%.5f", "Average absolute difference of differences between cycles."),
        _pk("MDVP:Shimmer", "Local shimmer", _S, 0.0, 0.3, 0.02297, 0.00001, "%.5f"),
        _pk("MDVP:Shimmer(dB)", "Shimmer", _S, 0.0, 3.0, 0.221, 0.001, "%.3f", unit="dB"),
        _pk("Shimmer:APQ3", "APQ3", _S, 0.0, 0.2, 0.01279, 0.00001, "%.5f", "Three-point amplitude perturbation quotient."),
        _pk("Shimmer:APQ5", "APQ5", _S, 0.0, 0.2, 0.01347, 0.00001, "%.5f", "Five-point amplitude perturbation quotient."),
        _pk("MDVP:APQ", "APQ (11-point)", _S, 0.0, 0.3, 0.01826, 0.00001, "%.5f", "11-point amplitude perturbation quotient."),
        _pk("Shimmer:DDA", "DDA", _S, 0.0, 0.5, 0.03836, 0.00001, "%.5f", "Average absolute difference between consecutive amplitude differences."),
        _pk("NHR", "NHR", _N, 0.0, 1.0, 0.01166, 0.00001, "%.5f", "Noise-to-harmonics ratio."),
        _pk("HNR", "HNR", _N, 0.0, 50.0, 22.085, 0.001, "%.3f", "Harmonics-to-noise ratio.", "dB"),
        _pk("RPDE", "RPDE", _X, 0.0, 1.0, 0.495954, 0.000001, "%.6f", "Recurrence period density entropy."),
        _pk("DFA", "DFA", _X, 0.0, 1.0, 0.722254, 0.000001, "%.6f", "Detrended fluctuation analysis exponent."),
        _pk("spread1", "Spread 1", _X, -10.0, 0.0, -5.720868, 0.000001, "%.6f", "Nonlinear measure of fundamental frequency variation."),
        _pk("spread2", "Spread 2", _X, 0.0, 1.0, 0.218885, 0.000001, "%.6f", "Nonlinear measure of fundamental frequency variation."),
        _pk("D2", "D2", _X, 0.0, 5.0, 2.361532, 0.000001, "%.6f", "Correlation dimension."),
        _pk("PPE", "PPE", _X, 0.0, 1.0, 0.194052, 0.000001, "%.6f", "Pitch period entropy."),
    ),
)

DISEASES: dict[str, Disease] = {d.key: d for d in (DIABETES, HEART, PARKINSONS)}

RISK_BANDS = (
    # (upper bound, label, status colour)
    (0.25, "Low", "#0aac23"),
    (0.50, "Moderate", "#fbb315"),
    (0.75, "Elevated", "#f18a59"),
    (1.01, "High", "#dc3c3d"),
)


def risk_band(probability: float) -> tuple[str, str]:
    """Return (label, colour) for a predicted probability."""
    for upper, label, colour in RISK_BANDS:
        if probability < upper:
            return label, colour
    return RISK_BANDS[-1][1], RISK_BANDS[-1][2]
