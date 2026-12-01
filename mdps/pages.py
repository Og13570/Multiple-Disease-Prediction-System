"""Streamlit pages. ``multiplediseaseprediction.py`` wires them into the app."""

from __future__ import annotations

import io
import re
from datetime import datetime

import pandas as pd
import streamlit as st

from . import charts
from .config import DECISION_THRESHOLD, DISEASES, Disease, Feature
from .data import load_dataset
from .inference import (
    batch_predict,
    explain,
    format_value,
    load_metrics,
    load_model,
    predict,
    range_warnings,
    template,
    validate,
)

DISCLAIMER = (
    "This tool is for **education and research only**. It is not a medical device and "
    "cannot diagnose any condition. Always talk to a qualified healthcare professional "
    "about your health."
)

# Filled in by ``build_navigation`` so pages can link to each other.
PAGE_LINKS: dict[str, st.Page] = {}

BAND_ICONS = {"Low": ":material/check_circle:", "Moderate": ":material/info:",
              "Elevated": ":material/warning:", "High": ":material/error:"}


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def get_model(key: str):
    return load_model(key)


@st.cache_data
def get_metrics() -> dict:
    return load_metrics()


def metrics_for(key: str) -> dict:
    return get_metrics().get(key, {})


# ---------------------------------------------------------------------------
# Form state helpers
# ---------------------------------------------------------------------------
def _key(disease: Disease, f: Feature) -> str:
    return f"in:{disease.key}:{f.name}"


def _is_int(f: Feature) -> bool:
    return f.is_choice or f.fmt == "%d"


def _cast(f: Feature, v):
    return int(round(float(v))) if _is_int(f) else float(v)


def _set_values(disease: Disease, values: dict) -> None:
    for f in disease.features:
        if f.name in values and values[f.name] is not None:
            st.session_state[_key(disease, f)] = _cast(f, values[f.name])
    st.session_state.pop(f"result:{disease.key}", None)


def _init_state(disease: Disease) -> None:
    for f in disease.features:
        st.session_state.setdefault(_key(disease, f), _cast(f, f.default))


def _current_values(disease: Disease) -> dict:
    return {f.name: st.session_state[_key(disease, f)] for f in disease.features}


def _widget(disease: Disease, f: Feature) -> None:
    key = _key(disease, f)
    if f.is_choice:
        st.selectbox(f.display, options=list(f.options), format_func=f.options.get, key=key, help=f.help or None)
        return
    lo = 0 if f.zero_is_missing else f.min
    if _is_int(f):
        st.number_input(f.display, min_value=int(lo), max_value=int(f.max), step=int(f.step),
                        key=key, help=f.help or None)
    else:
        st.number_input(f.display, min_value=float(lo), max_value=float(f.max), step=float(f.step),
                        format=f.fmt, key=key, help=f.help or None)


def _parse_pasted(disease: Disease) -> None:
    """Callback: fill the form from one pasted row of values."""
    text = st.session_state.get(f"paste:{disease.key}", "")
    parts = [p for p in re.split(r"[,\s;]+", text.strip()) if p]
    n = len(disease.features)
    # Allow a full CSV row (with the recording name and status column) too.
    if disease.key == "parkinsons" and len(parts) == n + 2:
        parts = parts[1:17] + parts[18:]
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        st.session_state[f"paste_error:{disease.key}"] = "Only numbers can be pasted."
        return
    if len(nums) != n:
        st.session_state[f"paste_error:{disease.key}"] = f"Expected {n} values but found {len(nums)}."
        return
    values = dict(zip(disease.feature_names, nums))
    errors = validate(disease, values)
    if errors:
        st.session_state[f"paste_error:{disease.key}"] = " ".join(errors)
        return
    st.session_state.pop(f"paste_error:{disease.key}", None)
    _set_values(disease, values)


# ---------------------------------------------------------------------------
# Home
# ---------------------------------------------------------------------------
def home_page() -> None:
    st.title("Multiple Disease Prediction System")
    st.markdown(
        "Estimate the risk of **diabetes**, **heart disease** and **Parkinson's disease** from "
        "clinical measurements, with machine-learning models that explain *why* they "
        "reached each result."
    )

    cols = st.columns(3)
    for col, disease in zip(cols, DISEASES.values()):
        m = metrics_for(disease.key)
        with col.container(border=True):
            st.subheader(disease.name)
            st.caption(disease.description)
            if m:
                e = m["evaluation"]
                a, b = st.columns(2)
                a.metric("ROC-AUC", f"{e['roc_auc']:.2f}", help="Out-of-sample, nested cross-validation. 1.0 = perfect, 0.5 = guessing.")
                b.metric("Accuracy", f"{e['accuracy']:.0%}", help="Share of patients classified correctly on data the model never saw.")
                st.caption(f"{m['model']} · {m['data']['rows']} records")
            if disease.key in PAGE_LINKS:
                st.page_link(PAGE_LINKS[disease.key], label=f"Check {disease.name.lower()} risk",
                             icon=":material/arrow_forward:")

    st.subheader("How it works")
    a, b, c = st.columns(3)
    a.markdown("**1 · Enter measurements**  \nFill in the form, or load an example patient from the dataset to see how it works.")
    b.markdown("**2 · Get a risk estimate**  \nThe model returns a probability from 0–100% and a risk level from Low to High.")
    c.markdown("**3 · See what drove it**  \nA chart shows which of your values pushed the risk up or down compared with a typical patient.")

    st.markdown(
        "Need to score many patients at once? Use **Batch prediction** to upload a CSV. "
        "Curious how reliable the models are? **Model performance** shows how they score on "
        "patients they never saw during training."
    )
    st.warning(DISCLAIMER, icon=":material/medical_information:")


# ---------------------------------------------------------------------------
# Prediction pages
# ---------------------------------------------------------------------------
def prediction_page(disease: Disease) -> None:
    _init_state(disease)
    m = metrics_for(disease.key)
    model = get_model(disease.key)

    st.title(disease.name)
    st.markdown(disease.description)
    if m:
        e = m["evaluation"]
        st.caption(
            f"Model: **{m['model']}** · ROC-AUC **{e['roc_auc']:.2f}** and accuracy **{e['accuracy']:.0%}** "
            f"on patients it never saw · trained on {m['data']['rows']} records"
        )

    examples = m.get("examples", {})
    b1, b2, b3, _ = st.columns([1.2, 1.2, 0.8, 1.5])
    b1.button("Load low-risk example", icon=":material/person:", width="stretch",
              on_click=_set_values, args=(disease, examples.get("low", {})), disabled="low" not in examples)
    b2.button("Load high-risk example", icon=":material/person_alert:", width="stretch",
              on_click=_set_values, args=(disease, examples.get("high", {})), disabled="high" not in examples)
    b3.button("Reset", icon=":material/restart_alt:", width="stretch",
              on_click=_set_values, args=(disease, {f.name: f.default for f in disease.features}))

    if disease.key == "parkinsons":
        with st.expander("Paste a row of values", icon=":material/content_paste:"):
            st.caption(
                "Paste the 22 voice measurements in the order shown in the form (comma, tab or space "
                "separated). A full row copied from `parkinsons.csv`, including name and status, works too."
            )
            st.text_area("Values", key=f"paste:{disease.key}", label_visibility="collapsed")
            st.button("Fill form", on_click=_parse_pasted, args=(disease,))
            if err := st.session_state.get(f"paste_error:{disease.key}"):
                st.error(err)

    groups: dict[str, list[Feature]] = {}
    for f in disease.features:
        groups.setdefault(f.group, []).append(f)
    n_cols = 3

    with st.form(f"form:{disease.key}", border=True):
        for group, feats in groups.items():
            if group:
                st.markdown(f"**{group}**")
            cols = st.columns(n_cols)
            for i, f in enumerate(feats):
                with cols[i % n_cols]:
                    _widget(disease, f)
        submitted = st.form_submit_button("Estimate risk", type="primary", icon=":material/monitor_heart:")

    if submitted:
        values = _current_values(disease)
        errors = validate(disease, values)
        if errors:
            st.session_state.pop(f"result:{disease.key}", None)
            st.error("Please fix these inputs:\n\n" + "\n".join(f"- {e}" for e in errors))
        else:
            st.session_state[f"result:{disease.key}"] = values

    values = st.session_state.get(f"result:{disease.key}")
    if values:
        _render_result(disease, model, m, values)

    st.caption(DISCLAIMER)


def _render_result(disease: Disease, model, m: dict, values: dict) -> None:
    stats = m.get("feature_stats", {})
    pred = predict(model, disease, values)
    verdict = disease.positive_label if pred.positive else disease.negative_label

    st.divider()
    st.subheader("Result")
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.plotly_chart(charts.risk_gauge(pred.probability, pred.colour), width="stretch",
                        config={"displayModeBar": False})
        st.markdown(
            f"### {BAND_ICONS[pred.band]} {pred.band} risk\n"
            f"**{verdict}.** The model estimates a **{pred.probability:.0%}** probability; "
            f"results at or above {DECISION_THRESHOLD:.0%} are classed as positive."
        )
        if m:
            e = m["evaluation"]
            st.caption(
                f"For context: on unseen patients this model caught {e['sensitivity']:.0%} of people who had "
                f"the condition and correctly cleared {e['specificity']:.0%} of those who didn't."
            )

    stats_ok = bool(stats)
    with right:
        st.markdown("**What drove this result**")
        if stats_ok:
            exp = explain(model, disease, values, stats)
            exp["value_text"] = [format_value(disease, f, v) for f, v in zip(exp["feature"], exp["value"])]
            exp["reference_text"] = [format_value(disease, f, v) for f, v in zip(exp["feature"], exp["reference"])]
            exp["display"] = [f"{lbl} = {vt}" for lbl, vt in zip(exp["label"], exp["value_text"])]
            st.plotly_chart(charts.contributions(exp), width="stretch", config={"displayModeBar": False})
            st.caption(
                "Each bar shows how the risk would change if that one value were replaced by a typical "
                "value from the training data (median, or the most common answer) while everything "
                "else stayed the same."
            )
            top_up = exp[exp["contribution"] > 0.005].head(3)
            top_down = exp[exp["contribution"] < -0.005].head(3)
            bullets = [f"- **{r.label}** ({r.value_text}) raised the risk by {r.contribution * 100:.1f} points"
                       for r in top_up.itertuples()]
            bullets += [f"- **{r.label}** ({r.value_text}) lowered the risk by {-r.contribution * 100:.1f} points"
                        for r in top_down.itertuples()]
            if bullets:
                st.markdown("\n".join(bullets))
        else:
            st.info("Explanations are unavailable until the models are trained (`python -m mdps.training`).")

    for w in range_warnings(disease, values, stats):
        st.warning(w + " The estimate may be less reliable.", icon=":material/warning:")

    if stats_ok:
        with st.expander("Your inputs compared with a typical patient", icon=":material/table:"):
            table = exp[["label", "value_text", "reference_text", "contribution"]].rename(
                columns={"label": "Input", "value_text": "Your value", "reference_text": "Typical value",
                         "contribution": "Effect on risk (points)"}
            )
            table["Effect on risk (points)"] = (table["Effect on risk (points)"] * 100).round(1)
            st.dataframe(table, hide_index=True, width="stretch")

        st.download_button(
            "Download report",
            data=_report(disease, m, values, pred, verdict, exp),
            file_name=f"{disease.key}-risk-report.md",
            mime="text/markdown",
            icon=":material/download:",
        )


def _report(disease: Disease, m: dict, values: dict, pred, verdict: str, exp: pd.DataFrame) -> str:
    lines = [
        f"# {disease.name} risk report",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} by the Multiple Disease Prediction System.",
        "",
        f"**Risk level:** {pred.band} ({pred.probability:.1%})  ",
        f"**Result:** {verdict}  ",
        f"**Model:** {m.get('model', 'n/a')} (out-of-sample ROC-AUC {m.get('evaluation', {}).get('roc_auc', float('nan')):.2f})",
        "",
        "## Inputs",
        "",
        "| Input | Value | Typical | Effect on risk (points) |",
        "|---|---|---|---|",
    ]
    for r in exp.itertuples():
        lines.append(f"| {r.label} | {r.value_text} | {r.reference_text} | {r.contribution * 100:+.1f} |")
    lines += ["", "---", "", DISCLAIMER.replace("**", "")]
    return "\n".join(lines) + "\n"


def make_prediction_page(key: str):
    disease = DISEASES[key]

    def page() -> None:
        prediction_page(disease)

    page.__name__ = f"page_{key}"
    return page


def build_navigation():
    """Create the app's pages and return the ``st.navigation`` object."""
    predict_pages = {
        key: st.Page(make_prediction_page(key), title=d.name, icon=d.icon, url_path=key)
        for key, d in DISEASES.items()
    }
    PAGE_LINKS.update(predict_pages)
    return st.navigation(
        {
            "": [st.Page(home_page, title="Home", icon=":material/home:", default=True)],
            "Predict": list(predict_pages.values()),
            "Tools": [
                st.Page(batch_page, title="Batch prediction", icon=":material/table_view:", url_path="batch"),
                st.Page(performance_page, title="Model performance", icon=":material/insights:", url_path="performance"),
            ],
            "Info": [st.Page(about_page, title="About", icon=":material/info:", url_path="about")],
        }
    )


# ---------------------------------------------------------------------------
# Batch prediction
# ---------------------------------------------------------------------------
def batch_page() -> None:
    st.title("Batch prediction")
    st.markdown("Score many patients at once: upload a CSV with one row per patient and download the results.")

    key = st.segmented_control(
        "Condition", options=list(DISEASES), format_func=lambda k: DISEASES[k].name,
        default="diabetes", key="batch:disease",
    ) or "diabetes"
    disease = DISEASES[key]
    m = metrics_for(key)

    with st.expander("Required columns", icon=":material/view_column:"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Column": [f.name for f in disease.features],
                    "Meaning": [f.display for f in disease.features],
                    "Allowed values": [
                        ", ".join(f"{k} = {v}" for k, v in f.options.items()) if f.is_choice
                        else f"{f.min:g} – {f.max:g}" + (" (0 = not measured)" if f.zero_is_missing else "")
                        for f in disease.features
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption("Extra columns (e.g. a patient ID) are kept in the output unchanged.")

    c1, c2 = st.columns(2)
    c1.download_button(
        "Download CSV template",
        data=template(disease, examples=m.get("examples")).to_csv(index=False),
        file_name=f"{key}-template.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
    use_sample = c2.toggle("Use 25 patients from the dataset instead", key=f"batch:sample:{key}")

    upload = st.file_uploader("Upload CSV", type=["csv"], key=f"batch:file:{key}", disabled=use_sample)

    df = None
    if use_sample:
        X, y, _ = load_dataset(disease)
        sample = X.sample(25, random_state=7)
        df = sample.assign(actual=y.loc[sample.index].map({1: "has condition", 0: "no condition"}))
    elif upload is not None:
        try:
            df = pd.read_csv(io.BytesIO(upload.getvalue()), encoding="utf-8-sig")
        except Exception as exc:  # noqa: BLE001 - show any parse error to the user
            st.error(f"Could not read that file as CSV: {exc}")
            return

    if df is None:
        st.info("Upload a CSV, or switch on the sample toggle to try it out.", icon=":material/upload_file:")
        return

    try:
        result = batch_predict(get_model(key), disease, df)
    except ValueError as exc:
        st.error(f"{exc}. Download the template above to see the expected format.")
        return

    scored = result["risk_score"].notna()
    a, b, c = st.columns(3)
    a.metric("Patients", len(result))
    b.metric("Classed as positive", int((result["risk_score"] >= DECISION_THRESHOLD).sum()))
    c.metric("Rows with problems", int((~scored).sum()))

    first = ["risk_score", "risk_level", "prediction"] + (["actual"] if "actual" in result else [])
    st.dataframe(
        result[first + [c for c in result.columns if c not in first]],
        hide_index=True,
        width="stretch",
        column_config={
            "risk_score": st.column_config.ProgressColumn("Risk", format="percent", min_value=0, max_value=1),
            "risk_level": "Level",
            "prediction": "Result",
            "problems": "Problems",
        },
    )
    st.download_button(
        "Download results",
        data=result.to_csv(index=False),
        file_name=f"{key}-predictions.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
    )
    st.caption(DISCLAIMER)


# ---------------------------------------------------------------------------
# Model performance
# ---------------------------------------------------------------------------
def performance_page() -> None:
    st.title("Model performance")
    st.markdown(
        "Every number on this page comes from **nested cross-validation**: each patient is "
        "scored by a model that was trained and tuned without them. That makes these honest "
        "estimates of how the models do on new patients, not on the data they memorised."
    )
    metrics = get_metrics()
    if not metrics:
        st.warning("No metrics found. Train the models with `python -m mdps.training`.")
        return

    tabs = st.tabs([DISEASES[k].name for k in metrics])
    for tab, (key, m) in zip(tabs, metrics.items()):
        disease = DISEASES[key]
        e = m["evaluation"]
        with tab:
            a, b, c, d = st.columns(4)
            a.metric("ROC-AUC", f"{e['roc_auc']:.3f}",
                     help="How well the model ranks sick above healthy patients (0.5 = coin flip, 1 = perfect). "
                          f"Per-fold mean {e['roc_auc_fold_mean']:.3f} ± {e['roc_auc_fold_std']:.3f}.")
            b.metric("Accuracy", f"{e['accuracy']:.1%}",
                     delta=f"{(e['accuracy'] - e['majority_baseline_accuracy']) * 100:+.1f} pts vs. baseline",
                     help=f"Baseline: always guessing the most common outcome scores {e['majority_baseline_accuracy']:.1%}.",
                     delta_color="normal")
            c.metric("Sensitivity", f"{e['sensitivity']:.1%}", help="Share of people with the condition who were flagged.")
            d.metric("Specificity", f"{e['specificity']:.1%}", help="Share of people without the condition who were cleared.")

            left, right = st.columns(2)
            with left:
                st.markdown("**ROC curve**")
                st.plotly_chart(charts.roc_curve(e["roc_curve"]["fpr"], e["roc_curve"]["tpr"], e["roc_auc"]),
                                width="stretch", config={"displayModeBar": False})
            with right:
                st.markdown(f"**Confusion matrix** (threshold {m['threshold']:.0%})")
                st.plotly_chart(charts.confusion(e["confusion_matrix"], "healthy", "condition"),
                                width="stretch", config={"displayModeBar": False})

            st.markdown("**Which inputs matter most**")
            labels = {f.name: f.label for f in disease.features}
            st.plotly_chart(charts.importance(m["permutation_importance"], labels), width="stretch",
                            config={"displayModeBar": False})
            st.caption("Permutation importance: how much ROC-AUC drops when one input is randomly shuffled, "
                       "averaged over the held-out folds. Error bars show variation between folds.")

            st.markdown("**Models compared**")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Model": [r["model"] for r in m["candidates"]],
                        "CV ROC-AUC": [f"{r['cv_roc_auc']:.3f} ± {r['cv_roc_auc_std']:.3f}" for r in m["candidates"]],
                        "Best settings": [", ".join(f"{k}={v}" for k, v in r["params"].items()) for r in m["candidates"]],
                        "Used in app": ["✓" if r["model"] == m["model"] else "" for r in m["candidates"]],
                    }
                ),
                hide_index=True,
                width="stretch",
            )

            data = m["data"]
            notes = [
                f"{data['rows']} records ({data['positives']} with the condition, {data['negatives']} without)"
                + (f" from {data['subjects']} people" if data.get("subjects") else ""),
                f"Evaluation: {data['cv']}",
                f"Brier score {e['brier']:.3f} (lower = better-calibrated probabilities)",
                f"Trained {m['trained_at']} with scikit-learn {m['sklearn_version']}",
            ]
            if data.get("missing_values"):
                notes.append("Missing values imputed: " + ", ".join(f"{k} ({v})" for k, v in data["missing_values"].items()))
            if key == "heart":
                notes.append("Label fixed: in the Kaggle heart.csv `target = 1` means *no* disease; it is flipped before training.")
            st.markdown("**Data & method**\n\n" + "\n".join(f"- {n}" for n in notes))
            st.caption(f"Source: [{disease.source}]({disease.source_url})")


# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------
def about_page() -> None:
    st.title("About")
    st.warning(DISCLAIMER, icon=":material/medical_information:")
    st.markdown(
        """
### What this is
A teaching project that shows how machine learning can estimate disease risk from
routine measurements, and how to evaluate and explain such models responsibly.

### Datasets
"""
        + "\n".join(f"- **{d.name}:** [{d.source}]({d.source_url})" for d in DISEASES.values())
        + """

### How the models are built
- **Cleaning inside the model.** Impossible zeros in the diabetes data (e.g. a BMI of 0) are
  treated as *missing* and filled with the median; missing-value codes in the heart data are handled
  the same way. This happens inside the saved pipeline, so the app and the training code always agree.
- **Fair comparison of several models.** Logistic regression, random forest and gradient boosting
  are each tuned, and the one with the best cross-validated ROC-AUC is used.
- **Honest evaluation.** Nested cross-validation scores every patient with a model that never saw
  them. For Parkinson's, each person has about six recordings, so data is split *by person*.
- **Explanations.** For each prediction, the app measures how the risk changes when each input is
  replaced by a typical value.

### Limitations
- The datasets are small and old, and come from specific populations (e.g. Pima women aged 21+
  for diabetes; one clinic for heart disease). Results may not apply to other groups.
- The Parkinson's model uses lab-grade voice measurements, not a phone recording.
- Probabilities reflect how common each condition was **in these datasets**, which is much higher
  than in the general population.

### Credits
Based on the original *Multiple Disease Prediction System* by
[Mohamed Shaad](https://github.com/shaadclt/Multiple-Disease-Prediction-System).
"""
    )
