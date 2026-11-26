import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diabetes Risk Prediction", page_icon="🩺", layout="wide")

BASE = Path(__file__).parent
MODELS = BASE / "models"
DATA = BASE / "data"


@st.cache_resource
def load_models():
    meta = json.loads((MODELS / "metadata.json").read_text())
    models = {name: joblib.load(MODELS / fname) for name, fname in meta["model_files"].items()}
    return meta, models


@st.cache_data
def load_sample():
    return pd.read_csv(DATA / "app_sample.csv.gz")


@st.cache_data
def load_importance():
    return pd.read_csv(MODELS / "feature_importance.csv")


meta, models = load_models()
sample = load_sample()
importance = load_importance()

st.title("🩺 Predicting Diabetes from Routine Health Data")
st.caption(f"{meta['n_train'] + meta['n_test']:,} patients · 4 models · best: {meta['best_model']}")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Executive Summary", "Descriptive Analytics", "Model Performance", "Interactive Prediction"]
)

with tab1:
    res = pd.DataFrame(meta["results"]).set_index("Model")
    best = res.loc[meta["best_model"]]
    top4 = importance["feature"].head(4).str.replace("_", " ").tolist()

    st.header("Executive summary")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients analysed", f"{meta['n_train'] + meta['n_test']:,}")
    c2.metric("Have diabetes", f"{meta['prevalence']:.0%}")
    c3.metric("Models compared", len(models))
    c4.metric("Best ROC AUC", f"{best['Test ROC AUC']:.3f}")

    st.subheader("The data and the question")
    st.markdown(
        f"""We used a dataset of about 100,000 patient records. Each record describes one person:
        their age and background, body measurements such as height, weight and waist size, routine
        blood test results, blood pressure, family history, other health conditions and lifestyle
        habits like exercise, diet, sleep and smoking. The question we asked is simple:
        **based on this information, does this person have diabetes?** About
        {meta['prevalence']:.0%} of the patients in the data do, roughly one in four."""
    )

    st.subheader("Why it matters")
    st.markdown(
        """Diabetes is one of the most common long-term illnesses in the world, and many people
        have it for years without knowing. Left untreated it damages the eyes, kidneys, nerves and
        heart. Diagnosing it early makes these complications far less likely. A tool that uses
        information already collected at a normal checkup to flag people at higher risk could
        help doctors decide who should get a confirmatory test first."""
    )

    st.subheader("Our approach")
    st.markdown(
        """First we removed any information that would give the answer away. That includes diabetes
        medication, complications of diabetes and ready-made "risk scores" that were likely computed
        from the diagnosis. A model that uses them looks impressive but is useless for screening someone
        new. We kept 54 pieces of information a doctor would have **before** a diagnosis. We then
        trained four different types of prediction models, tuned each one, and tested them on
        20% of the patients that the models had never seen."""
    )

    st.subheader("What we found")
    st.markdown(
        f"""The best model, **{meta['best_model']}**, correctly ranks a randomly chosen patient with
        diabetes above a randomly chosen patient without it about **{best['Test ROC AUC']:.0%}** of the
        time. A simple Logistic Regression model performed almost exactly as well, so the patterns are
        fairly straightforward. The strongest warning signs were **{top4[0]}, {top4[1]}, {top4[2]}
        and {top4[3]}**, all well-known risk factors. The models are cautious: when they flag someone,
        they are right about {best['Precision']:.0%} of the time, but they catch only about
        {best['Recall']:.0%} of people with diabetes. A real screening tool would lower its alert threshold
        to catch more cases, accepting more false alarms."""
    )

    st.info(
        "This is a student project on one dataset. It is not a medical tool and has not been "
        "validated on real clinical populations.",
        icon=":material/info:",
    )

with tab2:
    st.header("Descriptive analytics")
    st.caption(f"Charts use a random sample of {len(sample):,} patients from the full dataset.")

    COLORS = alt.Scale(domain=["No diabetes", "Diabetes"], range=["#4C78A8", "#E45756"])
    s = sample.assign(status=sample["target"].map({0: "No diabetes", 1: "Diabetes"}))

    # 1. Class balance
    st.subheader("1. How many patients have diabetes?")
    balance = s["status"].value_counts().rename_axis("status").reset_index(name="patients")
    balance["share"] = balance["patients"] / balance["patients"].sum()
    chart = alt.Chart(balance).mark_bar().encode(
        x=alt.X("patients:Q", title="Patients"),
        y=alt.Y("status:N", title=None, sort="-x"),
        color=alt.Color("status:N", scale=COLORS, legend=None),
        tooltip=["status", "patients", alt.Tooltip("share:Q", format=".0%")],
    ).properties(height=140)
    st.altair_chart(chart, alt="About 28% of patients have diabetes and 72% do not")
    st.markdown(
        f"""About **{meta['prevalence']:.0%}** of patients have diabetes, so the two groups are unequal in size.
        A model that always guessed "no diabetes" would already be right about
        {1 - meta['prevalence']:.0%} of the time. That is why we judge models with ROC AUC,
        precision and recall, not accuracy alone."""
    )

    # 2. Distribution explorer
    st.subheader("2. How do key measurements differ?")
    FEATURE_NOTES = {
        "fasting_glucose_mg_dl": ("Fasting glucose (mg/dL)", "fasting glucose",
            "Blood sugar after fasting is the measurement most closely linked to diabetes, which is expected because it is part of how diabetes is diagnosed."),
        "bmi": ("BMI", "BMI",
            "Excess body weight makes the body less sensitive to insulin, one of the main drivers of type 2 diabetes."),
        "age": ("Age (years)", "age",
            "Risk rises with age as the body becomes less efficient at controlling blood sugar."),
        "hba1c_percent": ("HbA1c (%)", "HbA1c",
            "HbA1c reflects average blood sugar over the past three months. In this dataset the gap between groups is smaller than you would expect clinically."),
        "systolic_bp": ("Systolic blood pressure (mmHg)", "systolic blood pressure",
            "High blood pressure and diabetes often occur together and share causes such as excess weight and inactivity."),
        "hdl_mg_dl": ("HDL cholesterol (mg/dL)", "HDL cholesterol",
            "HDL is the 'good' cholesterol. Lower levels are common in people with insulin resistance, which is why this is the one measurement that is lower in the diabetes group."),
    }
    feature = st.selectbox("Measurement", list(FEATURE_NOTES), format_func=lambda c: FEATURE_NOTES[c][0])
    label, short, note = FEATURE_NOTES[feature]

    lo, hi = meta["ranges"][feature]
    data = s[["status", feature]].dropna()
    data = data[data[feature].between(lo, hi)]
    bins = pd.cut(data[feature], 40)
    hist = (data.groupby([bins, "status"], observed=False).size()
            .groupby(level="status").transform(lambda x: x / x.sum())
            .rename("share").reset_index())
    hist["value"] = hist[feature].apply(lambda b: b.mid).astype(float)
    chart = alt.Chart(hist).mark_area(opacity=0.45, interpolate="step").encode(
        x=alt.X("value:Q", title=label),
        y=alt.Y("share:Q", title="Share of group", axis=alt.Axis(format="%"), stack=None),
        color=alt.Color("status:N", scale=COLORS, title=None),
        tooltip=[alt.Tooltip("value:Q", title=label, format=".1f"), "status",
                 alt.Tooltip("share:Q", format=".1%")],
    ).properties(height=300)
    st.altair_chart(chart, alt=f"Distribution of {label} for patients with and without diabetes")

    med = data.groupby("status")[feature].median()
    st.markdown(
        f"""Patients with diabetes have a median {short} of **{med['Diabetes']:.1f}**, compared with
        **{med['No diabetes']:.1f}** for patients without it. {note} The two shapes overlap heavily, so no single measurement can separate the groups on its own."""
    )

    # 3. Age x family history
    st.subheader("3. Age and family history")
    bands = pd.cut(s["age"], [17, 30, 40, 50, 60, 70, 90],
                   labels=["18–30", "31–40", "41–50", "51–60", "61–70", "71–90"])
    prev = (s.assign(age_band=bands).dropna(subset=["age_band"])
            .groupby(["age_band", "family_history_diabetes"], observed=True)["target"].mean()
            .rename("rate").reset_index())
    chart = alt.Chart(prev).mark_bar().encode(
        x=alt.X("age_band:N", title="Age band"),
        xOffset="family_history_diabetes:N",
        y=alt.Y("rate:Q", title="Share with diabetes", axis=alt.Axis(format="%")),
        color=alt.Color("family_history_diabetes:N", title="Family history",
                        scale=alt.Scale(domain=["No", "Yes"], range=["#9DB4CF", "#E45756"])),
        tooltip=["age_band", "family_history_diabetes", alt.Tooltip("rate:Q", format=".0%")],
    ).properties(height=320)
    st.altair_chart(chart, alt="Diabetes rate rises with age and is higher with a family history in every age band")
    young_no = prev.query("age_band == '18–30' and family_history_diabetes == 'No'")["rate"].iloc[0]
    old_yes = prev.query("age_band == '71–90' and family_history_diabetes == 'Yes'")["rate"].iloc[0]
    st.markdown(
        f"""The diabetes rate climbs steadily with age, and in every age band people with a family history of
        diabetes have a higher rate than those without. The two effects stack: about **{young_no:.0%}** of
        18–30 year-olds with no family history have diabetes, compared with about **{old_yes:.0%}** of people
        over 70 with a family history. Both are easy to ask about at a checkup."""
    )

    # 4. Health conditions and lifestyle
    st.subheader("4. Health conditions and lifestyle")
    GROUP_NOTES = {
        "cardiovascular_disease": ("Cardiovascular disease",
            "Heart disease and diabetes share many causes, so having one is a strong sign to check for the other."),
        "metabolic_syndrome": ("Metabolic syndrome",
            "Metabolic syndrome is a cluster of risk factors (waist size, blood pressure, blood fats, blood sugar) that often comes before type 2 diabetes."),
        "hypertension": ("High blood pressure",
            "High blood pressure is far more common in people with diabetes, which is why doctors screen for both together."),
        "physical_activity_level": ("Physical activity level",
            "More active people have lower rates of diabetes, because exercise helps muscles use blood sugar. Sedentary patients have the highest rate."),
    }
    group = st.segmented_control("Compare by", list(GROUP_NOTES), default="cardiovascular_disease",
                                 format_func=lambda c: GROUP_NOTES[c][0]) or "cardiovascular_disease"
    order = (["Sedentary", "Lightly Active", "Moderately Active", "Very Active", "Extremely Active"]
             if group == "physical_activity_level" else ["No", "Yes"])
    rates = s.groupby(group)["target"].agg(rate="mean", patients="size").reset_index()
    chart = alt.Chart(rates).mark_bar(color="#E45756").encode(
        x=alt.X(f"{group}:N", title=GROUP_NOTES[group][0], sort=order, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("rate:Q", title="Share with diabetes", axis=alt.Axis(format="%")),
        tooltip=[group, alt.Tooltip("rate:Q", format=".0%"), "patients"],
    ).properties(height=280)
    rule = alt.Chart(pd.DataFrame({"y": [meta["prevalence"]]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
    st.altair_chart(chart + rule, alt=f"Diabetes rate by {GROUP_NOTES[group][0].lower()}")
    hi_row, lo_row = rates.loc[rates["rate"].idxmax()], rates.loc[rates["rate"].idxmin()]
    st.markdown(
        f"""The diabetes rate ranges from **{lo_row['rate']:.0%}** ({lo_row[group]}) to **{hi_row['rate']:.0%}**
        ({hi_row[group]}); the dashed line marks the overall average of {meta['prevalence']:.0%}.
        {GROUP_NOTES[group][1]}"""
    )

    # 5. Correlations
    st.subheader("5. Which measurements move with diabetes?")
    corr = (s[meta["numeric"]].corrwith(s["target"]).dropna().rename("correlation")
            .rename_axis("feature").reset_index())
    corr = corr.reindex(corr["correlation"].abs().sort_values(ascending=False).index).head(12)
    corr["direction"] = np.where(corr["correlation"] > 0, "Higher with diabetes", "Lower with diabetes")
    chart = alt.Chart(corr).mark_bar().encode(
        x=alt.X("correlation:Q", title="Correlation with diabetes"),
        y=alt.Y("feature:N", sort="-x", title=None),
        color=alt.Color("direction:N", title=None,
                        scale=alt.Scale(domain=["Higher with diabetes", "Lower with diabetes"],
                                        range=["#E45756", "#4C78A8"])),
        tooltip=["feature", alt.Tooltip("correlation:Q", format=".2f")],
    ).properties(height=360)
    st.altair_chart(chart, alt="Insulin resistance, fasting glucose and BMI correlate most with diabetes")
    st.markdown(
        """Insulin resistance, fasting and two-hour glucose, BMI and blood pressure have the strongest positive
        link with diabetes, while HDL cholesterol, kidney function (eGFR) and diet quality are higher in people
        without it. Even the strongest correlation is only about 0.4, which confirms that diabetes is best
        predicted by combining many moderate signals rather than relying on one test."""
    )

with tab3:
    st.header("Model performance")
    st.markdown(
        f"""Four models were tuned with 3-fold cross-validation on the training set
        ({meta['n_train']:,} patients) and then scored once on a held-out test set
        ({meta['n_test']:,} patients) that none of them saw during training."""
    )

    results = pd.DataFrame(meta["results"])
    model_order = results["Model"].tolist()

    # 1. Comparison table
    st.subheader("Comparison table")
    st.dataframe(
        results,
        hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.3f")
                       for c in results.columns if c != "Model"},
        alt="Test-set metrics for the four models",
    )
    st.markdown(
        """**Gradient Boosting** and **Logistic Regression** are effectively tied for the best ROC AUC,
        with Random Forest close behind and the single Decision Tree clearly weakest.
        Cross-validation and test scores are almost identical for every model, which shows the
        models are not overfitting: they perform as well on new patients as on the data they learned from."""
    )
    with st.expander("What do these metrics mean?", icon=":material/help:"):
        st.markdown(
            """- **ROC AUC**: the chance the model ranks a random diabetic patient above a random healthy one (0.5 = coin flip, 1 = perfect).
- **PR AUC**: how well the model finds diabetic patients without raising many false alarms; useful when classes are imbalanced.
- **Accuracy**: share of all predictions that were correct.
- **Precision**: of the patients flagged as diabetic, the share that really are.
- **Recall**: of the patients who really are diabetic, the share the model caught.
- **F1**: a single score balancing precision and recall.

Accuracy, precision, recall and F1 use a 0.5 probability threshold."""
        )

    # 2. Comparison chart
    st.subheader("Comparison chart")
    metric_cols = ["Test ROC AUC", "PR AUC", "Accuracy", "Precision", "Recall", "F1"]
    long = results.melt(id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score")
    chart = alt.Chart(long).mark_bar().encode(
        x=alt.X("Metric:N", sort=metric_cols, title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Model:N", sort=model_order),
        y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Model:N", sort=model_order, legend=alt.Legend(orient="bottom")),
        tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".3f")],
    ).properties(height=340)
    st.altair_chart(chart, alt="Metric comparison across the four models; recall is the weakest metric for all of them")
    st.markdown(
        """All four models have high precision (about 0.75–0.82) but much lower recall (about 0.48–0.54).
        At the default 0.5 threshold they are cautious: when they flag someone they are usually right,
        but they miss roughly half of the people who have diabetes. A screening tool would lower the threshold
        to raise recall, accepting more false alarms."""
    )

    # 3. ROC curves
    st.subheader("ROC curves")
    roc = pd.concat(
        [pd.DataFrame({"Model": name, "False positive rate": r["fpr"], "True positive rate": r["tpr"]})
         for name, r in meta["roc"].items()],
        ignore_index=True,
    )
    auc = results.set_index("Model")["Test ROC AUC"]
    roc["Model"] = roc["Model"].map(lambda m: f"{m} (AUC {auc[m]:.3f})")
    lines = alt.Chart(roc).mark_line().encode(
        x=alt.X("False positive rate:Q", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("True positive rate:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Model:N", legend=alt.Legend(orient="bottom-right", title=None)),
    )
    diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
        strokeDash=[4, 4], color="grey").encode(x="x:Q", y="y:Q")
    st.altair_chart((lines + diagonal).properties(height=420),
                    alt="ROC curves on the test set; all models well above the random-guess diagonal")
    st.markdown(
        """Each curve shows the trade-off between catching more diabetic patients (moving up) and raising
        more false alarms (moving right) as the decision threshold changes. Every model bends well above
        the dashed random-guess line; the three ensemble and linear models almost overlap, while the
        Decision Tree sits slightly lower, matching its lower AUC."""
    )

    # 4. Best hyperparameters
    st.subheader("Best hyperparameters")
    PARAM_MEANING = {
        "C": "Inverse regularisation strength; small values keep the model simple",
        "max_depth": "Maximum number of yes/no questions from root to leaf",
        "min_samples_leaf": "Minimum patients in each final group (stops memorising individuals)",
        "max_features": "Features each split may consider (adds variety between trees)",
        "learning_rate": "How much each new tree corrects the previous ones",
        "max_iter": "Number of boosting trees",
    }
    params = pd.DataFrame(
        [{"Model": m, "Hyperparameter": k,
          "Best value": f"{v:.4g}" if isinstance(v, float) else str(v),
          "What it controls": PARAM_MEANING.get(k, "")}
         for m in model_order for k, v in meta["best_params"][m].items()]
    )
    st.dataframe(params, hide_index=True, alt="Best hyperparameters found for each model")
    st.markdown(
        """Each model's settings were chosen by trying 10 random combinations and keeping the one with the
        highest cross-validated ROC AUC. Logistic Regression chose very strong regularisation and the Decision
        Tree chose a shallow 5-level structure, both signs that simple patterns are enough here. Gradient Boosting
        pairs fairly deep trees with a slow learning rate, so each tree makes only a small correction."""
    )

    # 5. Feature importance
    st.subheader(f"What drives the {meta['best_model']} model?")
    top = importance.head(15)
    chart = alt.Chart(top).mark_bar(color="#4C78A8").encode(
        x=alt.X("importance:Q", title="Drop in ROC AUC when the feature is shuffled"),
        y=alt.Y("feature:N", sort="-x", title=None),
        tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")],
    ).properties(height=400)
    st.altair_chart(chart, alt="Age, fasting glucose, family history and BMI are the most important features")
    st.markdown(
        """Permutation importance measures how much the model's ROC AUC drops when one feature is randomly
        shuffled. Age, fasting glucose, family history and BMI matter far more than anything else, and they
        are the same factors that stood out in the descriptive charts and in clinical guidelines."""
    )

with tab4:
    st.header("Interactive prediction")
    st.markdown(
        """Pick a model and set the key patient details below. Every other feature (54 in total) is held
        at its typical value from the training data: the median for numbers, the most common answer for
        yes/no and category questions. The prediction updates as soon as you change anything."""
    )

    model_name = st.segmented_control(
        "Model", list(models), default=meta["best_model"], key="model_choice"
    ) or meta["best_model"]

    defaults, ranges = meta["defaults"], meta["ranges"]

    def num_slider(col, label, step, fmt):
        lo, hi = ranges[col]
        return st.slider(label, float(lo), float(hi), float(defaults[col]), step=step, format=fmt, key=col)

    def yes_no(col, label):
        return "Yes" if st.toggle(label, value=defaults[col] == "Yes", key=col) else "No"

    with st.container(border=True):
        st.markdown("**Patient details**")
        left, right = st.columns(2)
        with left:
            age = num_slider("age", "Age (years)", 1.0, "%.0f")
            bmi = num_slider("bmi", "BMI", 0.1, "%.1f")
            glucose = num_slider("fasting_glucose_mg_dl", "Fasting glucose (mg/dL)", 0.5, "%.1f")
            hba1c = num_slider("hba1c_percent", "HbA1c (%)", 0.05, "%.2f")
            sbp = num_slider("systolic_bp", "Systolic blood pressure (mmHg)", 1.0, "%.0f")
        with right:
            fam = yes_no("family_history_diabetes", "Family history of diabetes")
            cvd = yes_no("cardiovascular_disease", "Cardiovascular disease")
            mets = yes_no("metabolic_syndrome", "Metabolic syndrome")
            htn = yes_no("hypertension", "High blood pressure diagnosis")

    patient = dict(defaults)
    patient.update({
        "age": age, "bmi": bmi, "fasting_glucose_mg_dl": glucose, "hba1c_percent": hba1c,
        "systolic_bp": sbp, "family_history_diabetes": fam, "cardiovascular_disease": cvd,
        "metabolic_syndrome": mets, "hypertension": htn,
    })
    X_new = pd.DataFrame([patient])[meta["numeric"] + meta["categorical"]]
    X_base = pd.DataFrame([defaults])[meta["numeric"] + meta["categorical"]]

    risk = float(models[model_name].predict_proba(X_new)[0, 1])
    base = float(models[model_name].predict_proba(X_base)[0, 1])

    if risk >= 0.5:
        band, show = "High", st.error
    elif risk >= 0.25:
        band, show = "Moderate", st.warning
    else:
        band, show = "Low", st.success

    st.subheader("Prediction")
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted probability of diabetes", f"{risk:.1%}",
              delta=f"{(risk - base) * 100:+.1f} pts vs typical patient", delta_color="inverse")
    m2.metric("Risk band", band)
    m3.metric("Model's decision (0.5 threshold)", "Diabetes" if risk >= 0.5 else "No diabetes")
    st.progress(risk)
    show(
        f"{model_name} estimates a **{risk:.0%}** chance that a patient with these details has diabetes, "
        f"compared with {base:.0%} for a typical patient.",
        title=f"{band} risk",
    )

    st.subheader("What do the other models say?")
    others = pd.DataFrame(
        [{"Model": n, "Probability": float(m.predict_proba(X_new)[0, 1])} for n, m in models.items()]
    )
    chart = alt.Chart(others).mark_bar().encode(
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("Model:N", title=None, sort=list(models)),
        color=alt.condition(alt.datum.Model == model_name, alt.value("#E45756"), alt.value("#9DB4CF")),
        tooltip=["Model", alt.Tooltip("Probability:Q", format=".1%")],
    ).properties(height=180)
    threshold = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
    st.altair_chart(chart + threshold, alt="Predicted probability of diabetes from each of the four models")
    st.caption(
        "The selected model is highlighted; the dashed line is the 0.5 decision threshold. "
        "When the models broadly agree, the prediction is more trustworthy."
    )

    st.info(
        "For learning purposes only. This is not a medical diagnosis; anyone worried about diabetes "
        "should speak to a doctor.",
        icon=":material/info:",
    )