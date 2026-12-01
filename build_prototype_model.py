import json
import os
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier


FEATURES = [
    "Usia",
    "Domisili",
    "IMT",
    "Screen_Time",
    "Durasi_Tidur",
    "OSDI_13",
]


def generate_simulated_dataset(csv_path, n_samples=240, seed=42):
    """
    Membuat dataset simulasi klinis Dry Eye Disease (DED) berbasis literatur
    epidemiologi TFOS DEWS II untuk keperluan prototipe awal.
    """
    rng = np.random.default_rng(seed)

    usia = np.round(rng.uniform(18, 72, size=n_samples), 0)
    domisili = rng.binomial(1, 0.60, size=n_samples)  # 1 = Perkotaan, 0 = Non-Perkotaan
    imt = np.round(np.clip(rng.normal(23.5, 4.1, size=n_samples), 16.0, 36.5), 1)
    screen_time = np.round(np.clip(rng.normal(6.5, 3.2, size=n_samples), 1.0, 15.0), 1)
    durasi_tidur = np.round(np.clip(rng.normal(6.6, 1.35, size=n_samples), 3.5, 9.5), 1)

    # Skor laten kecenderungan gejala permukaan okular untuk simulasi OSDI >= 13
    osdi_latent = (
        -1.65
        + 0.028 * (usia - 35.0)
        + 0.65 * domisili
        + 0.28 * (screen_time - 5.5)
        - 0.48 * (durasi_tidur - 6.8)
        + 0.06 * np.maximum(0.0, imt - 25.0)
        + rng.normal(0.0, 0.75, size=n_samples)
    )
    prob_osdi13 = 1.0 / (1.0 + np.exp(-osdi_latent))
    osdi_13 = rng.binomial(1, prob_osdi13)

    # Skor risiko komposit Dry Eye Disease (gejala OSDI + faktor risiko gaya hidup & demografi)
    bmi_penalty = np.where(
        imt >= 25.0,
        0.11 * (imt - 24.5),
        np.where(imt < 18.5, 0.22 * (18.5 - imt), 0.0),
    )
    ded_score = (
        -1.85
        + 2.85 * osdi_13
        + 0.34 * (screen_time - 5.5)
        - 0.62 * (durasi_tidur - 6.8)
        + 0.038 * (usia - 36.0)
        + 0.72 * domisili
        + bmi_penalty
        + rng.normal(0.0, 0.65, size=n_samples)
    )
    target = (ded_score >= 0.0).astype(int)

    df = pd.DataFrame({
        "Usia": usia.astype(int),
        "Domisili": domisili.astype(int),
        "IMT": imt,
        "Screen_Time": screen_time,
        "Durasi_Tidur": durasi_tidur,
        "OSDI_13": osdi_13.astype(int),
        "Target_Dry_Eye": target.astype(int),
    })

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def export_tree(tree):
    t = tree.tree_
    nodes = []
    for i in range(t.node_count):
        if t.children_left[i] == -1:
            counts = t.value[i][0]
            probs = (counts / counts.sum()).tolist()
            nodes.append({"l": 1, "p": [round(float(x), 5) for x in probs]})
        else:
            nodes.append({
                "l": 0,
                "f": int(t.feature[i]),
                "t": round(float(t.threshold[i]), 5),
                "left": int(t.children_left[i]),
                "right": int(t.children_right[i]),
            })
    return nodes


def export_svm_pipeline(pipe, X_ref):
    scaler = pipe.named_steps["scaler"]
    svc = pipe.named_steps["clf"]
    decs = pipe.decision_function(X_ref)
    p1s = np.clip(pipe.predict_proba(X_ref)[:, 1], 1e-12, 1 - 1e-12)
    slope, intercept_platt = np.polyfit(decs, logit(p1s), 1)
    return {
        "mean": [round(float(x), 8) for x in scaler.mean_],
        "scale": [round(float(x), 8) for x in scaler.scale_],
        "gamma": round(float(svc._gamma), 8),
        "support_vectors": [[round(float(v), 8) for v in row] for row in svc.support_vectors_],
        "dual_coef": [round(float(x), 8) for x in svc.dual_coef_[0]],
        "intercept": round(float(svc.intercept_[0]), 8),
        "platt_slope": round(float(slope), 8),
        "platt_intercept": round(float(intercept_platt), 8),
    }


def js_svm_predict_proba_pos(svm_dict, x_raw):
    x_s = [(x_raw[j] - svm_dict["mean"][j]) / svm_dict["scale"][j] for j in range(len(x_raw))]
    dec = svm_dict["intercept"]
    gamma = svm_dict["gamma"]
    for sv, coef in zip(svm_dict["support_vectors"], svm_dict["dual_coef"]):
        sq_dist = sum((sv[j] - x_s[j]) ** 2 for j in range(len(x_s)))
        dec += coef * np.exp(-gamma * sq_dist)
    z = svm_dict["platt_slope"] * dec + svm_dict["platt_intercept"]
    p1 = 1.0 / (1.0 + np.exp(-z))
    return float(dec), float(p1)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "data", "simulated_dry_eye.csv")

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = generate_simulated_dataset(csv_path)

    X = df[FEATURES].astype(float).values
    y = df["Target_Dry_Eye"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(C=1.8, gamma="scale", kernel="rbf", probability=True, random_state=42)),
    ])
    et_clf = ExtraTreesClassifier(n_estimators=80, max_depth=5, min_samples_leaf=2, random_state=42)
    rf_clf = RandomForestClassifier(n_estimators=80, max_depth=4, min_samples_leaf=2, random_state=42)

    svm_pipe.fit(X_train, y_train)
    et_clf.fit(X_train, y_train)
    rf_clf.fit(X_train, y_train)

    svm_export = export_svm_pipeline(svm_pipe, X)

    max_dec_err = 0.0
    max_prob_err = 0.0
    for i in range(len(X)):
        sk_dec = float(svm_pipe.decision_function(X[i:i + 1])[0])
        sk_p1 = float(svm_pipe.predict_proba(X[i:i + 1])[0, 1])
        js_dec, js_p1 = js_svm_predict_proba_pos(svm_export, X[i])
        max_dec_err = max(max_dec_err, abs(sk_dec - js_dec))
        max_prob_err = max(max_prob_err, abs(sk_p1 - js_p1))

    svm_acc = round(float(svm_pipe.score(X_test, y_test) * 100), 2)
    et_acc = round(float(et_clf.score(X_test, y_test) * 100), 2)
    rf_acc = round(float(rf_clf.score(X_test, y_test) * 100), 2)

    print(
        f"Verification JS vs Scikit-Learn SVM across N={len(X)} -> "
        f"Max Decision Diff: {max_dec_err:.2e} | Max Prob Diff: {max_prob_err:.2e}"
    )
    print(f"Simulation Test Accuracy -> SVM: {svm_acc}% | ExtraTrees: {et_acc}% | RandomForest: {rf_acc}%")
    assert max_dec_err < 1e-5 and max_prob_err < 1e-2, "Mismatch between JS SVM formula and scikit-learn!"

    bundle = {
        "is_simulation": True,
        "model_name": "Simulasi Ensemble Klinis Dry Eye (SVM RBF + Extra Trees + Random Forest)",
        "features": FEATURES,
        "cohort_stats": {
            "n_samples": int(len(df)),
            "positive_rate_pct": round(float(y.mean() * 100), 1),
            "screen_median": round(float(df["Screen_Time"].median()), 1),
            "sleep_median": round(float(df["Durasi_Tidur"].median()), 1),
            "imt_median": round(float(df["IMT"].median()), 1),
        },
        "sim_metrics": {
            "svm_test_acc_pct": svm_acc,
            "et_test_acc_pct": et_acc,
            "rf_test_acc_pct": rf_acc,
        },
        "svm_rbf": svm_export,
        "et_trees": [export_tree(est) for est in et_clf.estimators_],
        "rf_trees": [export_tree(est) for est in rf_clf.estimators_],
    }

    model_json_str = json.dumps(bundle, separators=(",", ":"))
    js_path = os.path.join(base_dir, "model_bundle.js")
    with open(js_path, "w", encoding="utf-8") as f:
        f.write("window.DED_MODEL = ")
        f.write(model_json_str)
        f.write(";\n")

    html_path = os.path.join(base_dir, "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        start_marker = "<!-- DED_MODEL_INLINE_START -->"
        end_marker = "<!-- DED_MODEL_INLINE_END -->"
        if start_marker in html_content and end_marker in html_content:
            before = html_content.split(start_marker)[0]
            after = html_content.split(end_marker)[1]
            inline_block = (
                f"{start_marker}\n"
                f"  <script>window.DED_MODEL = {model_json_str};</script>\n"
                f"  {end_marker}"
            )
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(before + inline_block + after)
            print(f"Embedded model into {html_path} ({os.path.getsize(html_path)/1024:.1f} KB standalone)")

    print(f"Exported {js_path} ({os.path.getsize(js_path)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
