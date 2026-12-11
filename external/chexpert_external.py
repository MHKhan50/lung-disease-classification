"""External validation of the ChestX-ray14 DenseNet121 (calibrated) model on CheXpert.

The model is used exactly as released (ONNX, NIH-fitted Platt parameters); nothing is retrained.
Seven findings exist in both label sets. On CheXpert:
  1. discrimination: AUROC per finding with 95% bootstrap intervals, next to the NIH test AUROC;
  2. calibration: expected calibration error with the NIH Platt parameters, then after refitting
     Platt on 20% of CheXpert patients (scored on the other 80%);
  3. subgroups: sex, age band and AP/PA view.
One frontal image per patient from the CheXpert training split ("report labels", uncertain = left
out for that finding), plus every frontal image of the validation split (radiologist labels).
"""
from __future__ import annotations

import argparse
import glob
import sys
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# NIH label -> CheXpert column
COMMON = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Effusion": "Pleural Effusion",
          "Pneumonia": "Pneumonia", "Pneumothorax": "Pneumothorax", "Consolidation": "Consolidation",
          "Edema": "Edema"}
NIH_TEST_AUROC = {"Atelectasis": 0.759, "Cardiomegaly": 0.8739, "Effusion": 0.8215, "Pneumonia": 0.7034,
                  "Pneumothorax": 0.8574, "Consolidation": 0.7328, "Edema": 0.8348}   # densenet121 seed 2
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(path: str) -> np.ndarray:
    g = np.asarray(Image.open(path).convert("L").resize((224, 224), Image.BILINEAR), np.float32) / 255
    return ((np.stack([g] * 3) - MEAN[:, None, None]) / STD[:, None, None])[None].astype(np.float32)


def _is_chexpert(top: str) -> bool:
    return bool(glob.glob(f"{top}/train.csv") or glob.glob(f"{top}/*/train.csv"))


def input_roots(root: str = "/kaggle/input", max_depth: int = 5) -> list[str]:
    """Folders that hold an input's content: walk down through folders that contain only a few subfolders
    (e.g. /kaggle/input/datasets/<owner>/<name>) and stop at the first folder with files or many entries."""
    out, todo = [], [(root, 0)]
    while todo:
        d, depth = todo.pop()
        entries = sorted(glob.glob(f"{d}/*"))
        if d != root and (depth >= max_depth or len(entries) > 50 or any(os.path.isfile(e) for e in entries)):
            out.append(d)
        else:
            todo += [(e, depth + 1) for e in entries if os.path.isdir(e)]
    return sorted(out)


def show_inputs(root: str = "/kaggle/input") -> None:
    """Print what is mounted (CheXpert's image folders are not listed)."""
    for top in input_roots(root):
        print("input:", top, "(CheXpert)" if _is_chexpert(top) else "", flush=True)
        if not _is_chexpert(top):
            for f in sorted(glob.glob(f"{top}/**/*", recursive=True))[:40]:
                print("   ", f, flush=True)


def find_file(name: str, root: str = "/kaggle/input") -> str | None:
    """Find a file by name. CheXpert (~200,000 images) is only searched two levels deep for its CSVs; every other
    input is searched fully. A recursive search over CheXpert's images on Kaggle's mounted input takes hours."""
    for top in input_roots(root):
        if _is_chexpert(top):
            hits = glob.glob(f"{top}/{name}") + glob.glob(f"{top}/*/{name}")
        else:
            hits = glob.glob(f"{top}/**/{name}", recursive=True)
        if hits:
            return sorted(hits)[0]
    return None


def load_cohort(csv_dir: str, per_patient: int = 1, seed: int = 0, max_patients: int | None = None) -> pd.DataFrame:
    """Frontal images: one per patient from train, all from valid. Labels: 1, 0, NaN (uncertain).
    csv_dir holds train.csv and valid.csv; image paths in the CSVs start with 'CheXpert-v1.0-small/', which is
    dropped so the files are found whether or not the dataset keeps that folder level."""
    frames = []
    for split in ("train", "valid"):
        df = pd.read_csv(os.path.join(csv_dir, f"{split}.csv"))
        df = df[df["Frontal/Lateral"] == "Frontal"].copy()
        df["patient"] = df.Path.str.extract(r"(patient\d+)")[0]
        df["split"] = split
        if split == "train":
            df = df.sample(frac=1.0, random_state=seed).groupby("patient").head(per_patient)
            if max_patients:
                keep = pd.Series(df.patient.unique()).sample(min(max_patients, df.patient.nunique()), random_state=seed)
                df = df[df.patient.isin(keep)]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for nih, cx in COMMON.items():
        y = df[cx]
        df[f"y_{nih}"] = np.where(y == 1, 1.0, np.where(y == -1, np.nan, 0.0))   # blank = not mentioned = 0
    df["age_band"] = pd.cut(df.Age, [0, 39, 59, 120], labels=["<40", "40-59", "60+"])
    df["view"] = df["AP/PA"].fillna("unknown")
    df["file"] = df.Path.map(lambda p: os.path.join(csv_dir, p.split("/", 1)[1] if p.startswith("CheXpert") else p))
    return df


def score(df: pd.DataFrame, sess, labels: list[str], log_every: int = 2000) -> np.ndarray:
    out = np.zeros((len(df), len(labels)), np.float32)
    for i, f in enumerate(df.file):
        out[i] = sess.run(["probs"], {"image": preprocess(f)})[0][0]
        if (i + 1) % log_every == 0:
            print(f"  scored {i + 1}/{len(df)}", flush=True)
    return out


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def platt(raw: np.ndarray, params: list[dict]) -> np.ndarray:
    return np.stack([1 / (1 + np.exp(-(c["a"] * logit(raw[:, k]) + c["b"]))) for k, c in enumerate(params)], 1)


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def auroc_ci(y, p, rng, n_boot=1000):
    ok = ~np.isnan(y)
    y, p = y[ok], p[ok]
    if y.sum() < 5 or y.sum() == len(y):
        return {"auroc": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": int(len(y)), "positives": int(y.sum())}
    b = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            b.append(roc_auc_score(y[i], p[i]))
    return {"auroc": float(roc_auc_score(y, p)), "lo": float(np.quantile(b, .025)), "hi": float(np.quantile(b, .975)),
            "n": int(len(y)), "positives": int(y.sum())}


def analyse(df: pd.DataFrame, cal: np.ndarray, raw: np.ndarray, seed: int = 0, n_boot: int = 1000) -> dict:
    rng = np.random.default_rng(seed)
    labels = list(COMMON)
    res = {"n_images": int(len(df)), "n_train_patients": int((df.split == "train").sum()),
           "n_valid": int((df.split == "valid").sum()), "per_label": {}, "subgroups": {}}
    tr = (df.split == "train").to_numpy()
    patients = df.patient[tr].unique()
    fit_p = set(np.random.default_rng(seed).choice(patients, int(0.2 * len(patients)), replace=False))
    fit = tr & df.patient.isin(fit_p).to_numpy()
    held = tr & ~fit
    for k, lab in enumerate(labels):
        y = df[f"y_{lab}"].to_numpy()
        r = {"nih_test_auroc": NIH_TEST_AUROC[lab],
             "chexpert_train": auroc_ci(y[tr], cal[tr, k], rng, n_boot),
             "chexpert_valid_radiologist": auroc_ci(y[~tr], cal[~tr, k], rng, n_boot)}
        ok = held & ~np.isnan(y)
        r["prevalence_heldout"] = float(y[ok].mean())
        r["mean_predicted_nih_platt"] = float(cal[ok, k].mean())
        r["ece_nih_platt"] = ece(y[ok], cal[ok, k])
        fo = fit & ~np.isnan(y)
        lr = LogisticRegression(C=1e6).fit(logit(raw[fo, k])[:, None], y[fo])
        local = lr.predict_proba(logit(raw[ok, k])[:, None])[:, 1]
        r["ece_local_platt"] = ece(y[ok], local)
        r["mean_predicted_local_platt"] = float(local.mean())
        res["per_label"][lab] = r
    for col in ("Sex", "age_band", "view"):
        for g in df.loc[tr, col].dropna().unique():
            m = tr & (df[col] == g).to_numpy()
            if m.sum() < 500:
                continue
            a = [auroc_ci(df[f"y_{lab}"].to_numpy()[m], cal[m, k], rng, 200)["auroc"] for k, lab in enumerate(labels)]
            res["subgroups"][f"{col}={g}"] = {"n": int(m.sum()), "mean_auroc": float(np.nanmean(a)),
                                              "per_label": dict(zip(labels, a))}
    res["mean_auroc_chexpert_train"] = float(np.nanmean([res["per_label"][l]["chexpert_train"]["auroc"] for l in labels]))
    res["mean_auroc_nih_test"] = float(np.mean(list(NIH_TEST_AUROC.values())))
    return res


def figures(res: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labs = list(res["per_label"])
    x = np.arange(len(labs))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    nih = [res["per_label"][l]["nih_test_auroc"] for l in labs]
    cx = [res["per_label"][l]["chexpert_train"]["auroc"] for l in labs]
    lo = [res["per_label"][l]["chexpert_train"]["lo"] for l in labs]
    hi = [res["per_label"][l]["chexpert_train"]["hi"] for l in labs]
    ax[0].bar(x - 0.2, nih, 0.4, color="#1F5FAD", label="NIH test (internal)")
    ax[0].bar(x + 0.2, cx, 0.4, color="#C8312B", label="CheXpert (external)",
              yerr=[np.subtract(cx, lo), np.subtract(hi, cx)], capsize=3)
    ax[0].set_xticks(x, labs, rotation=30, ha="right"); ax[0].set_ylim(0.5, 1); ax[0].set_ylabel("AUROC")
    ax[0].legend(frameon=False, fontsize=9); ax[0].set_title("Discrimination")
    e1 = [res["per_label"][l]["ece_nih_platt"] for l in labs]
    e2 = [res["per_label"][l]["ece_local_platt"] for l in labs]
    ax[1].bar(x - 0.2, e1, 0.4, color="#E8B500", label="NIH calibration")
    ax[1].bar(x + 0.2, e2, 0.4, color="#7BC86C", label="Refitted on 20% of CheXpert")
    ax[1].set_xticks(x, labs, rotation=30, ha="right"); ax[1].set_ylabel("Expected calibration error")
    ax[1].legend(frameon=False, fontsize=9); ax[1].set_title("Calibration on held-out CheXpert patients")
    fig.tight_layout(); fig.savefig(out / "external_validation.png", dpi=150)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="external_results")
    ap.add_argument("--max-patients", type=int, default=None, help="cap on training-split patients")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    import onnxruntime as ort
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    show_inputs()
    onnx_path = find_file("chest_xray_densenet121.onnx") or find_file("model.onnx")
    if not onnx_path:
        sys.exit("chest_xray_densenet121.onnx not found under /kaggle/input: add the ChestX-ray14 model as input")
    found = find_file("platt_params.json")
    platt_path = [found] if found else []
    if not platt_path:
        import urllib.request
        platt_path = [urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/MHKhan50/lung-disease-classification/main/v2.1/analysis/platt_params.json",
            "platt_params.json")[0]]
    params = json.load(open(platt_path[0]))["labels"]
    labels14 = [c["label"] for c in params]
    csv = find_file("train.csv")
    if not csv or not os.path.exists(os.path.join(os.path.dirname(csv), "valid.csv")):
        sys.exit(f"CheXpert train.csv/valid.csv not found under /kaggle/input (found: {csv})")
    df = load_cohort(os.path.dirname(csv), seed=a.seed, max_patients=a.max_patients)
    missing = [f for f in df.file.head(20) if not os.path.exists(f)]
    if missing:
        sys.exit(f"image files not found, e.g. {missing[0]}")
    print(f"{len(df)} images ({(df.split == 'train').sum()} train patients, {(df.split == 'valid').sum()} valid)", flush=True)
    opts = ort.SessionOptions(); opts.intra_op_num_threads = os.cpu_count()
    sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
    raw14 = score(df, sess, labels14)
    cal14 = platt(raw14, params)
    cols = [labels14.index(l) for l in COMMON]
    np.save(out / "raw_probs_14.npy", raw14)
    df.drop(columns=["file"]).to_csv(out / "cohort.csv", index=False)
    res = analyse(df, cal14[:, cols], raw14[:, cols], a.seed)
    (out / "external_summary.json").write_text(json.dumps(res, indent=1))
    figures(res, out)
    print(json.dumps({l: (round(r["chexpert_train"]["auroc"], 3), r["nih_test_auroc"], round(r["ece_nih_platt"], 3),
                          round(r["ece_local_platt"], 3)) for l, r in res["per_label"].items()}, indent=1))


if __name__ == "__main__":
    main()
