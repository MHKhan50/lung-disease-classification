"""Example test images for the paper: class activation maps (CAM) of the released DenseNet121 (seed 2, ONNX).

Cases are chosen by a fixed rule from the stored seed-2 test probabilities (results/densenet121_seed2_test_probs.npy),
not by eye. For Cardiomegaly, Effusion and Pneumothorax:
  * the positive test image with the highest score (found),
  * the test image without that label with the highest score (false alarm),
  * the positive test image with the lowest score (missed).
The released ONNX model returns the class activation map of each label (7 x 7 for a 224 x 224 input); it is upsampled
bilinearly to the original 1024 x 1024 radiograph and only its top 20% (above the 80th percentile of the map) is
shown. Titles give the raw score and the score after the per-label Platt scaling fitted on validation data.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax",
          "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
SHOWN = ("Cardiomegaly", "Effusion", "Pneumothorax")
KINDS = ("found", "false alarm", "missed")
RED, BLUE = "#C8102E", "#1F4E9C"
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def choose_cases(probs: np.ndarray, targets: np.ndarray, images: List[str], shown=SHOWN) -> List[Dict]:
    out = []
    for lab in shown:
        j = LABELS.index(lab)
        pos, neg = np.flatnonzero(targets[:, j] == 1), np.flatnonzero(targets[:, j] == 0)
        for kind, i in zip(KINDS, (pos[probs[pos, j].argmax()], neg[probs[neg, j].argmax()],
                                   pos[probs[pos, j].argmin()])):
            out.append({"label": lab, "kind": kind, "image": images[i], "stored_raw": float(probs[i, j]),
                        "reference": [LABELS[q] for q in np.flatnonzero(targets[i])] or ["No Finding"]})
    return out


def platt(p_raw: float, a: float, b: float) -> float:
    p = min(max(p_raw, 1e-7), 1 - 1e-7)
    return float(1 / (1 + np.exp(-(a * np.log(p / (1 - p)) + b))))


def preprocess(gray: np.ndarray) -> np.ndarray:
    from PIL import Image
    g = np.asarray(Image.fromarray(gray).resize((224, 224), Image.BILINEAR), np.float32) / 255.0
    return ((np.repeat(g[None, None], 3, axis=1) - MEAN) / STD).astype(np.float32)


def upsample(cam: np.ndarray, size: tuple) -> np.ndarray:
    """Bilinear upsampling of a small map to (height, width), with the map's cell centres aligned to the image."""
    from PIL import Image
    return np.asarray(Image.fromarray(cam.astype(np.float32)).resize(size[::-1], Image.BILINEAR))


def top_share(cam: np.ndarray, q: float = 0.8) -> np.ndarray:
    """0 below the q-quantile of the (ReLU) map, rising linearly to 1 at its maximum."""
    c = np.clip(cam, 0, None)
    if c.max() <= 0:
        return np.zeros_like(c)
    lo = np.quantile(c, q)
    return np.clip((c - lo) / max(c.max() - lo, 1e-9), 0, 1)


def draw(cases: List[Dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    reds = LinearSegmentedColormap.from_list("red_alpha", [(0.78, 0.06, 0.18, 0.0), (0.78, 0.06, 0.18, 0.55)])
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 7.8), layout="constrained")
    for ax, c in zip(axes.T.ravel(), cases):  # columns: labels, rows: found / false alarm / missed
        ax.imshow(c["gray"], cmap="gray", vmin=0, vmax=255, interpolation="bilinear")
        im = ax.imshow(c["overlay"], cmap=reds, vmin=0, vmax=1, interpolation="bilinear")
        ax.set_xticks([]); ax.set_yticks([])
        colour = BLUE if c["kind"] == "found" else RED
        ax.set_title(f"{c['label']}, {c['kind']}\nraw {c['p_raw']:.3f} → calibrated {c['p_cal']:.3f}", fontsize=8.5,
                     color=colour)
        import textwrap
        ref = textwrap.fill("label: " + ", ".join(r.replace("_", " ") for r in c["reference"]), 34)
        ax.text(0.02, 0.02, ref, transform=ax.transAxes, fontsize=6.5, color="white", va="bottom",
                bbox=dict(facecolor="black", alpha=0.55, lw=0, pad=1.5))
    cb = fig.colorbar(im, ax=axes, shrink=0.35, location="bottom", pad=0.01)
    cb.set_label("class activation, top 20% of each map (relative)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "lung_cases.pdf"); fig.savefig(out / "lung_cases.png", dpi=200)
    plt.close(fig)


def run(image_paths: Dict[str, str], cases: List[Dict], onnx_file: str, platt_file: str, out_dir: str) -> dict:
    import onnxruntime as ort
    from PIL import Image

    sess = ort.InferenceSession(onnx_file, providers=["CPUExecutionProvider"])
    pl = {d["label"]: d for d in json.load(open(platt_file))["labels"]}
    for c in cases:
        gray = np.asarray(Image.open(image_paths[c["image"]]).convert("L"))
        probs, cams = sess.run(None, {"image": preprocess(gray)})
        j = LABELS.index(c["label"])
        c["p_raw"] = float(probs[0, j])
        c["p_cal"] = platt(c["p_raw"], pl[c["label"]]["a"], pl[c["label"]]["b"])
        c["gray"] = gray
        c["overlay"] = top_share(upsample(cams[0, j], gray.shape))
    out = Path(out_dir)
    draw(cases, out)
    np.savez_compressed(out / "cases.npz", **{f"{k}_{i}": (c[k] if k in ("gray", "overlay") else np.asarray(c[k]))
                                             for i, c in enumerate(cases)
                                             for k in ("gray", "overlay", "label", "kind", "p_raw", "p_cal")})
    summary = {"rule": __doc__.split("\n\n")[1].strip(),
               "cases": [{k: c[k] for k in ("label", "kind", "image", "reference", "stored_raw")}
                         | {"p_raw": round(c["p_raw"], 4), "p_cal": round(c["p_cal"], 4)} for c in cases]}
    (out / "case_figure.json").write_text(json.dumps(summary, indent=1))
    return summary


def redraw(npz_file: str, cases_json: str, out_dir: str) -> None:
    """Draw the figure again from the saved arrays and json (no images or model needed)."""
    z = np.load(npz_file, allow_pickle=True)
    meta = json.load(open(cases_json))["cases"]
    cases = [dict(m, gray=z[f"gray_{i}"], overlay=z[f"overlay_{i}"].astype(np.float32),
                  **{k: float(z[f"{k}_{i}"]) for k in ("p_raw", "p_cal") if f"{k}_{i}" in z.files})
             for i, m in enumerate(meta)]
    draw(cases, Path(out_dir))
