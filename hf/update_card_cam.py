"""Add the class-activation-map case figure (release v2.2.0) to the model card MHkhan50/chestxray14-densenet121-calibrated.

    python3 hf/update_card_cam.py            # dry run
    python3 hf/update_card_cam.py --apply    # upload (needs `hf auth login`)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cardtool import update_card  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = "MHkhan50/chestxray14-densenet121-calibrated"
FIG = ROOT / "v2.1" / "analysis" / "case_figure" / "lung_cases.png"

SECTION = """## What the model looks at: class activation maps

The ONNX model also returns a class activation map for each label (7 × 7 for a 224 × 224 input). Nine NIH test images
were chosen by a fixed rule from the stored test scores, not by eye: for cardiomegaly, effusion and pneumothorax, the
highest-scoring positive (found), the highest-scoring negative (false alarm) and the lowest-scoring positive (missed).
Each map is upsampled to the 1024 × 1024 radiograph and only its top 20% is shown.

![Class activation maps: found, false alarm and missed](figures/lung_cases.png)

- For the correct detections the maps sit on the heart, the lower zones and the upper zone.
- The cardiomegaly false alarm is another film of the same patient labelled No Finding, a likely label error.
- The pneumothorax false alarm follows a line along the chest wall, consistent with the known chest-drain shortcut.
- Raw scores of 0.996 to 0.999 become 0.79 to 0.95 after the per-label calibration.

Code: `v2.1/case_figure.py` and `notebooks/lung_case_figure_cpu.ipynb` in
https://github.com/MHKhan50/lung-disease-classification (release v2.2.0). Research use only; not a medical device."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    update_card(REPO, "model", [("cam-cases", SECTION, "<!-- external-validation -->")],
                [(FIG, "figures/lung_cases.png")], "Class activation maps of found, false-alarm and missed cases", a.apply)


if __name__ == "__main__":
    main()
