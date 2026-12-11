"""Add the CheXpert external validation and a working usage example to the chest X-ray model card on Hugging Face.

Run after `huggingface_hub` login. Without --apply it only prints what would change.
  python3 hf/update_card_external.py            # dry run
  python3 hf/update_card_external.py --apply    # upload
"""
import argparse, re, sys
from huggingface_hub import HfApi, hf_hub_download

USAGE = '''```python
import json, numpy as np, onnxruntime as ort
from PIL import Image
from huggingface_hub import hf_hub_download

repo = "{repo}"
sess = ort.InferenceSession(hf_hub_download(repo, "{onnx}"))
platt = json.load(open(hf_hub_download(repo, "{platt}")))["labels"]   # one {{label, a, b}} per finding

def predict(path):
    g = np.asarray(Image.open(path).convert("L").resize((224, 224), Image.BILINEAR), np.float32) / 255
    x = (np.stack([g] * 3) - np.array([.485, .456, .406])[:, None, None]) / np.array([.229, .224, .225])[:, None, None]
    raw = sess.run(["probs"], {{"image": x[None].astype(np.float32)}})[0][0]
    z = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
    cal = 1 / (1 + np.exp(-(np.array([c["a"] for c in platt]) * z + np.array([c["b"] for c in platt]))))
    return dict(zip([c["label"] for c in platt], cal.round(3)))

print(predict("chest_xray.png"))     # research use only; not a medical device
```'''

SECTION = '''<!-- external-validation -->
## External validation (CheXpert)

Run without retraining on CheXpert (Stanford): 64,534 patients with report-mined labels and 202 images labelled by
radiologists; seven findings shared with NIH.

| Finding | NIH test AUROC | CheXpert (report labels) | CheXpert (radiologist labels) |
|---|---|---|---|
| Atelectasis | 0.759 | 0.680 | 0.751 |
| Cardiomegaly | 0.874 | 0.791 | 0.794 |
| Effusion | 0.822 | 0.824 | 0.851 |
| Pneumonia | 0.703 | 0.580 | 0.840 |
| Pneumothorax | 0.857 | 0.693 | 0.675 |
| Consolidation | 0.733 | 0.683 | 0.872 |
| Edema | 0.835 | 0.728 | 0.808 |
| **Mean** | **0.798** | **0.711** | **0.799** |

- Ranking transfers moderately: about 0.09 AUROC lower on report-mined labels, level with NIH on the small
  radiologist-labelled set (7-8 positives for pneumothorax and pneumonia, so those values are uncertain).
- **The calibrated probabilities do not transfer**: they were far below CheXpert's rates (expected calibration error up
  to 0.20). Refitting the Platt parameters on 20% of local patients brought it to 0.012 or less. Recalibrate on local
  data before reading outputs as risks.
- Details and code: https://github.com/MHKhan50/lung-disease-classification (section "External validation on CheXpert").
<!-- /external-validation -->
'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--apply", action="store_true"); ap.add_argument("--repo")
    a = ap.parse_args(); api = HfApi()
    repo = a.repo
    if not repo:
        cands = [m.id for m in api.list_models(author="MHkhan50") if "chest" in m.id.lower()]
        if len(cands) != 1:
            sys.exit(f"pick the model with --repo; candidates: {cands}")
        repo = cands[0]
    files = api.list_repo_files(repo)
    onnx = next((f for f in files if f.endswith(".onnx")), None)
    platt = next((f for f in files if f.endswith("platt_params.json")), None)
    if not onnx or not platt:
        sys.exit(f"{repo}: need an .onnx file and platt_params.json; files: {files}")
    card = open(hf_hub_download(repo, "README.md")).read()
    usage = USAGE.format(repo=repo, onnx=onnx, platt=platt)
    new, n_code = re.subn(r"```python\n(?:(?!```).)*?np\.zeros(?:(?!```).)*?```", lambda m: usage, card, flags=re.S)
    if "<!-- external-validation -->" in new:
        new = re.sub(r"<!-- external-validation -->.*?<!-- /external-validation -->\n?", SECTION, new, flags=re.S)
    else:
        new = new.rstrip() + "\n\n" + SECTION
    if n_code == 0 and "## Usage" not in new:
        new = new.replace(SECTION, "## Usage\n\n" + usage + "\n\n" + SECTION)
    print(f"repo {repo}; onnx {onnx}; platt {platt}; placeholder code blocks replaced: {n_code}; "
          f"card {len(card)} -> {len(new)} characters")
    if a.apply:
        api.upload_file(path_or_fileobj=new.encode(), path_in_repo="README.md", repo_id=repo,
                        commit_message="External validation on CheXpert; working usage example")
        print("uploaded")


if __name__ == "__main__":
    main()
