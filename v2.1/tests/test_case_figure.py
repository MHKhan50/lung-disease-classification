from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import case_figure as cf  # noqa: E402


def test_choose_cases_rule():
    rng = np.random.default_rng(0)
    t = (rng.random((50, 14)) < 0.3).astype(int)
    p = rng.random((50, 14))
    c = cf.choose_cases(p, t, [f"i{k}.png" for k in range(50)])
    assert [x["kind"] for x in c[:3]] == ["found", "false alarm", "missed"] and len(c) == 9
    j = cf.LABELS.index("Cardiomegaly")
    pos = np.flatnonzero(t[:, j] == 1)
    assert c[0]["stored_raw"] == p[pos, j].max() and c[2]["stored_raw"] == p[pos, j].min()


def test_platt_and_overlay():
    assert abs(cf.platt(0.5, 1.0, 0.0) - 0.5) < 1e-9 and cf.platt(0.9, 1.0, -2.0) < 0.9
    cam = np.zeros((7, 7)); cam[3, 3] = 1
    up = cf.upsample(cam, (64, 64))
    assert up.shape == (64, 64) and np.unravel_index(up.argmax(), up.shape)[0] in range(24, 40)
    ov = cf.top_share(up)
    assert (ov > 0).mean() <= 0.21 and ov.max() == 1


def test_draw_and_redraw(tmp_path):
    cases = [dict(label=l, kind=k, image="x.png", reference=["Effusion"], stored_raw=0.5, p_raw=0.9, p_cal=0.3,
                  gray=(np.random.default_rng(0).random((64, 64)) * 255).astype(np.uint8),
                  overlay=cf.top_share(np.random.default_rng(1).random((64, 64))))
             for l in cf.SHOWN for k in cf.KINDS]
    cf.draw(cases, tmp_path / "a")
    assert (tmp_path / "a" / "lung_cases.png").exists()
    np.savez_compressed(tmp_path / "a" / "cases.npz", **{f"{k}_{i}": c[k] for i, c in enumerate(cases)
                                                         for k in ("gray", "overlay")})
    meta = [{k: v for k, v in c.items() if k not in ("gray", "overlay")} for c in cases]
    (tmp_path / "a" / "case_figure.json").write_text(json.dumps({"cases": meta}))
    cf.redraw(str(tmp_path / "a" / "cases.npz"), str(tmp_path / "a" / "case_figure.json"), str(tmp_path / "b"))
    assert (tmp_path / "b" / "lung_cases.pdf").exists()
