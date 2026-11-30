"""File > Export Report: the written discussion and the PDF layout, from a plain data dict.
Run with:  python -m pytest tests/test_report.py -q
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PySide6.QtWidgets import QApplication  # noqa: E402

import obia_report as R  # noqa: E402

CLASSES = [("tree", "#2e7d32"), ("grass", "#9ccc65"), ("road", "#757575")]


@pytest.fixture(scope="module", autouse=True)
def qapp():   # QPainter text needs a GUI application
    return QApplication.instance() or QApplication([])


def iteration(n, oa, ci=None, independent=True, sample="Set 1", ua=None, pa=None, matrix=None):
    names = [c for c, _ in CLASSES]
    return {"n": n, "time": "2026-11-30 10:00", "oa": oa, "oa_strat": None if ci is None else oa, "oa_ci": ci,
            "n_labeled": 300, "sample": sample, "design": "stratified" if ci else "random",
            "independent": independent, "train": 100 * n,
            "ua": ua or {c: oa for c in names}, "pa": pa or {c: oa for c in names},
            "image": None, "matrix": matrix}


def data_for(iters):
    rng = np.random.default_rng(0)
    return {
        "title": "Classification Report", "date": "30 November 2026", "generated": "2026-11-30 12:00",
        "version": "Lite Classify test", "workspace": "/x/demo_workspace",
        "input": {"Orthomosaic": "demo.tif", "Coordinate system": "WGS 84 / UTM zone 51N"},
        "segmentation": {"Method": "SLIC superpixels", "Segments": "1,000"},
        "features": {"count": 19, "deep": False, "backbone": None, "names": ["r_mean", "exg_mean"]},
        "classes": [{"name": c, "color": col, "samples": 20, "area_ha": 1.0 + i, "share": (1.0 + i) / 6}
                    for i, (c, col) in enumerate(CLASSES)],
        "classification": {"Classifier": "Random Forest"},
        "ortho_img": R.ortho_image(rng.integers(0, 255, (3, 300, 400), dtype=np.uint8), None, 0.05),
        "map_img": R.class_map_image(rng.integers(1, 4, (300, 400)), [c for _, c in CLASSES], 0.05),
        "iterations": iters,
        "samples": [{"name": "Set 1", "design": "random", "n_points": 300, "n_labelled": 300,
                     "status": "scored", "scored_in": [1, 2], "promoted": True}],
        "fieldlabel": [], "system": {"OS": "test"}, "versions": {"numpy": np.__version__},
    }


def test_discussion_no_assessment():
    text = " ".join(R.discussion(data_for([])))
    assert "No accuracy assessment" in text


def test_discussion_progression_and_reuse():
    m = pd.DataFrame([[90, 5, 0], [2, 80, 1], [8, 15, 60]],
                     index=["tree", "grass", "road"], columns=["tree", "grass", "road"])
    iters = [iteration(1, 0.78, 0.04, ua={"tree": .8, "grass": .7, "road": .8}, pa={"tree": .8, "grass": .7, "road": .8}),
             iteration(2, 0.84, None, independent=False),
             iteration(3, 0.90, 0.03, sample="Set 2", ua={"tree": .9, "grass": .9, "road": .7},
                       pa={"tree": .9, "grass": .9, "road": .8}, matrix=m)]
    paras = R.discussion(data_for(iters))
    text = " ".join(paras)
    assert "iteration 3 against Set 2" in text
    assert "the 2 iterations scored on independent samples" in text and "rose" in text
    assert "Iteration 2 was scored on a sample" in text
    assert "The weakest class is road" in text and "grass mapped as road" in text


def test_pdf_pages_and_figures(qapp, tmp_path):
    iters = [iteration(1, 0.80, 0.04), iteration(2, 0.86, 0.035, independent=False), iteration(3, 0.90, 0.03)]
    data = data_for(iters)
    data["discussion"] = R.discussion(data)
    html, images = R.build_html(data)
    assert "Accuracy Progression" in html and "Validation Samples" in html
    assert len(images) >= 5      # cover, ortho, map, UA/PA, progression, area
    out = R.write_pdf(data, str(tmp_path / "report.pdf"))
    with open(out, "rb") as f:
        pdf = f.read()
    assert pdf.startswith(b"%PDF")
    assert 6 <= pdf.count(b"/Type /Page\n") + pdf.count(b"/Type /Page ") + pdf.count(b"/Type/Page") <= 15


def test_matrix_from_points():
    pts = pd.DataFrame({"reference_class": ["tree", "tree", "road", None],
                        "predicted_class": ["tree", "road", "road", "tree"]})
    m = R._matrix_from_points(pts, ["tree", "grass", "road"])
    assert m.loc["road", "tree"] == 1 and m.loc["tree", "tree"] == 1 and int(m.values.sum()) == 3


def test_feature_gallery_tiles():
    from types import SimpleNamespace
    from rasterio.transform import from_origin
    h = w = 120
    rr, cc = np.mgrid[0:h, 0:w]
    seg = (rr // 10) * 12 + (cc // 10) + 1
    ids = np.arange(1, seg.max() + 1)
    rng = np.random.default_rng(0)
    fdf = pd.DataFrame({"exg_mean": rng.random(len(ids)), "entropy": rng.random(len(ids)),
                        "brightness_mean": rng.random(len(ids))}, index=ids)
    eng = SimpleNamespace(segmented_image=seg, features_df=fdf, valid_mask=np.ones((h, w), bool),
                          ortho_data=rng.integers(0, 255, (3, h, w), dtype=np.uint8),
                          ortho_meta={"transform": from_origin(0, 0, 0.1, 0.1)})
    deep = {"ids": ids, "feats": {5.0: rng.normal(size=(len(ids), 384)).astype(np.float16),
                                  10.0: rng.normal(size=(len(ids), 384)).astype(np.float16)}}
    tiles, win_m = R.feature_gallery(eng, deep, "DINOv2")
    kinds = [t["kind"] for t in tiles]
    assert kinds.count("image") == 2 and kinds.count("handcrafted") == 3 and kinds.count("deep") == 2
    assert all(not t["img"].isNull() for t in tiles) and win_m > 0
    assert R.feature_gallery(eng, None, "DINOv2")[0][-1]["kind"] == "handcrafted"
