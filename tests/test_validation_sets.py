"""Validation sets on the Accuracy tab: every Generate or import is its own set, sets are
history, and an assessment scores one set with that set's own strata.
Run with:  python -m pytest tests/test_validation_sets.py -q
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from obia_engine import ObiaEngine  # noqa: E402

CLASSES = ["tree", "grass", "road"]


@pytest.fixture()
def engine():
    """ A 200 x 200 px scene at 0.5 m: 400 square segments of 10 x 10 px and a three-class
    map in vertical bands (tree 50 %, grass 30 %, road 20 %). """
    e = ObiaEngine()
    h = w = 200
    e.ortho_data = np.zeros((3, h, w), np.uint8)
    e.valid_mask = np.ones((h, w), bool)
    e.ortho_meta = {"transform": from_origin(300000, 1560100, 0.5, 0.5), "crs": "EPSG:32651"}
    rr, cc = np.mgrid[0:h, 0:w]
    e.segmented_image = (rr // 10) * 20 + (cc // 10) + 1
    cmap = np.ones((h, w), np.uint8)
    cmap[:, 100:160] = 2
    cmap[:, 160:] = 3
    e._test_map = cmap
    return e


def label_all(e, sample_id, fn):
    gdf = e.accuracy_points_gdf
    m = gdf["sample_id"] == sample_id
    gdf.loc[m, "reference_class"] = [fn(r) for r in gdf.loc[m].itertuples()]


def test_each_generate_is_a_new_set_and_avoids_earlier_points(engine):
    e = engine
    np.random.seed(0)
    e.generate_random_accuracy_points(40)
    e.generate_stratified_accuracy_points(e._test_map, CLASSES, 60, 10, seed=3)
    e.generate_stratified_accuracy_points(e._test_map, CLASSES, 60, 10, seed=4)   # a second stratified set is fine
    assert [s["design"] for s in e.accuracy_samples] == ["random", "stratified", "stratified"]
    assert e.active_sample_id == 3
    sizes = e.accuracy_points_gdf.groupby("sample_id").size().to_dict()
    assert sizes[1] == 40 and sizes[2] >= 60 and sizes[3] >= 60
    # each set keeps its own strata and seed
    assert e.accuracy_sample(2)["strata"]["seed"] == 3 and e.accuracy_sample(3)["strata"]["seed"] == 4
    assert e.accuracy_sample(1)["strata"] is None
    # no segment holds points of two sets
    segs = pd.Series(e.segment_ids_at(e.accuracy_points_gdf), index=e.accuracy_points_gdf.index)
    owners = segs.groupby(segs).apply(lambda s: e.accuracy_points_gdf.loc[s.index, "sample_id"].nunique())
    assert owners.max() == 1


def test_training_segments_are_avoided(engine):
    e = engine
    train = set(range(1, 201))   # the top half of the scene
    e.generate_random_accuracy_points(50, exclude_segment_ids=train)
    assert not (set(e.segment_ids_at(e.accuracy_points_gdf)) & train)


def test_assessment_scores_only_the_chosen_set(engine, tmp_path):
    e = engine
    e.generate_stratified_accuracy_points(e._test_map, CLASSES, 60, 10, seed=1)
    e.generate_stratified_accuracy_points(e._test_map, CLASSES, 60, 10, seed=2)
    truth = lambda r: r.stratum                       # noqa: E731  set 1: map is right everywhere
    label_all(e, 1, truth)
    label_all(e, 2, lambda r: "road")                 # set 2: everything is road
    r1 = e.run_accuracy_assessment(e._test_map, CLASSES, str(tmp_path), sample_id=1)
    assert r1["sample_id"] == 1 and r1["overall_accuracy"] == 1.0
    assert r1["n_labeled"] == int((e.accuracy_points_gdf["sample_id"] == 1).sum())
    assert r1["stratified"]["seed"] == 1 and abs(r1["stratified"]["oa"] - 1.0) < 1e-9
    r2 = e.run_accuracy_assessment(e._test_map, CLASSES, str(tmp_path), sample_id=2)
    assert r2["overall_accuracy"] < 0.5 and r2["stratified"]["seed"] == 2
    # the active set is the default
    e.active_sample_id = 1
    assert e.run_accuracy_assessment(e._test_map, CLASSES, str(tmp_path))["sample_id"] == 1


def test_delete_set_and_manual_points(engine):
    e = engine
    e.generate_random_accuracy_points(10)
    e.generate_random_accuracy_points(10)
    pid = e.add_manual_accuracy_point(300010.0, 1560090.0, "tree")
    assert int(e.accuracy_points_gdf.loc[e.accuracy_points_gdf["point_id"] == pid, "sample_id"].iloc[0]) == 2
    e.delete_accuracy_sample(2)
    assert [s["id"] for s in e.accuracy_samples] == [1]
    assert e.active_sample_id == 1 and set(e.accuracy_points_gdf["sample_id"]) == {1}
    e.delete_accuracy_sample(1)
    assert e.accuracy_sample() is None and len(e.accuracy_points_gdf) == 0
    e.add_manual_accuracy_point(300010.0, 1560090.0, None)      # no set left: a manual one is made
    assert e.accuracy_sample()["design"] == "manual"


def test_old_flat_point_list_becomes_one_set(engine):
    e = engine
    e.generate_stratified_accuracy_points(e._test_map, CLASSES, 30, 5, seed=9)
    legacy = dict(e.accuracy_sample()["strata"])
    gdf = e.accuracy_points_gdf.drop(columns=["sample_id"])
    e.accuracy_samples, e.active_sample_id, e.accuracy_points_gdf = [], None, gdf
    s = e.adopt_unsampled_points(legacy_strata=legacy)
    assert s["design"] == "stratified" and s["strata"]["seed"] == 9
    assert set(e.accuracy_points_gdf["sample_id"]) == {s["id"]}


def test_sets_round_trip_through_gpkg(engine, tmp_path):
    e = engine
    e.generate_random_accuracy_points(12)
    e.generate_random_accuracy_points(8)
    path = str(tmp_path / "accuracy_points.gpkg")
    e.accuracy_points_gdf.to_file(path, driver="GPKG")
    pytest.importorskip("PySide6")
    from obia_app import ObiaApp
    back = ObiaApp._read_accuracy_gpkg(path)
    assert str(back["sample_id"].dtype) == "Int64"
    assert back.groupby("sample_id").size().to_dict() == {1: 12, 2: 8}
