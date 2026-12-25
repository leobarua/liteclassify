"""Field Labeling: the task-set store and the web server, end to end over real HTTP.
Run with:  python -m pytest tests/test_fieldlabel.py -q
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import obia_fieldlabel as fl  # noqa: E402
from obia_fieldlabel_server import LabelServer  # noqa: E402

CLASSES = [("tree", "#2e7d32"), ("grass", "#9ccc65"), ("road", "#757575")]


@pytest.fixture()
def ortho(tmp_path):
    """ A 2,000 x 2,000 px RGB GeoTIFF at 5 cm in UTM 51N (100 x 100 m). """
    path = tmp_path / "ortho.tif"
    rng = np.random.default_rng(0)
    data = rng.integers(0, 255, (3, 2000, 2000), dtype=np.uint8)
    with rasterio.open(path, "w", driver="GTiff", width=2000, height=2000, count=3, dtype="uint8",
                       crs="EPSG:32651", transform=from_origin(300000, 1560100, 0.05, 0.05), tiled=True) as dst:
        dst.write(data)
    return str(path)


def make_set(tmp_path, ortho, n=20, helpers=("Checker 1", "Checker 2"), overlap=0.2):
    rng = np.random.default_rng(1)
    pts = [(i + 1, 300000 + rng.uniform(5, 95), 1560000 + rng.uniform(5, 95)) for i in range(n)]
    ws = str(tmp_path / "ortho_workspace")
    folder = fl.create_set(ws, "Validation 1", pts, CLASSES, ortho, list(helpers), overlap_frac=overlap, seed=7)
    return ws, folder, pts


def test_create_set_cuts_patches(tmp_path, ortho):
    ws, folder, pts = make_set(tmp_path, ortho)
    files = os.listdir(os.path.join(folder, "patches"))
    assert len(files) == 2 * len(pts)
    from PIL import Image
    im = Image.open(os.path.join(folder, "patches", "1_p.jpg"))
    assert im.size == (fl.PATCH_PX, fl.PATCH_PX)
    st = fl.LabelStore(os.path.join(folder, fl.DB_NAME))
    assert st.progress() == {"total": 20, "done": 0}
    assert st.meta()["status"] == "open" and st.meta()["blind"] is True
    assert sum(1 for _ in st._db.execute("SELECT 1 FROM items WHERE overlap=1")) == 4


def test_pool_overlap_resume_and_results(tmp_path, ortho):
    ws, folder, pts = make_set(tmp_path, ortho)
    st = fl.LabelStore(os.path.join(folder, fl.DB_NAME))
    _, a = st.login("Checker 1", "1234")
    _, b = st.login("Checker 2", "5678")
    with pytest.raises(fl.LabellingError):
        st.login("Checker 1", "0000")          # wrong PIN
    # A claim survives a reload: asking again returns the same item.
    first = st.next_item(a)
    assert st.next_item(a) == first
    # Both helpers work until nothing is left.
    seen = {a: [], b: []}
    for _ in range(100):
        progressed = False
        for h in (a, b):
            it = st.next_item(h)
            if it is not None:
                st.tag(h, it, "tree" if it % 2 else "grass", ms=2500)
                seen[h].append(it)
                progressed = True
        if not progressed:
            break
    ov = {r[0] for r in st._db.execute("SELECT item_id FROM items WHERE overlap=1")}
    assert ov <= set(seen[a]) and ov <= set(seen[b])          # everyone gets the shared items
    pool_a, pool_b = set(seen[a]) - ov, set(seen[b]) - ov
    assert not (pool_a & pool_b)                               # nobody duplicates pool items
    assert len(pool_a | pool_b) == 16
    assert st.progress() == {"total": 20, "done": 20}
    res = st.results()
    assert all(r["status"] == "labelled" for r in res)
    # A correction is a new row; the newest wins and an overlap disagreement shows.
    one = sorted(ov)[0]
    st.tag(b, one, "road")
    res = {r["point_id"]: r for r in st.results()}
    pid = st._db.execute("SELECT point_id FROM items WHERE item_id=?", (one,)).fetchone()[0]
    assert res[pid]["status"] == "disagree" and res[pid]["label"] is None
    stats = {s["alias"]: s for s in st.helper_stats()}
    assert stats["Checker 2"]["agreement"] < 1.0
    assert stats["Checker 1"]["median_s"] == 2.5
    # Back: history is newest first.
    hist = st.history(b)
    assert hist[0]["item_id"] == seen[b][-1]


def test_lapsed_claim_returns_to_pool(tmp_path, ortho):
    ws, folder, _ = make_set(tmp_path, ortho, n=3, overlap=0)
    st = fl.LabelStore(os.path.join(folder, fl.DB_NAME))
    _, a = st.login("Checker 1", "1111")
    _, b = st.login("Checker 2", "2222")
    held = st.next_item(a)
    st._db.execute("UPDATE items SET claimed_at=? WHERE item_id=?", (time.time() - fl.CLAIM_LEASE_S - 1, held))
    got = [st.next_item(b)]
    st.tag(b, got[0], "tree")
    got.append(st.next_item(b))
    st.tag(b, got[1], "tree")
    got.append(st.next_item(b))
    assert held in got


def test_set_remembers_its_validation_set(tmp_path, ortho):
    pts = [(1, 300050.0, 1560050.0)]
    folder = fl.create_set(str(tmp_path / "ws"), "V", pts, CLASSES, ortho, ["A"], sample_id=3, sample_name="Set 3")
    m = fl.LabelStore(os.path.join(folder, fl.DB_NAME)).meta()
    assert m["sample_id"] == 3 and m["sample_name"] == "Set 3"


def test_used_set_is_locked(tmp_path, ortho):
    ws, folder, _ = make_set(tmp_path, ortho, n=4)
    st = fl.LabelStore(os.path.join(folder, fl.DB_NAME))
    _, a = st.login("Checker 1", "1234")
    it = st.next_item(a)
    st.set_meta(status="used", used_note="Iteration 3")
    with pytest.raises(fl.LabellingError) as e:
        st.tag(a, it, "tree")
    assert e.value.status == 409


# ---------- over HTTP ----------
def call(base, path, key, token=None, body=None):
    req = urllib.request.Request(base + "/api/" + path, method="POST" if body is not None else "GET",
                                 data=None if body is None else json.dumps(body).encode())
    req.add_header("X-Join-Key", key)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("X-Token", token)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


@pytest.fixture()
def server(tmp_path, ortho):
    ws, folder, pts = make_set(tmp_path, ortho, n=60, helpers=("Checker 1", "Checker 2", "Checker 3"), overlap=0.1)
    reg = fl.SetRegistry(ws)
    srv = LabelServer(reg, port=0, host="127.0.0.1")
    srv.start()
    yield srv, reg, os.path.basename(folder)
    srv.stop()
    reg.close()


def test_http_three_helpers_concurrently(server):
    srv, reg, sid = server
    base = f"http://127.0.0.1:{srv.port}"
    assert call(base, "sets", "wrong")[0] == 403
    code, sets = call(base, "sets", srv.join_key)
    assert code == 200 and sets["sets"][0]["set_id"] == sid
    with urllib.request.urlopen(base + "/") as r:
        assert b"Field Labeling" in r.read()

    errors = []

    def helper(alias, pin, drop_after=None):
        code, r = call(base, f"{sid}/login", srv.join_key, body={"alias": alias, "pin": pin})
        if code != 200:
            errors.append((alias, code, r))
            return
        tok = r["token"]
        names = [c["name"] for c in r["classes"]]
        code, st = call(base, f"{sid}/next", srv.join_key, tok)
        n = 0
        while st["item"]:
            img = urllib.request.Request(f"{base}/api/{sid}/{st['item']['patch']}?k={srv.join_key}&t={tok}")
            with urllib.request.urlopen(img) as resp:
                assert resp.headers["Content-Type"] == "image/jpeg"
            code, st = call(base, f"{sid}/tag", srv.join_key, tok,
                            {"item_id": st["item"]["item_id"], "label": names[n % len(names)], "ms": 1800})
            if code != 200:
                errors.append((alias, code, st))
                return
            n += 1
            if drop_after and n == drop_after:
                return   # walks off the network mid-set

    threads = [threading.Thread(target=helper, args=a) for a in
               (("Checker 1", "1111"), ("Checker 2", "2222"), ("Checker 3", "3333", 5))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors, errors
    store = reg.get(sid)
    p = store.progress()
    # Checker 3 left after 5 tags holding one claim; everything else is done.
    assert p["done"] >= 59
    # Checker 3 comes back on another device, same PIN, and finishes.
    code, r = call(base, f"{sid}/login", srv.join_key, body={"alias": "Checker 3", "pin": "3333"})
    assert code == 200
    tok = r["token"]
    code, h = call(base, f"{sid}/history", srv.join_key, tok)
    assert len(h["history"]) == 5
    code, st = call(base, f"{sid}/next", srv.join_key, tok)
    while st["item"]:
        code, st = call(base, f"{sid}/tag", srv.join_key, tok, {"item_id": st["item"]["item_id"], "label": "tree"})
        assert code == 200
    assert store.progress()["done"] == 60
    # Wrong PIN and missing token are refused.
    assert call(base, f"{sid}/login", srv.join_key, body={"alias": "Checker 3", "pin": "9999"})[0] == 403
    assert call(base, f"{sid}/next", srv.join_key)[0] == 401


def test_server_restarts_on_same_port(tmp_path, ortho):
    ws, folder, _ = make_set(tmp_path, ortho, n=2)
    reg = fl.SetRegistry(ws)
    srv = LabelServer(reg, port=0, host="127.0.0.1")
    srv.start()
    port = srv.port
    srv.stop()
    srv2 = LabelServer(reg, port=port, host="127.0.0.1")
    srv2.start()
    assert call(f"http://127.0.0.1:{port}", "sets", srv2.join_key)[0] == 200
    srv2.stop()
    reg.close()


def test_host_pin_delete_helper_and_alphabetical_classes(tmp_path, ortho):
    ws, folder, _ = make_set(tmp_path, ortho, n=6, overlap=0)
    st = fl.LabelStore(os.path.join(folder, fl.DB_NAME))
    st._db.execute("INSERT INTO classes VALUES (3, 'crop 10', '#000000')")
    st._db.execute("INSERT INTO classes VALUES (4, 'Crop 2', '#000000')")
    st._db.commit()
    assert st.class_order_for(1) == ["Crop 2", "crop 10", "grass", "road", "tree"]
    tok, a = st.login("Checker 1", "1234")
    # The host gives a new PIN: the old one and the old sign-in stop working.
    st.set_pin(a, "8888")
    with pytest.raises(fl.LabellingError):
        st.helper_for_token(tok)
    with pytest.raises(fl.LabellingError):
        st.login("Checker 1", "1234")
    _, a = st.login("Checker 1", "8888")
    with pytest.raises(fl.LabellingError):
        st.set_pin(a, "12")
    # Removing a helper deletes their tags and frees their points.
    for _ in range(3):
        st.tag(a, st.next_item(a), "tree")
    held = st.next_item(a)
    assert st.progress()["done"] == 3
    st.delete_helper(a)
    assert st.progress()["done"] == 0
    assert [h["alias"] for h in st.helpers()] == ["Checker 2"]
    with pytest.raises(fl.LabellingError):
        st.login("Checker 1", "8888")
    _, b = st.login("Checker 2", "2222")
    assert st.next_item(b) is not None
    assert held in [r[0] for r in st._db.execute("SELECT item_id FROM items WHERE claimed_by IS NULL OR claimed_by=?", (b,))]


# ---------- one helper list per workspace ----------
def two_sets(tmp_path, ortho):
    rng = np.random.default_rng(3)
    ws = str(tmp_path / "ortho_workspace")
    folders = []
    for k, name in enumerate(("Set A", "Set B")):
        pts = [(100 * k + i + 1, 300000 + rng.uniform(5, 95), 1560000 + rng.uniform(5, 95)) for i in range(6)]
        folders.append(fl.create_set(ws, name, pts, CLASSES, ortho, ["Checker 1", "Checker 2"],
                                     overlap_frac=0, seed=k))
    return ws, [os.path.basename(f) for f in folders]


def test_one_sign_in_for_every_set(tmp_path, ortho):
    ws, (sa, sb) = two_sets(tmp_path, ortho)
    reg = fl.SetRegistry(ws)
    srv = LabelServer(reg, port=0, host="127.0.0.1")
    srv.start()
    try:
        base = f"http://127.0.0.1:{srv.port}"
        code, r = call(base, "sets", srv.join_key)
        assert code == 200 and r["helpers"] == ["Checker 1", "Checker 2"] and len(r["sets"]) == 2
        code, r = call(base, "login", srv.join_key, body={"alias": "Checker 1", "pin": "4321"})
        assert code == 200
        tok = r["token"]
        for sid in (sa, sb):                         # the same token works in both sets
            code, st = call(base, f"{sid}/next", srv.join_key, tok)
            assert code == 200 and st["item"]
            code, st = call(base, f"{sid}/tag", srv.join_key, tok, {"item_id": st["item"]["item_id"], "label": "tree"})
            assert code == 200
        code, r = call(base, "sets", srv.join_key, tok)
        assert r["alias"] == "Checker 1" and all(s["mine"] == 1 for s in r["sets"])
        assert call(base, "login", srv.join_key, body={"alias": "Checker 1", "pin": "0000"})[0] == 403
        # The host sets a new PIN once, for every set; the old sign-in stops working.
        reg.roster.set_pin("Checker 1", "9999")
        assert call(base, f"{sa}/next", srv.join_key, tok)[0] == 401
        assert call(base, "login", srv.join_key, body={"alias": "Checker 1", "pin": "9999"})[0] == 200
    finally:
        srv.stop()
        reg.close()


def test_roster_keeps_old_pins_and_removes_everywhere(tmp_path, ortho):
    ws, (sa, sb) = two_sets(tmp_path, ortho)
    # A set made before the shared list: its own helper already chose a PIN.
    old = fl.LabelStore(os.path.join(fl.labelling_root(ws), sa, fl.DB_NAME))
    _, a = old.login("Checker 2", "2468")
    old.tag(a, old.next_item(a), "grass")
    old.close()
    reg = fl.SetRegistry(ws)
    A, B = reg.get(sa), reg.get(sb)
    assert reg.roster.login("Checker 2", "2468")            # same PIN still works
    with pytest.raises(fl.LabellingError):
        reg.roster.login("Checker 2", "1111")
    # Tags in B; A becomes used (scored): removing the helper clears B, keeps A.
    _, hb, _ = reg.helper_in(sb, reg.roster.login("Checker 2", "2468"))
    B.tag(hb, B.next_item(hb), "road")
    A.set_meta(status="used")
    changed, deleted, kept = reg.remove_helper("Checker 2")
    assert (changed, deleted, kept) == (1, 1, 1)
    assert B.progress()["done"] == 0 and A.progress()["done"] == 1
    assert "Checker 2" not in reg.roster.aliases()
    reg.forget(sa)
    reg.get(sa)                                              # re-opening A does not bring the name back
    assert "Checker 2" not in reg.roster.aliases()
    # Rename reaches every set.
    reg.rename_helper("Checker 1", "Ana")
    assert reg.roster.aliases() == ["Ana"] and "Ana" in [h["alias"] for h in B.helpers()]
    reg.close()


def test_window_buttons_have_handlers():
    """ Every self.<method> the Field Labeling window connects to a signal exists. """
    import ast
    import re as _re
    src = open(os.path.join(os.path.dirname(fl.__file__), "obia_fieldlabel_window.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
        defined = {f.name for f in cls.body if isinstance(f, ast.FunctionDef)}
        body = ast.get_source_segment(src, cls)
        used = set(_re.findall(r"connect\(self\.(\w+)\)", body))
        inherited = {"accept", "reject", "close", "hide", "show"}   # QDialog slots
        assert used - inherited <= defined, (cls.name, used - inherited - defined)


def test_remote_seen_ignores_this_pc(server):
    """ The no-helper hint counts only other devices: requests from this PC leave it unset. """
    srv, reg, sid = server
    assert srv.started_at is not None and srv.remote_seen is None
    call(f"http://127.0.0.1:{srv.port}", "sets", srv.join_key)
    assert srv.remote_seen is None


def test_hotspot_settings_and_wifi_code():
    import obia_hotspot as hs
    assert hs.wifi_qr_text('Lab;1', 'p:a"ss\\') == 'WIFI:T:WPA;S:Lab\\;1;P:p\\:a\\"ss\\\\;;'
    assert hs.check_settings("LiteClassify-1234", hs.default_passphrase()) is None
    assert hs.check_settings("", "abcdefgh") and hs.check_settings("x", "short")
    assert hs.check_settings("x" * 33, "abcdefgh")
    assert 8 <= len(hs.default_passphrase()) <= 63


def test_window_hotspot_qr_and_no_helper_hint(tmp_path, monkeypatch):
    """ Hotspot on: the Wi-Fi code shows beside the page code; no phone after a minute: the hint. """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication([])
    import obia_fieldlabel_window as flw
    monkeypatch.setattr(flw.hs, "status", lambda: {"ok": True, "supported": True, "state": "Off"})

    class Main(QWidget):
        fieldlabel_registry = fl.SetRegistry(str(tmp_path))
        fieldlabel_server = None
        workspace_dir = str(tmp_path)

    main = Main()
    w = flw.FieldLabelWindow(main)
    assert w.hs_qr_box.isHidden()
    w._hotspot_done("start", {"ok": True, "supported": True, "state": "On", "ssid": "LC-1", "passphrase": "abcdefgh",
                              "clients": 0, "max_clients": 8}, "")
    assert not w.hs_qr_box.isHidden() and w.hs_btn.text() == "Stop Hotspot"
    assert "LC-1" in w.hs_qr_sub.text() and w.started_hotspot

    class FakeServer:
        running = True
        remote_seen = None
        started_at = time.time() - flw.NO_HELPER_HINT_S - 1
        port = 8765
        join_key = "k"

        def url(self, a):
            return f"http://{a}:8765/?k=k"
    main.fieldlabel_server = FakeServer()
    w._update_no_helper_hint()
    assert not w.no_helper_hint.isHidden() and "LC-1" in w.no_helper_hint.text()
    FakeServer.remote_seen = time.time()
    w._update_no_helper_hint()
    assert w.no_helper_hint.isHidden()
    w.started_hotspot = False   # never touch the real hotspot from a test
    main.fieldlabel_registry.close()