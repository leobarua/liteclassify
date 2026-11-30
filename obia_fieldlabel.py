"""Field Labelling: helpers label accuracy points from their phones or laptops through a
small web server that runs on this PC. No Qt here (obia_fieldlabel_window.py is the window).

A task set lives in <workspace>/labelling/<set_id>/:
    set.sqlite      items, helpers, every tag (append-only), settings
    patches/        <item>_p.jpg (the patch around the point) and <item>_c.jpg (context)

Every tag is committed the moment it arrives, so a helper who walks off the network loses
nothing. A correction is a new row; the newest row per (item, helper) is that helper's tag.

Work is handed out from a shared pool: each item goes to whoever asks next, and a claim that
is not tagged within CLAIM_LEASE_S goes back to the pool, so a helper who leaves does not
hold items hostage. A share of items (overlap) goes to every helper, mixed in, to measure
agreement between helpers.

Validation sets are blind: patches are cut from the orthomosaic only, never the map. The class
buttons are in alphabetical order for everyone.
"""
import hashlib
import json
import math
import os
import random
import re
import secrets
import sqlite3
import threading
import time

import numpy as np

LABEL_UNSURE = "__unsure__"
LABEL_NONE = "__none__"
SPECIAL_LABELS = (LABEL_UNSURE, LABEL_NONE)
CLAIM_LEASE_S = 600
PATCH_PX = 448
CONTEXT_PX = 448
FAST_TAG_S = 1.0
SET_DIR = "labelling"
DB_NAME = "set.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS classes (idx INTEGER PRIMARY KEY, name TEXT NOT NULL, color TEXT);
CREATE TABLE IF NOT EXISTS items (
    item_id INTEGER PRIMARY KEY, point_id INTEGER NOT NULL, x REAL, y REAL,
    ord INTEGER NOT NULL, overlap INTEGER NOT NULL DEFAULT 0,
    claimed_by INTEGER, claimed_at REAL);
CREATE TABLE IF NOT EXISTS helpers (
    helper_id INTEGER PRIMARY KEY, alias TEXT NOT NULL UNIQUE, pin_hash TEXT,
    created REAL, last_seen REAL);
CREATE TABLE IF NOT EXISTS tokens (token TEXT PRIMARY KEY, helper_id INTEGER, created REAL);
CREATE TABLE IF NOT EXISTS tags (
    tag_id INTEGER PRIMARY KEY AUTOINCREMENT, item_id INTEGER NOT NULL,
    helper_id INTEGER NOT NULL, label TEXT NOT NULL, ts REAL NOT NULL, ms INTEGER);
CREATE INDEX IF NOT EXISTS tags_item ON tags(item_id, helper_id);
CREATE INDEX IF NOT EXISTS tags_helper ON tags(helper_id, tag_id);
"""


class LabellingError(Exception):
    """ A request the store refuses, with a message fit to show the helper. """
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _hash_pin(pin, salt):
    return hashlib.sha256(f"{salt}:{pin}".encode()).hexdigest()


def slugify(name):
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return s[:40] or "set"


def labelling_root(workspace_dir):
    return os.path.join(workspace_dir, SET_DIR)


def list_sets(workspace_dir):
    """ The task sets in a workspace, oldest first, as (set_id, folder). """
    root = labelling_root(workspace_dir)
    if not os.path.isdir(root):
        return []
    out = []
    for name in sorted(os.listdir(root)):
        folder = os.path.join(root, name)
        if os.path.isfile(os.path.join(folder, DB_NAME)):
            out.append((name, folder))
    return out


# --- Patch cutting ---
def _metres_per_unit(src, y):
    """ Ground metres per CRS unit: 1 for projected CRSs, about 111 km per degree otherwise. """
    if src.crs is not None and src.crs.is_geographic:
        return 111320.0 * max(0.05, math.cos(math.radians(y)))
    return 1.0


def _read_square(src, x, y, side_units, out_px):
    """ An out_px x out_px RGB uint8 array of the square of side side_units centred on
    (x, y), from the file's own pixels (overviews when it has them); outside the file
    is black. """
    import rasterio
    from rasterio.windows import Window
    from obia_engine import to_uint8
    px = abs(src.transform.a)
    half = side_units / 2.0 / px
    t = src.transform                  # north-up orthomosaics: no rotation terms
    col, row = (x - t.c) / t.a, (y - t.f) / t.e
    win = Window(col - half, row - half, 2 * half, 2 * half)
    bands = (1, 2, 3) if src.count >= 3 else (1, 1, 1)
    data = src.read(bands, window=win, out_shape=(3, out_px, out_px), boundless=True, fill_value=0,
                    resampling=rasterio.enums.Resampling.average)
    return np.ascontiguousarray(np.transpose(to_uint8(data), (1, 2, 0)))


def _save_jpeg(arr, path):
    from PIL import Image
    Image.fromarray(arr).save(path, "JPEG", quality=88, optimize=True)


def create_set(workspace_dir, name, points, classes, ortho_path, helpers, purpose="validation",
               patch_m=10.0, context_factor=6.0, overlap_frac=0.10, seed=None, progress=None,
               cancelled=None, extent=None, sample_id=None, sample_name=None):
    """ Creates a task set and cuts its patches. Returns the set folder.
    points: [(point_id, x, y)] in the orthomosaic's CRS. classes: [(name, "#rrggbb")].
    helpers: aliases created by the host (Checker 1, ...). progress(i, n) is called while
    patches are cut; cancelled() returning True stops it (the half-made set is removed). """
    import shutil
    import rasterio
    if not points:
        raise ValueError("No points to label.")
    if not classes:
        raise ValueError("No classes defined.")
    root = labelling_root(workspace_dir)
    os.makedirs(root, exist_ok=True)
    base = time.strftime("%Y%m%d_%H%M") + "_" + slugify(name)
    set_id, k = base, 2
    while os.path.exists(os.path.join(root, set_id)):
        set_id, k = f"{base}_{k}", k + 1
    folder = os.path.join(root, set_id)
    patch_dir = os.path.join(folder, "patches")
    os.makedirs(patch_dir)
    seed = int(seed if seed is not None else secrets.randbelow(2 ** 31))
    rng = random.Random(seed)
    n = len(points)
    order = list(range(n))
    rng.shuffle(order)
    n_overlap = int(round(max(0.0, min(1.0, overlap_frac)) * n)) if len(helpers) > 1 else 0
    overlap_items = set(rng.sample(range(n), n_overlap)) if n_overlap else set()
    try:
        with rasterio.open(ortho_path) as src:
            for i, (pid, x, y) in enumerate(points):
                if cancelled is not None and cancelled():
                    raise InterruptedError("Cancelled")
                side = patch_m / _metres_per_unit(src, y)
                _save_jpeg(_read_square(src, x, y, side, PATCH_PX),
                           os.path.join(patch_dir, f"{i + 1}_p.jpg"))
                _save_jpeg(_read_square(src, x, y, side * context_factor, CONTEXT_PX),
                           os.path.join(patch_dir, f"{i + 1}_c.jpg"))
                if progress is not None:
                    progress(i + 1, n)
            crs = src.crs.to_string() if src.crs else ""
        store = LabelStore(os.path.join(folder, DB_NAME), create=True)
        store.init_set(dict(set_id=set_id, name=name, purpose=purpose, created=time.time(),
                            patch_m=patch_m, context_factor=context_factor, overlap_frac=overlap_frac,
                            seed=seed, ortho_path=os.path.abspath(ortho_path), crs=crs,
                            status="open", blind=purpose == "validation",
                            sample_id=None if sample_id is None else int(sample_id), sample_name=sample_name),
                       classes,
                       [(i + 1, int(pid), float(x), float(y), order[i], int(i in overlap_items))
                        for i, (pid, x, y) in enumerate(points)],
                       helpers)
        store.close()
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return folder


# --- The store ---
class LabelStore:
    """ One task set's database. Thread-safe: the web server calls it from several threads,
    the desktop window from the UI thread. """

    def __init__(self, path, create=False):
        if not create and not os.path.exists(path):
            raise FileNotFoundError(path)
        self.path = path
        self.folder = os.path.dirname(path)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")   # a tag on disk survives a power cut
        self._db.executescript(_SCHEMA)
        self._meta_cache = None

    def close(self):
        with self._lock:
            self._db.close()

    # -- setup --
    def init_set(self, meta, classes, items, helpers):
        with self._lock, self._db:
            for k, v in meta.items():
                self._db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (k, json.dumps(v)))
            self._db.executemany("INSERT INTO classes VALUES (?, ?, ?)",
                                 [(i, n, c) for i, (n, c) in enumerate(classes)])
            self._db.executemany(
                "INSERT INTO items (item_id, point_id, x, y, ord, overlap) VALUES (?, ?, ?, ?, ?, ?)", items)
            for a in helpers:
                self._add_helper(a)
        self._meta_cache = None

    def _add_helper(self, alias):
        alias = alias.strip()
        if not alias:
            raise LabellingError("A helper needs a name.")
        try:
            self._db.execute("INSERT INTO helpers (alias, created) VALUES (?, ?)", (alias, time.time()))
        except sqlite3.IntegrityError:
            raise LabellingError(f"'{alias}' is already a helper in this set.")

    def add_helper(self, alias):
        with self._lock, self._db:
            self._add_helper(alias)

    def rename_helper(self, helper_id, alias):
        with self._lock, self._db:
            try:
                self._db.execute("UPDATE helpers SET alias=? WHERE helper_id=?", (alias.strip(), helper_id))
            except sqlite3.IntegrityError:
                raise LabellingError(f"'{alias}' is already a helper in this set.")

    def reset_pin(self, helper_id):
        """ Lets the helper choose a new PIN and signs out their devices. """
        with self._lock, self._db:
            self._db.execute("UPDATE helpers SET pin_hash=NULL WHERE helper_id=?", (helper_id,))
            self._db.execute("DELETE FROM tokens WHERE helper_id=?", (helper_id,))

    def set_pin(self, helper_id, pin):
        """ The host sets a helper's PIN (they forgot theirs); their devices are signed out. """
        pin = str(pin or "").strip()
        if not re.fullmatch(r"\d{4,8}", pin):
            raise LabellingError("The PIN must be 4 to 8 digits.")
        with self._lock, self._db:
            self._db.execute("UPDATE helpers SET pin_hash=? WHERE helper_id=?",
                             (_hash_pin(pin, self.meta().get("set_id", "")), helper_id))
            self._db.execute("DELETE FROM tokens WHERE helper_id=?", (helper_id,))

    def delete_helper(self, helper_id):
        """ Removes a helper and every tag they made; their points go back to the pool. """
        with self._lock, self._db:
            self._check_writable()
            self._db.execute("DELETE FROM tags WHERE helper_id=?", (helper_id,))
            self._db.execute("DELETE FROM tokens WHERE helper_id=?", (helper_id,))
            self._db.execute("UPDATE items SET claimed_by=NULL, claimed_at=NULL WHERE claimed_by=?", (helper_id,))
            self._db.execute("DELETE FROM helpers WHERE helper_id=?", (helper_id,))

    def reset_helper_tags(self, helper_id):
        """ Discards every tag of one helper (an untrustworthy run) and frees their claims. """
        with self._lock, self._db:
            self._check_writable()
            self._db.execute("DELETE FROM tags WHERE helper_id=?", (helper_id,))
            self._db.execute("UPDATE items SET claimed_by=NULL, claimed_at=NULL WHERE claimed_by=?", (helper_id,))

    # -- meta --
    def meta(self):
        with self._lock:
            if self._meta_cache is None:
                rows = self._db.execute("SELECT key, value FROM meta").fetchall()
                self._meta_cache = {r["key"]: json.loads(r["value"]) for r in rows}
            return dict(self._meta_cache)

    def set_meta(self, **kv):
        with self._lock, self._db:
            for k, v in kv.items():
                self._db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (k, json.dumps(v)))
            self._meta_cache = None

    def classes(self):
        with self._lock:
            return [(r["name"], r["color"]) for r in
                    self._db.execute("SELECT name, color FROM classes ORDER BY idx")]

    def helpers(self):
        with self._lock:
            return [dict(r) for r in self._db.execute(
                "SELECT helper_id, alias, pin_hash IS NOT NULL AS has_pin, last_seen FROM helpers ORDER BY helper_id")]

    def point_ids(self):
        with self._lock:
            return [r[0] for r in self._db.execute("SELECT point_id FROM items")]

    def _check_writable(self):
        st = self.meta().get("status")
        if st == "used":
            raise LabellingError("This set was already used for an accuracy assessment and is locked.", 409)
        if st == "closed":
            raise LabellingError("The host has closed this set.", 409)

    # -- sign-in --
    def login(self, alias, pin):
        """ First sign-in with an alias sets its PIN; later ones must match it. Returns
        (token, helper_id). """
        pin = str(pin or "").strip()
        if not re.fullmatch(r"\d{4,8}", pin):
            raise LabellingError("The PIN must be 4 to 8 digits.")
        with self._lock, self._db:
            row = self._db.execute("SELECT helper_id, pin_hash FROM helpers WHERE alias=?", (alias,)).fetchone()
            if row is None:
                raise LabellingError("That name is not on this set's helper list.", 403)
            salt = self.meta().get("set_id", "")
            h = _hash_pin(pin, salt)
            if row["pin_hash"] is None:
                self._db.execute("UPDATE helpers SET pin_hash=? WHERE helper_id=?", (h, row["helper_id"]))
            elif row["pin_hash"] != h:
                raise LabellingError("Wrong PIN. Ask the host to reset it if you forgot it.", 403)
            token = secrets.token_hex(16)
            self._db.execute("INSERT INTO tokens VALUES (?, ?, ?)", (token, row["helper_id"], time.time()))
            return token, row["helper_id"]

    def helper_for_token(self, token):
        with self._lock:
            row = self._db.execute("SELECT helper_id FROM tokens WHERE token=?", (token or "",)).fetchone()
            if row is None:
                raise LabellingError("Please sign in again.", 401)
            with self._db:
                self._db.execute("UPDATE helpers SET last_seen=? WHERE helper_id=?", (time.time(), row[0]))
            return row[0]

    # -- labelling --
    def _helper_tag_count(self, hid):
        return self._db.execute("SELECT COUNT(DISTINCT item_id) FROM tags WHERE helper_id=?", (hid,)).fetchone()[0]

    def _current_tag(self, item_id, hid):
        r = self._db.execute("SELECT label FROM tags WHERE item_id=? AND helper_id=? ORDER BY tag_id DESC LIMIT 1",
                             (item_id, hid)).fetchone()
        return None if r is None else r[0]

    def next_item(self, hid):
        """ The item this helper should see now, claimed for them, or None when there is
        nothing left for them. """
        with self._lock, self._db:
            self._check_writable()
            now = time.time()
            # 1. their own claim that is still untagged (a reload, or coming back later)
            r = self._db.execute(
                "SELECT item_id FROM items i WHERE claimed_by=? AND NOT EXISTS "
                "(SELECT 1 FROM tags t WHERE t.item_id=i.item_id AND t.helper_id=?) ORDER BY ord LIMIT 1",
                (hid, hid)).fetchone()
            if r is not None:
                self._db.execute("UPDATE items SET claimed_at=? WHERE item_id=?", (now, r[0]))
                return r[0]
            overlap_left = self._db.execute(
                "SELECT item_id FROM items i WHERE overlap=1 AND NOT EXISTS "
                "(SELECT 1 FROM tags t WHERE t.item_id=i.item_id AND t.helper_id=?) ORDER BY ord", (hid,)).fetchall()
            n_items = self._db.execute("SELECT COUNT(*) FROM items").fetchone()[0]
            n_ov = self._db.execute("SELECT COUNT(*) FROM items WHERE overlap=1").fetchone()[0]
            every = max(2, int(round(n_items / n_ov))) if n_ov else 0
            done = self._helper_tag_count(hid)
            # 2. a shared item every `every` tags, so all helpers meet the same ones early
            if overlap_left and every and done % every == every - 1:
                return overlap_left[0][0]
            # 3. the next free pool item (unclaimed, or a claim that lapsed)
            r = self._db.execute(
                "SELECT item_id FROM items i WHERE overlap=0 AND NOT EXISTS "
                "(SELECT 1 FROM tags t WHERE t.item_id=i.item_id) AND "
                "(claimed_by IS NULL OR claimed_by=? OR claimed_at < ?) ORDER BY ord LIMIT 1",
                (hid, now - CLAIM_LEASE_S)).fetchone()
            if r is not None:
                self._db.execute("UPDATE items SET claimed_by=?, claimed_at=? WHERE item_id=?", (hid, now, r[0]))
                return r[0]
            # 4. pool empty: the shared items they have not done yet
            return overlap_left[0][0] if overlap_left else None

    def tag(self, hid, item_id, label, ms=None):
        """ Writes one tag (a new one or a correction) and commits it at once. """
        valid = {n for n, _ in self.classes()} | set(SPECIAL_LABELS)
        if label not in valid:
            raise LabellingError(f"Unknown class '{label}'.")
        with self._lock, self._db:
            self._check_writable()
            r = self._db.execute("SELECT overlap, claimed_by FROM items WHERE item_id=?", (item_id,)).fetchone()
            if r is None:
                raise LabellingError("No such item.", 404)
            if not r["overlap"] and self._current_tag(item_id, hid) is None:
                other = self._db.execute("SELECT 1 FROM tags WHERE item_id=? AND helper_id<>? LIMIT 1",
                                         (item_id, hid)).fetchone()
                if other is not None:
                    raise LabellingError("Someone else already tagged this one.", 409)
            ms = None if ms is None else max(0, min(int(ms), 3_600_000))
            self._db.execute("INSERT INTO tags (item_id, helper_id, label, ts, ms) VALUES (?, ?, ?, ?, ?)",
                             (item_id, hid, label, time.time(), ms))

    def item_info(self, item_id, hid=None):
        with self._lock:
            r = self._db.execute("SELECT item_id, overlap FROM items WHERE item_id=?", (item_id,)).fetchone()
            if r is None:
                raise LabellingError("No such item.", 404)
            return {"item_id": r["item_id"],
                    "current": None if hid is None else self._current_tag(item_id, hid)}

    def history(self, hid, limit=50):
        """ This helper's tagged items, newest first, with their current tag. """
        with self._lock:
            rows = self._db.execute(
                "SELECT item_id, MAX(tag_id) AS last FROM tags WHERE helper_id=? GROUP BY item_id "
                "ORDER BY MIN(tag_id) DESC LIMIT ?", (hid, int(limit))).fetchall()
            return [{"item_id": r["item_id"], "label": self._db.execute(
                "SELECT label FROM tags WHERE tag_id=?", (r["last"],)).fetchone()[0]} for r in rows]

    # -- progress and quality --
    def progress(self, hid=None):
        with self._lock:
            n = self._db.execute("SELECT COUNT(*) FROM items").fetchone()[0]
            done = self._db.execute("SELECT COUNT(DISTINCT item_id) FROM tags").fetchone()[0]
            out = {"total": n, "done": done}
            if hid is not None:
                out["mine"] = self._helper_tag_count(hid)
            return out

    def current_tags(self):
        """ {item_id: {helper_id: label}} of everyone's newest tags. """
        with self._lock:
            rows = self._db.execute(
                "SELECT t.item_id, t.helper_id, t.label FROM tags t JOIN "
                "(SELECT item_id, helper_id, MAX(tag_id) AS m FROM tags GROUP BY item_id, helper_id) l "
                "ON t.tag_id = l.m").fetchall()
        out = {}
        for r in rows:
            out.setdefault(r["item_id"], {})[r["helper_id"]] = r["label"]
        return out

    def helper_stats(self):
        """ Per helper: items tagged, median seconds per tag, share of tags under FAST_TAG_S,
        agreement with the others on items both tagged (None until there are some). """
        cur = self.current_tags()
        with self._lock:
            helpers = self.helpers()
            ms_rows = self._db.execute("SELECT helper_id, ms FROM tags WHERE ms IS NOT NULL").fetchall()
        ms = {}
        for r in ms_rows:
            ms.setdefault(r["helper_id"], []).append(r["ms"] / 1000.0)
        stats = []
        for h in helpers:
            hid = h["helper_id"]
            mine = {i: d[hid] for i, d in cur.items() if hid in d}
            agree = total = 0
            for i, lab in mine.items():
                if lab in SPECIAL_LABELS:
                    continue
                for other, olab in cur[i].items():
                    if other != hid and olab not in SPECIAL_LABELS:
                        total += 1
                        agree += int(olab == lab)
            secs = ms.get(hid, [])
            stats.append({**h, "tagged": len(mine),
                          "median_s": float(np.median(secs)) if secs else None,
                          "fast_share": (sum(s < FAST_TAG_S for s in secs) / len(secs)) if secs else None,
                          "agreement": (agree / total) if total else None, "compared": total})
        return stats

    def results(self):
        """ The reference class each item gets: the label when every helper who tagged it
        agrees, otherwise None with a status. Returns [{point_id, label, status, votes}],
        status one of labelled, disagree, unsure, none, untagged. """
        cur = self.current_tags()
        with self._lock:
            items = self._db.execute("SELECT item_id, point_id FROM items ORDER BY item_id").fetchall()
        out = []
        for it in items:
            votes = list(cur.get(it["item_id"], {}).values())
            real = [v for v in votes if v not in SPECIAL_LABELS]
            if not votes:
                status, label = "untagged", None
            elif not real:
                status, label = ("none" if LABEL_NONE in votes else "unsure"), None
            elif len(set(real)) == 1:
                status, label = "labelled", real[0]   # all agree (an Unsure beside them is fine)
            else:
                status, label = "disagree", None
            out.append({"point_id": it["point_id"], "label": label, "status": status, "votes": votes})
        return out

    def summary(self):
        m = self.meta()
        p = self.progress()
        return {"set_id": m.get("set_id"), "name": m.get("name"), "purpose": m.get("purpose"),
                "status": m.get("status"), "used_note": m.get("used_note"), **p}

    def patch_path(self, item_id, kind):
        return os.path.join(self.folder, "patches", f"{int(item_id)}_{'p' if kind == 'p' else 'c'}.jpg")

    def class_order_for(self, hid=None):
        """ The class buttons in alphabetical order (numbers inside names in numeric order:
        crop 2 before crop 10), the same for every helper. """
        def key(n):
            return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)", n)]
        return sorted((n for n, _ in self.classes()), key=key)


class SetRegistry:
    """ Opens each task set's store once and hands it to the server and the window. """

    def __init__(self, workspace_dir=None):
        self._lock = threading.Lock()
        self._stores = {}
        self.workspace_dir = workspace_dir

    def set_workspace(self, workspace_dir):
        with self._lock:
            if workspace_dir != self.workspace_dir:
                for s in self._stores.values():
                    s.close()
                self._stores = {}
                self.workspace_dir = workspace_dir

    def ids(self):
        return [sid for sid, _ in list_sets(self.workspace_dir)] if self.workspace_dir else []

    def get(self, set_id):
        with self._lock:
            if set_id not in self._stores:
                if not self.workspace_dir or not re.fullmatch(r"[A-Za-z0-9_-]+", set_id or ""):
                    raise LabellingError("No such set.", 404)
                path = os.path.join(labelling_root(self.workspace_dir), set_id, DB_NAME)
                if not os.path.exists(path):
                    raise LabellingError("No such set.", 404)
                self._stores[set_id] = LabelStore(path)
            return self._stores[set_id]

    def forget(self, set_id):
        with self._lock:
            s = self._stores.pop(set_id, None)
            if s is not None:
                s.close()

    def close(self):
        self.set_workspace(None)


def sets_using_points(registry, point_ids):
    """ {set_id: store} of the sets that hold any of these accuracy point ids. """
    want = set(int(p) for p in point_ids)
    out = {}
    for sid in registry.ids():
        st = registry.get(sid)
        if want & set(st.point_ids()):
            out[sid] = st
    return out
