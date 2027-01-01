"""The Field Labeling web server: the labeling page and a small JSON API, served from this
PC to phones and laptops on the same network (LAN, the PC's hotspot or a phone's hotspot).

Every request needs the session's join key (in the link and QR code the window shows), and
every labeling request needs a helper's sign-in token. Helpers are kept per workspace
(one name and PIN for every set), so one sign-in works across sets. Nothing but the
labeling page, its patch images and the API is served.
"""
import os
import secrets
import sys
import threading
import time

from flask import Flask, abort, jsonify, request, send_file, send_from_directory

from obia_fieldlabel import LABEL_NONE, LABEL_UNSURE, LabellingError

DEFAULT_PORT = 8765


def web_dir():
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "fieldlabel_web")


LOOPBACK = ("127.0.0.1", "::1", "localhost")


def create_app(registry, join_key, seen=None):
    """ seen: a dict that gets 'remote' (time.time()) once any device other than this PC
    reaches the server, so the window can tell when no phone gets through. """
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    static = web_dir()

    @app.before_request
    def _note_remote():
        if seen is not None and (request.remote_addr or "") not in LOOPBACK:
            seen["remote"] = time.time()

    @app.errorhandler(LabellingError)
    def _labelling_error(e):
        return jsonify(error=str(e)), e.status

    def need_key():
        if not secrets.compare_digest(request.args.get("k", "") or request.headers.get("X-Join-Key", ""), join_key):
            raise LabellingError("This link is out of date. Scan the QR code on the host PC again.", 403)

    def body():
        return request.get_json(silent=True) or {}

    def token():
        return request.headers.get("X-Token") or request.args.get("t")

    def helper_in(set_id):
        """ (store, this set's helper_id) for the signed-in helper. """
        store, hid, _ = registry.helper_in(set_id, token())
        return store, hid

    def roster():
        r = registry.roster
        if r is None:
            raise LabellingError("No workspace is open on the host PC.", 404)
        return r

    def item_payload(store, hid, item_id):
        if item_id is None:
            return None
        info = store.item_info(item_id, hid)
        info["patch"] = f"img/{item_id}/p"
        info["context"] = f"img/{item_id}/c"
        return info

    def state(store, hid, item_id):
        return {"item": item_payload(store, hid, item_id), "progress": store.progress(hid)}

    @app.after_request
    def _no_cache(resp):
        if request.path.startswith("/api/"):
            resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        return resp

    @app.get("/")
    def index():
        return send_from_directory(static, "index.html")

    @app.get("/static/<path:name>")
    def static_file(name):
        return send_from_directory(static, name)

    @app.get("/api/sets")
    def sets():
        """ The open sets, the workspace's helper names, and (when signed in) how many
        points the helper has tagged in each set. """
        need_key()
        alias = None
        if token():
            try:
                alias = roster().alias_for_token(token())
            except LabellingError:
                alias = None
        out = []
        for sid in registry.ids():
            st = registry.get(sid)
            s = st.summary()
            if s["status"] == "open":
                if alias is not None:
                    hid = st.helper_id_for(alias)
                    s["mine"] = 0 if hid is None else st.progress(hid).get("mine", 0)
                out.append(s)
        r = registry.roster
        return jsonify(sets=out, helpers=r.aliases() if r is not None else [], alias=alias)

    @app.post("/api/login")
    def login_all():
        need_key()
        b = body()
        alias = str(b.get("alias", ""))
        return jsonify(token=roster().login(alias, b.get("pin")), alias=alias)

    @app.post("/api/<set_id>/login")
    def login(set_id):
        """ Sign in and open one set in a single call. The token works in every set. """
        need_key()
        store = registry.get(set_id)
        store._check_writable()
        b = body()
        alias = str(b.get("alias", ""))
        tok = roster().login(alias, b.get("pin"))
        return jsonify(token=tok, **session_info(store, store.ensure_helper(alias)))

    def session_info(store, hid):
        m = store.meta()
        colors = dict(store.classes())
        alias = next(h["alias"] for h in store.helpers() if h["helper_id"] == hid)
        return {"alias": alias, "set": {"name": m.get("name"), "purpose": m.get("purpose"),
                                        "blind": bool(m.get("blind")), "patch_m": m.get("patch_m"),
                                        "context_factor": m.get("context_factor")},
                "classes": [{"name": n, "color": colors.get(n) or "#888888"} for n in store.class_order_for(hid)],
                "special": {"unsure": LABEL_UNSURE, "none": LABEL_NONE}}

    @app.get("/api/<set_id>/me")
    def me(set_id):
        need_key()
        store, hid = helper_in(set_id)
        return jsonify(**session_info(store, hid))

    @app.get("/api/<set_id>/next")
    def next_item(set_id):
        need_key()
        store, hid = helper_in(set_id)
        return jsonify(state(store, hid, store.next_item(hid)))

    @app.post("/api/<set_id>/tag")
    def tag(set_id):
        need_key()
        store, hid = helper_in(set_id)
        b = body()
        try:
            item_id = int(b.get("item_id"))
        except (TypeError, ValueError):
            raise LabellingError("Missing item.")
        store.tag(hid, item_id, str(b.get("label", "")), b.get("ms"))
        return jsonify(state(store, hid, store.next_item(hid)))

    @app.get("/api/<set_id>/history")
    def history(set_id):
        need_key()
        store, hid = helper_in(set_id)
        items = store.history(hid, limit=min(200, int(request.args.get("limit", 50))))
        for it in items:
            it["patch"] = f"img/{it['item_id']}/p"
            it["context"] = f"img/{it['item_id']}/c"
        return jsonify(history=items)

    @app.get("/api/<set_id>/img/<int:item_id>/<kind>")
    def image(set_id, item_id, kind):
        need_key()
        store, _ = helper_in(set_id)
        if kind not in ("p", "c"):
            abort(404)
        path = store.patch_path(item_id, kind)
        if not os.path.exists(path):
            abort(404)
        resp = send_file(path, mimetype="image/jpeg", max_age=3600)
        return resp

    return app


class LabelServer:
    """ The web server on a background thread. start() raises OSError when the port is
    taken; stop() returns once it no longer accepts connections. """

    def __init__(self, registry, port=DEFAULT_PORT, host="0.0.0.0"):
        self.registry = registry
        self.port = int(port)
        self.host = host
        self.join_key = secrets.token_urlsafe(6)
        self._server = None
        self._thread = None
        self._seen = {}
        self.started_at = None

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    @property
    def remote_seen(self):
        """ When a device other than this PC last reached the server (time.time()), or None. """
        return self._seen.get("remote")

    def start(self):
        from waitress.server import create_server
        app = create_app(self.registry, self.join_key, self._seen)
        self.started_at = time.time()
        self._server = create_server(app, host=self.host, port=self.port, threads=8,
                                     ident="Lite Classify", channel_timeout=60)
        self.port = self._server.effective_port
        self._thread = threading.Thread(target=self._run, name="fieldlabel-server", daemon=True)
        self._thread.start()

    def _run(self):
        try:
            self._server.run()
        except Exception:
            pass   # closing the sockets in stop() ends run() with an error on some platforms

    def stop(self):
        if self._server is not None:
            # Closing only the listening socket would leave waitress's worker threads and
            # open connections behind: stop the workers and close every channel, which ends
            # the loop in _run().
            from waitress import wasyncore
            try:
                self._server.task_dispatcher.shutdown(timeout=2)
            except Exception:
                pass
            try:
                wasyncore.close_all(getattr(self._server, "_map", None) or getattr(self._server, "map"))
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._server = self._thread = None

    def url(self, address):
        return f"http://{address}:{self.port}/?k={self.join_key}"
