"""Field Labeling window (Tools > Field Labeling, or the button on the Accuracy tab):
turns accuracy points into a task set, runs the web server that helpers open on their
phones or laptops, shows who has tagged what, and pulls the finished labels back into the
Accuracy tab.

The server keeps running while this window is closed; it stops when Stop is pressed or
Lite Classify closes.
"""
import os
import threading
import time

from PySide6.QtCore import QObject, QSettings, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView,
                               QInputDialog, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
                               QProgressDialog, QPushButton, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

import app_info
import obia_fieldlabel as fl
import obia_hotspot as hs

REFRESH_MS = 3000
NO_HELPER_HINT_S = 60   # no phone has reached the server this long after it started: suggest the hotspot


def local_addresses():
    """ [(address, interface name)] of this PC's IPv4 addresses that phones could reach,
    the Windows Mobile Hotspot (192.168.137.1) and private LAN addresses first. """
    try:
        from PySide6.QtNetwork import QAbstractSocket, QNetworkInterface
    except ImportError:
        return []
    out = []
    for iface in QNetworkInterface.allInterfaces():
        flags = iface.flags()
        if not (flags & QNetworkInterface.IsUp) or (flags & QNetworkInterface.IsLoopBack):
            continue
        for entry in iface.addressEntries():
            ip = entry.ip()
            if ip.protocol() != QAbstractSocket.IPv4Protocol:
                continue
            a = ip.toString()
            if a.startswith("169.254."):
                continue
            out.append((a, iface.humanReadableName()))

    def rank(item):
        a = item[0]
        if a.startswith("192.168.137."):
            return 0
        if a.startswith(("192.168.", "10.")) or a.startswith(tuple(f"172.{i}." for i in range(16, 32))):
            return 1
        return 2
    return sorted(out, key=rank)


def qr_pixmap(text, size=200):
    """ The QR code for text as a QPixmap, drawn from segno's module matrix. """
    try:
        import segno
    except ImportError:
        return None
    qr = segno.make(text, error="m")
    rows = [list(r) for r in qr.matrix]
    n = len(rows)
    border = 3
    total = n + 2 * border
    scale = max(1, size // total)
    img = QImage(total * scale, total * scale, QImage.Format_RGB32)
    img.fill(QColor("white"))
    p = QPainter(img)
    for y, row in enumerate(rows):
        for x, v in enumerate(row):
            if v:
                p.fillRect((x + border) * scale, (y + border) * scale, scale, scale, QColor("black"))
    p.end()
    return QPixmap.fromImage(img)


class HotspotCall(QObject):
    """ Runs one obia_hotspot call on a plain thread (each takes a few seconds) and reports
    back on the UI thread: done(action, status dict or None, error text). """
    done = Signal(str, object, str)

    def run(self, action, fn, *args):
        def work():
            try:
                self.done.emit(action, fn(*args), "")
            except Exception as e:
                self.done.emit(action, None, str(e))
        threading.Thread(target=work, name=f"hotspot-{action}", daemon=True).start()


class PatchWorker(QObject):
    """ Cuts a new set's patches off the UI thread. """
    progress = Signal(int, int)
    finished = Signal(str)
    failed = Signal(str)

    def __init__(self, kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.cancel = False

    def run(self):
        try:
            folder = fl.create_set(progress=lambda i, n: self.progress.emit(i, n),
                                   cancelled=lambda: self.cancel, **self.kwargs)
            self.finished.emit(folder)
        except InterruptedError:
            self.failed.emit("")
        except Exception as e:
            self.failed.emit(str(e))


class NewSetDialog(QDialog):
    def __init__(self, parent, n_all, n_unlabelled, default_name, sample_name="", helpers=None):
        super().__init__(parent)
        self.setWindowTitle("New Field Labeling Set")
        form = QFormLayout(self)
        self.name_edit = QLineEdit(default_name)
        form.addRow("Name:", self.name_edit)
        src = QLabel(sample_name)
        src.setToolTip("The validation set selected on the Accuracy tab. Pull fills only this set.")
        form.addRow("From:", src)
        self.points_combo = QComboBox()
        self.points_combo.addItem(f"Unlabeled points ({n_unlabelled})", "unlabelled")
        self.points_combo.addItem(f"All points ({n_all})", "all")
        if n_unlabelled == 0:
            self.points_combo.setCurrentIndex(1)
        form.addRow("Points:", self.points_combo)
        self.patch_spin = QDoubleSpinBox()
        self.patch_spin.setRange(1.0, 200.0)
        self.patch_spin.setDecimals(1)
        self.patch_spin.setValue(10.0)
        self.patch_spin.setSuffix(" m")
        self.patch_spin.setToolTip("Side of the square helpers judge, centered on the point")
        form.addRow("Patch size:", self.patch_spin)
        self.context_spin = QDoubleSpinBox()
        self.context_spin.setRange(2.0, 30.0)
        self.context_spin.setDecimals(0)
        self.context_spin.setValue(6.0)
        self.context_spin.setSuffix(" × patch")
        self.context_spin.setToolTip("How far the zoomed-out context view reaches")
        form.addRow("Context view:", self.context_spin)
        self.helpers_edit = QPlainTextEdit("\n".join(helpers or [f"Checker {i}" for i in range(1, 4)]))
        self.helpers_edit.setFixedHeight(96)
        self.helpers_edit.setToolTip("One helper per line. Helpers are shared by every set in this workspace: "
                                     "new names are added to the list, and a helper signs in once with one "
                                     "PIN for all sets.")
        form.addRow("Helpers:", self.helpers_edit)
        self.overlap_spin = QSpinBox()
        self.overlap_spin.setRange(0, 100)
        self.overlap_spin.setValue(10)
        self.overlap_spin.setSuffix(" %")
        self.overlap_spin.setToolTip("Share of points every helper labels, to measure agreement between them")
        form.addRow("Shared points:", self.overlap_spin)
        note = QLabel("Validation sets are blind: helpers see the orthomosaic only, never the map. A set "
                      "is locked once its labels are used in an accuracy assessment.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #666; font-size: 10.5px;")
        form.addRow(note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Create Set")
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def helpers(self):
        seen, out = set(), []
        for line in self.helpers_edit.toPlainText().splitlines():
            a = line.strip()
            if a and a not in seen:
                seen.add(a)
                out.append(a)
        return out

    def _accept(self):
        if not self.name_edit.text().strip():
            QMessageBox.warning(self, "New Set", "Give the set a name.")
            return
        if not self.helpers():
            QMessageBox.warning(self, "New Set", "Add at least one helper.")
            return
        self.accept()


class FieldLabelWindow(QDialog):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.registry = main.fieldlabel_registry
        self.setWindowTitle("Field Labeling")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.resize(980, 720)
        self._thread = None
        self._worker = None
        self._prog = None

        root = QVBoxLayout(self)

        # --- server ---
        srv_box = QGroupBox("Server")
        srv = QHBoxLayout(srv_box)
        left = QVBoxLayout()
        row = QHBoxLayout()
        row.addWidget(QLabel("Port:"))
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1024, 65535)
        from obia_fieldlabel_server import DEFAULT_PORT
        self.port_spin.setValue(DEFAULT_PORT)
        row.addWidget(self.port_spin)
        self.start_btn = QPushButton("Start Server")
        self.start_btn.setMinimumWidth(130)
        self.start_btn.clicked.connect(self.toggle_server)
        row.addWidget(self.start_btn)
        row.addStretch()
        left.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("Address:"))
        self.addr_combo = QComboBox()
        self.addr_combo.setToolTip("The network helpers join. 192.168.137.1 is this PC's own Windows hotspot.")
        self.addr_combo.currentIndexChanged.connect(self._update_link)
        row.addWidget(self.addr_combo, 1)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setToolTip("Look again for this PC's network addresses (after joining a hotspot)")
        refresh_btn.clicked.connect(self._fill_addresses)
        row.addWidget(refresh_btn)
        left.addLayout(row)
        self.link_edit = QLineEdit()
        self.link_edit.setReadOnly(True)
        self.link_edit.setPlaceholderText("Start the server to get the link")
        row = QHBoxLayout()
        row.addWidget(self.link_edit, 1)
        self.copy_btn = QPushButton("Copy")
        self.copy_btn.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.link_edit.text()))
        row.addWidget(self.copy_btn)
        self.open_btn = QPushButton("Open")
        self.open_btn.setToolTip("Open the labeling page in this PC's browser")
        self.open_btn.clicked.connect(self._open_local)
        row.addWidget(self.open_btn)
        left.addLayout(row)

        # This PC's own hotspot: the way around Wi-Fi that keeps devices apart, and for the field.
        st = self._settings()
        row = QHBoxLayout()
        row.addWidget(QLabel("Hotspot:"))
        self.hs_ssid_edit = QLineEdit(st.value("fieldlabel/hotspot_ssid", "") or hs.default_ssid())
        self.hs_ssid_edit.setPlaceholderText("Name")
        self.hs_ssid_edit.setToolTip("The Wi-Fi name helpers see. Also saved as this PC's Windows hotspot "
                                     "name (Settings › Network & internet › Mobile hotspot).")
        row.addWidget(self.hs_ssid_edit, 1)
        self.hs_pass_edit = QLineEdit(st.value("fieldlabel/hotspot_pass", "") or hs.default_passphrase())
        self.hs_pass_edit.setPlaceholderText("Password (8+ characters)")
        self.hs_pass_edit.setToolTip("Helpers scan the Wi-Fi code instead of typing it")
        row.addWidget(self.hs_pass_edit, 1)
        self.hs_band_combo = QComboBox()
        for label, value in hs.BANDS:
            self.hs_band_combo.addItem(label, value)
        self.hs_band_combo.setCurrentIndex(max(0, self.hs_band_combo.findData(
            st.value("fieldlabel/hotspot_band", "Auto"))))
        self.hs_band_combo.setToolTip("Choose 2.4 GHz if some phones do not see the hotspot")
        row.addWidget(self.hs_band_combo)
        self.hs_btn = QPushButton("Start Hotspot")
        self.hs_btn.setMinimumWidth(130)
        self.hs_btn.setToolTip("Turn on this PC's Windows hotspot so helpers can join it directly, with or "
                               "without internet")
        self.hs_btn.clicked.connect(self.toggle_hotspot)
        row.addWidget(self.hs_btn)
        left.addLayout(row)
        self.hs_status = QLabel("")
        self.hs_status.setWordWrap(True)
        self.hs_status.setStyleSheet("color: #666; font-size: 10.5px;")
        left.addWidget(self.hs_status)

        self.server_hint = QLabel(
            "Helpers join the same Wi-Fi or hotspot as this PC, then scan the page code. Some Wi-Fi "
            "networks keep devices apart; then start the hotspot and have helpers scan the Wi-Fi code first.")
        self.server_hint.setWordWrap(True)
        self.server_hint.setStyleSheet("color: #666; font-size: 10.5px;")
        left.addWidget(self.server_hint)
        self.no_helper_hint = QLabel("")
        self.no_helper_hint.setWordWrap(True)
        self.no_helper_hint.setStyleSheet("color: #a35a00; font-size: 11px; font-weight: 600;")
        self.no_helper_hint.hide()
        left.addWidget(self.no_helper_hint)
        left.addStretch()
        srv.addLayout(left, 1)

        def qr_box(caption):
            col = QVBoxLayout()
            cap = QLabel(caption)
            cap.setAlignment(Qt.AlignCenter)
            cap.setStyleSheet("font-weight: 600;")
            col.addWidget(cap)
            lab = QLabel()
            lab.setFixedSize(190, 190)
            lab.setAlignment(Qt.AlignCenter)
            lab.setStyleSheet("background: #f2f2f2; border-radius: 6px; color: #888;")
            col.addWidget(lab)
            sub = QLabel("")
            sub.setAlignment(Qt.AlignCenter)
            sub.setWordWrap(True)
            sub.setFixedWidth(190)
            sub.setStyleSheet("color: #666; font-size: 10.5px;")
            col.addWidget(sub)
            col.addStretch()
            box = QWidget()
            box.setLayout(col)
            return box, lab, sub, cap
        self.hs_qr_box, self.hs_qr_label, self.hs_qr_sub, _ = qr_box("1. Join the hotspot")
        self.hs_qr_box.hide()
        srv.addWidget(self.hs_qr_box)
        self.qr_box, self.qr_label, self.qr_sub, self.qr_caption = qr_box("Open the labeling page")
        self.qr_label.setText("QR code")
        srv.addWidget(self.qr_box)
        root.addWidget(srv_box)

        self._hs_call = HotspotCall()
        self._hs_call.done.connect(self._hotspot_done)
        self._hs_state = None          # Windows' hotspot state as last read
        self._hs_busy = False
        self.started_hotspot = False   # turned on from here: turned off again when Lite Classify closes
        self._want_hotspot_addr = False
        self._addr_list = None

        # --- sets ---
        sets_box = QGroupBox("Task Sets")
        sl = QVBoxLayout(sets_box)
        self.sets_table = QTableWidget(0, 6)
        self.sets_table.setHorizontalHeaderLabels(["Set", "Points", "Done", "Agreed", "Need review", "Status"])
        hh = self.sets_table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        self.sets_table.verticalHeader().setVisible(False)
        self.sets_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.sets_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.sets_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.sets_table.itemSelectionChanged.connect(self._on_set_selected)
        sl.addWidget(self.sets_table)
        row = QHBoxLayout()
        self.new_btn = QPushButton("New Set from Validation Set…")
        self.new_btn.clicked.connect(self.new_set)
        self.pull_btn = QPushButton("Pull Labels into Accuracy Tab")
        self.pull_btn.setToolTip("Copy agreed labels to the matching points on the Accuracy tab. Points "
                                 "helpers disagree on, or marked Unsure, stay unassigned for you to decide.")
        self.pull_btn.clicked.connect(self.pull_labels)
        self.close_btn = QPushButton("Close Set")
        self.close_btn.setToolTip("Stop accepting tags for this set (helpers see it as closed)")
        self.close_btn.clicked.connect(self.toggle_closed)
        self.folder_btn = QPushButton("Open Folder")
        self.folder_btn.clicked.connect(self._open_folder)
        for b in (self.new_btn, self.pull_btn, self.close_btn, self.folder_btn):
            row.addWidget(b)
        row.addStretch()
        sl.addLayout(row)
        root.addWidget(sets_box, 1)

        # --- helpers ---
        hb = QGroupBox("Helpers (shared by every set; numbers are for the selected set)")
        hl = QVBoxLayout(hb)
        self.helpers_table = QTableWidget(0, 7)
        self.helpers_table.setHorizontalHeaderLabels(
            ["Helper", "Tagged", "Median s / tag", f"Under {fl.FAST_TAG_S:g} s", "Agreement", "Last seen", "PIN set"])
        hh = self.helpers_table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        self.helpers_table.verticalHeader().setVisible(False)
        self.helpers_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.helpers_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.helpers_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.helpers_table.setToolTip("Agreement: how often this helper matches the others on points both "
                                      "tagged. A very short median time or many tags under a second suggests "
                                      "guessing.")
        hl.addWidget(self.helpers_table)
        row = QHBoxLayout()
        b = QPushButton("Add Helper…")
        b.clicked.connect(self.add_helper)
        row.addWidget(b)
        b = QPushButton("Rename…")
        b.clicked.connect(self.rename_helper)
        row.addWidget(b)
        b = QPushButton("Set PIN…")
        b.setToolTip("Give a helper who forgot their PIN a new one (or let them choose one at their next "
                     "sign-in); their tags are kept")
        b.clicked.connect(self.set_pin)
        row.addWidget(b)
        b = QPushButton("Discard Tags…")
        b.setToolTip("Delete every tag of this helper in the selected set, for example after guessing; "
                     "their points go back to the pool")
        b.clicked.connect(self.discard_tags)
        row.addWidget(b)
        b = QPushButton("Remove Helper…")
        b.setToolTip("Remove this helper from the workspace, with their tags in every set not yet used")
        b.clicked.connect(self.remove_helper)
        row.addWidget(b)
        row.addStretch()
        hl.addLayout(row)
        root.addWidget(hb, 1)

        self.timer = QTimer(self)
        self.timer.setInterval(REFRESH_MS)
        self.timer.timeout.connect(self.refresh)
        self.timer.timeout.connect(self._watch_network)
        self._fill_addresses()
        self._sync_server_ui()
        self._sync_hotspot_ui()

    @staticmethod
    def _settings():
        return QSettings(app_info.APP_AUTHOR, app_info.APP_NAME)

    # --- lifecycle ---
    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()
        self.timer.start()
        if not self._hs_busy:
            self._hs_busy = True
            self.hs_status.setText("Checking this PC's hotspot…")
            self._hs_call.run("status", hs.status)

    def hideEvent(self, e):
        self.timer.stop()
        super().hideEvent(e)

    @property
    def server(self):
        return self.main.fieldlabel_server

    # --- server ---
    def _fill_addresses(self, addrs=None):
        cur = self.addr_combo.currentData()
        addrs = local_addresses() if addrs is None else addrs
        self._addr_list = addrs
        self.addr_combo.blockSignals(True)
        self.addr_combo.clear()
        for a, name in addrs:
            self.addr_combo.addItem(f"{a}  ({name})", a)
        if self.addr_combo.count() == 0:
            self.addr_combo.addItem("127.0.0.1  (this PC only: not connected to a network)", "127.0.0.1")
        i = self.addr_combo.findData(cur)
        self.addr_combo.setCurrentIndex(max(0, i))
        self.addr_combo.blockSignals(False)
        self._update_link()

    def toggle_server(self):
        if self.server is not None and self.server.running:
            self.main.stop_fieldlabel_server()
        else:
            self.registry.set_workspace(self.main.workspace_dir)
            from obia_fieldlabel_server import LabelServer
            srv = LabelServer(self.registry, port=self.port_spin.value())
            try:
                srv.start()
            except OSError as e:
                QMessageBox.warning(self, "Field Labeling",
                                    f"Could not start on port {self.port_spin.value()} ({e}). "
                                    "Another program may be using it: choose another port.")
                return
            self.main.fieldlabel_server = srv
            print(f"Field Labeling server started: {srv.url(self.addr_combo.currentData())}")
        self._sync_server_ui()

    def _sync_server_ui(self):
        on = self.server is not None and self.server.running
        self.start_btn.setText("Stop Server" if on else "Start Server")
        self.port_spin.setEnabled(not on)
        self.copy_btn.setEnabled(on)
        self.open_btn.setEnabled(on)
        self._update_link()

    def _update_link(self):
        on = self.server is not None and self.server.running
        if not on:
            self.link_edit.clear()
            self.qr_label.setPixmap(QPixmap())
            self.qr_label.setText("Server stopped")
            return
        url = self.server.url(self.addr_combo.currentData())
        self.link_edit.setText(url)
        pm = qr_pixmap(url, 186)
        if pm is not None:
            self.qr_label.setPixmap(pm)
        else:
            self.qr_label.setText("Install segno for a QR code")

    def _open_local(self):
        if self.server is not None and self.server.running:
            QDesktopServices.openUrl(QUrl(self.server.url("127.0.0.1")))

    # --- hotspot ---
    def _hotspot_on(self):
        return bool(self._hs_state) and self._hs_state.get("state") == "On"

    def toggle_hotspot(self):
        if self._hs_busy:
            return
        if self._hotspot_on():
            self._hs_busy = True
            self.hs_status.setText("Turning the hotspot off…")
            self._sync_hotspot_ui()
            self._hs_call.run("stop", hs.stop)
            return
        ssid, pw = self.hs_ssid_edit.text().strip(), self.hs_pass_edit.text()
        problem = hs.check_settings(ssid, pw)
        if problem:
            QMessageBox.warning(self, "Hotspot", problem)
            return
        band = self.hs_band_combo.currentData()
        st = self._settings()
        st.setValue("fieldlabel/hotspot_ssid", ssid)
        st.setValue("fieldlabel/hotspot_pass", pw)
        st.setValue("fieldlabel/hotspot_band", band)
        self._hs_busy = True
        self.hs_status.setText("Starting the hotspot… (this takes a few seconds)")
        self._sync_hotspot_ui()
        self._hs_call.run("start", hs.start, ssid, pw, band)

    def _hotspot_done(self, action, state, error):
        self._hs_busy = False
        if error:
            if action == "status":
                self._hs_state = None
                self.hs_status.setText("Could not read this PC's hotspot: " + error)
            else:
                self.hs_status.setText(error)
                QMessageBox.warning(self, "Hotspot", error + "\n\nYou can also turn it on in Windows: Settings › "
                                    "Network & internet › Mobile hotspot, or use a phone's hotspot that this "
                                    "PC and the helpers join.")
            self._sync_hotspot_ui()
            return
        self._hs_state = state
        if action == "start":
            self.started_hotspot = True
            self._want_hotspot_addr = True   # select its address once Windows gives it one
            self._fast_address_watch(15)
        elif action == "stop":
            self.started_hotspot = False
            self._fast_address_watch(5)
        elif action == "status" and self._hotspot_on():
            # Already on (from Windows or an earlier session): show what Windows has.
            self.hs_ssid_edit.setText(state.get("ssid") or self.hs_ssid_edit.text())
            self.hs_pass_edit.setText(state.get("passphrase") or self.hs_pass_edit.text())
            self.hs_band_combo.setCurrentIndex(max(0, self.hs_band_combo.findData(state.get("band") or "Auto")))
        self._sync_hotspot_ui()

    def _sync_hotspot_ui(self):
        s = self._hs_state
        on = self._hotspot_on()
        supported = s is None or s.get("supported", True)
        self.hs_btn.setText("Stop Hotspot" if on else "Start Hotspot")
        self.hs_btn.setEnabled(not self._hs_busy and supported)
        for w in (self.hs_ssid_edit, self.hs_pass_edit, self.hs_band_combo):
            w.setEnabled(not on and not self._hs_busy)
        if not self._hs_busy and s is not None:
            if not supported:
                self.hs_status.setText("This PC cannot run a Windows hotspot (no supported Wi-Fi adapter, or "
                                       "Wi-Fi is off). Use a phone's hotspot that this PC and the helpers join.")
            elif on:
                n, mx = s.get("clients", 0), s.get("max_clients", 0)
                self.hs_status.setText(f"Hotspot on: {n} of {mx} devices joined. Helpers scan the Wi-Fi code, "
                                       "then the page code.")
            else:
                self.hs_status.setText("Hotspot off. Start it when helpers cannot reach this PC over Wi-Fi.")
        if on:
            ssid, pw = s.get("ssid") or "", s.get("passphrase") or ""
            pm = qr_pixmap(hs.wifi_qr_text(ssid, pw), 186)
            if pm is not None:
                self.hs_qr_label.setPixmap(pm)
            else:
                self.hs_qr_label.setText("Install segno for a QR code")
            self.hs_qr_sub.setText(f"{ssid}\npassword: {pw}")
            self.hs_qr_box.show()
            self.qr_caption.setText("2. Open the labeling page")
        else:
            self.hs_qr_box.hide()
            self.qr_caption.setText("Open the labeling page")

    def _fast_address_watch(self, seconds):
        """ Look for address changes every second for a while (a new hotspot takes a few seconds
        to get its address), on top of the regular refresh. """
        for i in range(1, seconds + 1):
            QTimer.singleShot(i * 1000, self._watch_network)

    def _watch_network(self):
        """ Refills Address when this PC's addresses change (a hotspot turned on or off, Wi-Fi
        joined), and shows the hint when no phone gets through. """
        addrs = local_addresses()
        if addrs != self._addr_list:
            self._fill_addresses(addrs)
        if self._want_hotspot_addr:
            i = next((k for k in range(self.addr_combo.count())
                      if str(self.addr_combo.itemData(k)).startswith("192.168.137.")), -1)
            if i >= 0:
                self.addr_combo.setCurrentIndex(i)
                self._want_hotspot_addr = False
        self._update_no_helper_hint()

    def _update_no_helper_hint(self):
        srv = self.server
        show = (srv is not None and srv.running and srv.remote_seen is None and srv.started_at is not None
                and time.time() - srv.started_at > NO_HELPER_HINT_S)
        if show:
            if self._hotspot_on():
                ssid = (self._hs_state or {}).get("ssid", "")
                self.no_helper_hint.setText(
                    f"No phone has reached this PC yet. Check that helpers joined “{ssid}” (Wi-Fi code), "
                    "then scanned the page code, and that Windows Firewall allows Lite Classify.")
            else:
                self.no_helper_hint.setText(
                    "No phone has reached this PC yet. If the link does not open on their phones, this Wi-Fi "
                    "may keep devices apart: click Start Hotspot, and have helpers scan the Wi-Fi code first.")
        self.no_helper_hint.setVisible(show)

    def stop_own_hotspot(self):
        """ When Lite Classify closes: turns off a hotspot it turned on. """
        if self.started_hotspot:
            try:
                hs.stop()
            except Exception:
                pass
            self.started_hotspot = False

    # --- sets ---
    def _selected_set(self):
        rows = self.sets_table.selectionModel().selectedRows()
        if not rows:
            return None, None
        sid = self.sets_table.item(rows[0].row(), 0).data(Qt.UserRole)
        try:
            return sid, self.registry.get(sid)
        except fl.LabellingError:
            return None, None

    def refresh(self):
        self.registry.set_workspace(self.main.workspace_dir)
        sel, _ = self._selected_set()
        ids = self.registry.ids()
        self.sets_table.blockSignals(True)
        self.sets_table.setRowCount(len(ids))
        for r, sid in enumerate(ids):
            st = self.registry.get(sid)
            s = st.summary()
            res = st.results()
            agreed = sum(1 for x in res if x["status"] == "labelled")
            review = sum(1 for x in res if x["status"] in ("disagree", "unsure", "none"))
            status = {"open": "Open", "closed": "Closed", "used": "Used"}.get(s["status"], s["status"])
            if s["status"] == "used" and s.get("used_note"):
                status = f"Used ({s['used_note']})"
            vals = [s["name"], s["total"], s["done"], agreed, review, status]
            used = s["status"] == "used"
            src = st.meta().get("sample_name")
            for c, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if c == 0:
                    it.setData(Qt.UserRole, sid)
                    it.setToolTip(sid + (f"\nFrom validation set: {src}" if src else ""))
                elif c < 5:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if used:   # labels already scored or used as training: grayed, cannot be pulled
                    it.setForeground(QColor("#9a9a9a"))
                    it.setToolTip(it.toolTip() + "\nUsed: its labels are already in, so it cannot be pulled again.")
                self.sets_table.setItem(r, c, it)
        self.sets_table.blockSignals(False)
        row = ids.index(sel) if sel in ids else (len(ids) - 1 if ids else -1)
        if row >= 0:
            self.sets_table.selectRow(row)
        self._on_set_selected()
        has_ws = bool(self.main.workspace_dir)
        self.new_btn.setEnabled(has_ws)
        if self.server is not None and self.server.running:
            self.registry.set_workspace(self.main.workspace_dir)

    def _on_set_selected(self):
        sid, st = self._selected_set()
        for b in (self.pull_btn, self.close_btn, self.folder_btn):
            b.setEnabled(st is not None)
        if st is not None:
            status = st.meta().get("status")
            self.close_btn.setText("Reopen Set" if status == "closed" else "Close Set")
            self.close_btn.setEnabled(status != "used")
            self.pull_btn.setEnabled(status != "used")
        keep = self._selected_alias()
        roster = self.registry.roster
        people = roster.helpers() if roster is not None else []
        stats = {h["alias"]: h for h in st.helper_stats()} if st is not None else {}
        self.helpers_table.setRowCount(len(people))
        now = time.time()
        for r, p in enumerate(people):
            h = stats.get(p["alias"])
            seen = max(p["last_seen"] or 0, (h or {}).get("last_seen") or 0)
            ago = "never"
            if seen:
                d = now - seen
                ago = "online" if d < 30 else (f"{int(d // 60)} min ago" if d < 3600 else
                                               time.strftime("%d %b %H:%M", time.localtime(seen)))
            if h is None:
                vals = [p["alias"], 0, "", "", "", ago, "yes" if p["has_pin"] else "no"]
            else:
                vals = [p["alias"], h["tagged"],
                        "" if h["median_s"] is None else f"{h['median_s']:.1f}",
                        "" if h["fast_share"] is None else f"{100 * h['fast_share']:.0f}%",
                        "" if h["agreement"] is None else f"{100 * h['agreement']:.0f}% of {h['compared']}",
                        ago, "yes" if p["has_pin"] else "no"]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if c == 0:
                    it.setData(Qt.UserRole, p["alias"])
                elif c < 5:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.helpers_table.setItem(r, c, it)
            suspicious = h is not None and (
                (h["median_s"] is not None and h["tagged"] >= 20 and h["median_s"] < 1.5)
                or (h["fast_share"] is not None and h["tagged"] >= 20 and h["fast_share"] > 0.3))
            if suspicious:
                for c in (2, 3):
                    self.helpers_table.item(r, c).setForeground(QColor("#c0392b"))
                self.helpers_table.item(r, 0).setToolTip("Very fast tagging: check this helper's work")
            if p["alias"] == keep:
                self.helpers_table.selectRow(r)

    def new_set(self):
        m = self.main
        sample = m.engine.accuracy_sample()
        gdf = m._acc_points()
        if not m.workspace_dir or m.engine.ortho_path is None:
            QMessageBox.information(self, "Field Labeling", "Load an orthomosaic first.")
            return
        if sample is None or gdf is None or len(gdf) == 0:
            QMessageBox.information(self, "Field Labeling",
                                    "Generate a validation set on the Accuracy tab first, and select it. "
                                    "A labeling set is made from the selected validation set.")
            return
        if sample.get("scored_in") or sample.get("promoted"):
            QMessageBox.information(self, "Field Labeling",
                                    f"{sample['name']} was already scored or used as training, so its labels "
                                    "are already in. Generate a fresh validation set to label.")
            return
        if not m.classes:
            QMessageBox.information(self, "Field Labeling", "Define the classes first.")
            return
        n_un = int(gdf["reference_class"].isna().sum())
        n_sets = len(self.registry.ids())
        roster = self.registry.roster
        dlg = NewSetDialog(self, len(gdf), n_un, f"{sample['name']} labeling", sample["name"],
                           helpers=roster.aliases() if roster is not None else None)
        if dlg.exec() != QDialog.Accepted:
            return
        sub = gdf if dlg.points_combo.currentData() == "all" else gdf[gdf["reference_class"].isna()]
        if len(sub) == 0:
            QMessageBox.information(self, "Field Labeling", "There are no points to put in the set.")
            return
        in_use = set()
        for sid in self.registry.ids():
            st = self.registry.get(sid)
            if st.meta().get("status") != "used":
                in_use |= set(st.point_ids())
        clash = in_use & set(int(p) for p in sub["point_id"])
        if clash and QMessageBox.question(
                self, "Field Labeling",
                f"{len(clash)} of these points are already in another open set. Put them in this set too?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        m._ensure_workspace_dir()
        self.registry.set_workspace(m.workspace_dir)
        for a in dlg.helpers():
            try:
                self.registry.roster.ensure(a)
            except fl.LabellingError:
                pass
        points = [(int(r.point_id), float(r.geometry.x), float(r.geometry.y)) for r in sub.itertuples()]
        classes = [(n, d["color"].name()) for n, d in m.classes.items()]
        kwargs = dict(workspace_dir=m.workspace_dir, name=dlg.name_edit.text().strip(), points=points,
                      classes=classes, ortho_path=m.engine.ortho_path, helpers=dlg.helpers(),
                      patch_m=dlg.patch_spin.value(), context_factor=dlg.context_spin.value(),
                      overlap_frac=dlg.overlap_spin.value() / 100.0,
                      sample_id=sample["id"], sample_name=sample["name"])
        prog = QProgressDialog("Cutting image patches…", "Cancel", 0, len(points), self)
        prog.setWindowTitle("New Field Labeling Set")
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        self._prog, self._new_name, self._new_n = prog, kwargs["name"], len(points)
        self._worker = PatchWorker(kwargs)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        # Bound methods of this window, so Qt delivers them on the UI thread.
        self._worker.progress.connect(self._on_patch_progress)
        self._worker.finished.connect(self._on_set_created)
        self._worker.failed.connect(self._on_set_failed)
        prog.canceled.connect(self._cancel_new_set)
        self._thread.start()

    def _on_patch_progress(self, i, n):
        if self._prog is not None:
            self._prog.setValue(i)

    def _cancel_new_set(self):
        if self._worker is not None:
            self._worker.cancel = True

    def _end_new_set(self):
        if self._prog is not None:
            self._prog.close()
            self._prog = None
        self._thread.quit()
        self._thread.wait(5000)

    def _on_set_created(self, folder):
        self._end_new_set()
        print(f"Field Labeling: set '{self._new_name}' created with {self._new_n} points ({folder}).")
        self.refresh()
        self.sets_table.selectRow(self.sets_table.rowCount() - 1)

    def _on_set_failed(self, msg):
        self._end_new_set()
        if msg:
            QMessageBox.critical(self, "New Set", f"Could not create the set:\n{msg}")

    def pull_labels(self):
        sid, st = self._selected_set()
        if st is None or st.meta().get("status") == "used":
            return
        n_set, n_kept, n_missing, review = self.main.apply_fieldlabel_results(st)
        msg = f"{n_set} label(s) copied to the Accuracy tab."
        if n_kept:
            msg += f" {n_kept} point(s) already had a class there and were left as they are."
        if n_missing:
            msg += f" {n_missing} point(s) are no longer in their validation set (it was deleted or edited)."
        if review:
            msg += (f" {review} point(s) need your decision (helpers disagreed or were unsure); they stay "
                    "unassigned on the Accuracy tab.")
        QMessageBox.information(self, "Pull Labels", msg)
        self.refresh()

    def toggle_closed(self):
        sid, st = self._selected_set()
        if st is None:
            return
        status = st.meta().get("status")
        if status == "used":
            return
        st.set_meta(status="open" if status == "closed" else "closed")
        self.refresh()

    def _open_folder(self):
        sid, st = self._selected_set()
        if st is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(st.folder))

    # --- helpers (one list per workspace) ---
    def _selected_alias(self):
        rows = self.helpers_table.selectionModel().selectedRows()
        if not rows:
            return None
        it = self.helpers_table.item(rows[0].row(), 0)
        return None if it is None else it.data(Qt.UserRole)

    def _need_alias(self, title):
        alias = self._selected_alias()
        if alias is None:
            QMessageBox.information(self, title, "Select a helper first.")
        return alias

    def add_helper(self):
        self.registry.set_workspace(self.main.workspace_dir)
        roster = self.registry.roster
        if roster is None:
            QMessageBox.information(self, "Add Helper", "Load an orthomosaic first.")
            return
        name, ok = QInputDialog.getText(self, "Add Helper", "Helper name (shared by every set):",
                                        text=f"Checker {len(roster.helpers()) + 1}")
        if ok and name.strip():
            try:
                roster.add(name)
            except fl.LabellingError as e:
                QMessageBox.warning(self, "Add Helper", str(e))
            self.refresh()

    def rename_helper(self):
        alias = self._need_alias("Rename Helper")
        if alias is None:
            return
        name, ok = QInputDialog.getText(self, "Rename Helper", "New name:", text=alias)
        if ok and name.strip() and name.strip() != alias:
            try:
                self.registry.rename_helper(alias, name)
            except fl.LabellingError as e:
                QMessageBox.warning(self, "Rename Helper", str(e))
            self.refresh()

    def set_pin(self):
        alias = self._need_alias("Set PIN")
        if alias is None:
            return
        pin, ok = QInputDialog.getText(
            self, "Set PIN",
            f"New PIN for {alias} (4 to 8 digits), used for every set.\nLeave it empty to let {alias} choose one "
            "at the next sign-in.\nTheir tags are kept; devices signed in as them are signed out.")
        if not ok:
            return
        pin = pin.strip()
        try:
            if pin:
                self.registry.roster.set_pin(alias, pin)
                QMessageBox.information(self, "Set PIN", f"{alias} can now sign in with PIN {pin}.")
            else:
                self.registry.roster.reset_pin(alias)
                QMessageBox.information(self, "Set PIN", f"{alias} chooses a new PIN at the next sign-in.")
        except fl.LabellingError as e:
            QMessageBox.warning(self, "Set PIN", str(e))
        self.refresh()

    def remove_helper(self):
        alias = self._need_alias("Remove Helper")
        if alias is None:
            return
        tags = 0
        for sid in self.registry.ids():
            st = self.registry.get(sid)
            hid = st.helper_id_for(alias)
            if hid is not None and st.meta().get("status") != "used":
                tags += next((h["tagged"] for h in st.helper_stats() if h["helper_id"] == hid), 0)
        if QMessageBox.question(self, "Remove Helper",
                                f"Remove {alias} from this workspace and delete their {tags} tag(s) in every set "
                                "not yet used for an assessment? Their points go back to the pool. Sets already "
                                "used keep their tags. This cannot be undone.",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            changed, deleted, kept = self.registry.remove_helper(alias)
            print(f"Field Labeling: removed {alias} and {deleted} tag(s) in {changed} set(s)"
                  + (f"; {kept} used set(s) keep theirs." if kept else "."))
        except fl.LabellingError as e:
            QMessageBox.warning(self, "Remove Helper", str(e))
        self.refresh()

    def discard_tags(self):
        alias = self._need_alias("Discard Tags")
        sid, st = self._selected_set()
        if alias is None or st is None:
            return
        hid = st.helper_id_for(alias)
        if hid is None:
            QMessageBox.information(self, "Discard Tags", f"{alias} has no tags in this set.")
            return
        if QMessageBox.question(self, "Discard Tags",
                                f"Delete every tag by {alias} in {st.meta().get('name')}? Their points go back to "
                                "the pool. Other sets are not touched. This cannot be undone.",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            st.reset_helper_tags(hid)
        except fl.LabellingError as e:
            QMessageBox.warning(self, "Discard Tags", str(e))
        self.refresh()
