"""Local web server: the Python side owns the molecule, the browser only draws it."""

from __future__ import annotations

import json
import mimetypes
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .formats import load, load_path
from .geometry import GROUPS, GeometryError
from .model import HARTREE_TO_KCAL, Document
from .writers import WRITERS, export, to_xyz

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(PKG_DIR, "web")
MAX_UNDO = 200


def _code_stamp():
    """Newest modification time of the Python sources: the page is read from disk on every
    request but the Python code only at startup, so a newer stamp means a restart is needed."""
    newest = 0.0
    for root, _, files in os.walk(PKG_DIR):
        for f in files:
            if f.endswith(".py"):
                newest = max(newest, os.path.getmtime(os.path.join(root, f)))
    return newest


STARTUP_STAMP = _code_stamp()


def code_is_stale():
    return _code_stamp() > STARTUP_STAMP + 1e-6


class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.doc: Document | None = None
        self.frame = 0
        self.mol = None
        self.modified = False
        self.undo, self.redo = [], []

    # ---- document
    def open(self, doc: Document, frame=None):
        self.doc = doc
        self.frame = len(doc.frames) - 1 if frame is None else frame
        self.mol = doc.frames[self.frame].molecule.copy()
        self.modified = False
        self.undo, self.redo = [], []

    def select_frame(self, index):
        if not 0 <= index < len(self.doc.frames):
            raise GeometryError("no such frame")
        self.frame = index
        self.mol = self.doc.frames[index].molecule.copy()
        self.modified = False
        self.undo, self.redo = [], []

    def change(self, fn):
        """Apply an edit with undo support; a failed edit leaves the molecule untouched."""
        before = self.mol.copy()
        try:
            result = fn(self.mol)
        except Exception:
            self.mol = before
            raise
        self.undo.append(before)
        del self.undo[:-MAX_UNDO]
        self.redo.clear()
        self.modified = True
        return result

    def step(self, back=True):
        src, dst = (self.undo, self.redo) if back else (self.redo, self.undo)
        if not src:
            return
        dst.append(self.mol.copy())
        self.mol = src.pop()
        self.modified = bool(self.undo)

    # ---- serialisation
    def state(self):
        if self.doc is None:
            return {"file": None}
        doc, mol = self.doc, self.mol
        frame = doc.frames[self.frame]
        job = doc.jobs[frame.job]
        energies = [f.energy for f in doc.frames if f.energy is not None]
        lowest = min(energies) if energies else None
        return {
            "file": doc.name,
            "program": doc.program,
            "warnings": doc.warnings,
            "frames": [{
                "label": f.describe(doc.jobs),
                "energy": f.energy,
                "rel": None if f.energy is None else (f.energy - lowest) * HARTREE_TO_KCAL,
                "natoms": len(f.molecule),
                "kind": f.kind,
            } for f in doc.frames],
            "frame": self.frame,
            "job": {"name": job.name, "charge": job.charge, "mult": job.mult,
                    "converged": job.converged},
            "cell": mol.cell,
            "atoms": [{"el": s, "x": x, "y": y, "z": z}
                      for s, (x, y, z) in zip(mol.symbols, mol.coords)],
            "bonds": [[i, j, d] for i, j, d in mol.bond_table()],
            "angles": [[i, j, k, a] for i, j, k, a in mol.angle_table()],
            "modified": self.modified,
            "canUndo": bool(self.undo),
            "canRedo": bool(self.redo),
            "groups": [[k, g["label"]] for k, g in GROUPS.items()],
            "writers": [[w.key, w.label, w.extension] for w in WRITERS.values()],
        }


SESSION = Session()


def _edit(mol, req):
    op = req.get("op")
    atoms = [int(a) for a in req.get("atoms", [])]
    if op == "delete":
        if not atoms:
            raise GeometryError("select the atoms to delete")
        mol.delete_atoms(atoms)
    elif op == "element":
        if not atoms:
            raise GeometryError("select the atoms to change")
        for a in atoms:
            mol.set_element(a, req["symbol"])
    elif op == "add":
        attach = atoms[-1] if atoms else None
        length = req.get("length")
        mol.add_atom(req["symbol"], attach, float(length) if length else None)
    elif op == "position":
        mol.set_position(atoms[0], [float(v) for v in req["xyz"]])
    elif op == "toggle_bond":
        if len(atoms) != 2:
            raise GeometryError("select exactly two atoms")
        mol.toggle_bond(*atoms)
    elif op == "center":
        mol.center()
    elif op == "positions":  # end of a mouse drag of a fragment
        mol.set_positions(atoms, [[float(v) for v in xyz] for xyz in req["coords"]])
    elif op == "group":
        if not atoms:
            raise GeometryError("select the atom to replace (e.g. an H) or to attach the group to")
        return mol.add_group(req["group"], atoms[-1])
    elif op == "set":
        value, mode = float(req["value"]), req.get("mode", "fragment")
        if len(atoms) == 2:
            mol.set_distance(*atoms, value, mode=mode)
        elif len(atoms) == 3:
            mol.set_angle(*atoms, value, mode=mode)
        elif len(atoms) == 4:
            mol.set_dihedral(*atoms, value, mode=mode)
        else:
            raise GeometryError("select 2, 3 or 4 atoms")
    else:
        raise GeometryError(f"unknown edit {op!r}")


def handle_api(path, req):
    s = SESSION
    if path == "/api/state":
        return s.state()
    if path == "/api/open":
        s.open(load(req["name"], req["text"]))
        return s.state()
    if s.doc is None:
        raise GeometryError("open a file first")
    if path == "/api/measure":
        atoms = [int(a) for a in req["atoms"]]
        return {"atoms": atoms, "value": s.mol.measure(atoms),
                "labels": [s.mol.label(a) for a in atoms]}
    if path == "/api/fragment":
        if req.get("op") == "side":
            i, j = (int(a) for a in req["atoms"][-2:])
            side = s.mol.side(i, j)
            if side is None:
                raise GeometryError(f"{s.mol.label(i)} and {s.mol.label(j)} are in a ring; "
                                    "there is no separate side to select")
            return {"atoms": sorted(side)}
        if req.get("op") == "piece":
            return {"atoms": sorted(s.mol.component(int(req["atom"])))}
        raise GeometryError("unknown fragment query")
    if path == "/api/frame":
        s.select_frame(int(req["index"]))
    elif path == "/api/edit":
        result = s.change(lambda mol: _edit(mol, req))
        state = s.state()
        state["result"] = result
        return state
    elif path == "/api/revert":
        s.select_frame(s.frame)
    elif path == "/api/undo":
        s.step(back=True)
    elif path == "/api/redo":
        s.step(back=False)
    elif path == "/api/export":
        stem = os.path.splitext(s.doc.name)[0] + ("_edited" if s.modified else "")
        frame = s.doc.frames[s.frame]
        fmt = req.get("format", "xyz")
        if fmt == "trajectory":
            text = "".join(to_xyz(f.molecule, f"{f.describe(s.doc.jobs)}"
                                  + (f" E={f.energy:.10f}" if f.energy is not None else ""))
                           for f in s.doc.frames)
            return {"filename": f"{stem}_all_frames.xyz", "text": text}
        if fmt == "xyz":
            comment = f"{stem} {frame.describe(s.doc.jobs)}"
            if frame.energy is not None and not s.modified:
                comment += f" E={frame.energy:.10f}"
            return {"filename": f"{stem}.xyz", "text": to_xyz(s.mol, comment)}
        if fmt not in WRITERS:
            raise GeometryError(f"unknown export format {fmt!r}")
        charge, mult = req.get("charge"), req.get("mult")
        text = export(fmt, s.mol, s.doc, frame.job,
                      None if charge in (None, "") else int(charge),
                      None if mult in (None, "") else int(mult))
        w = WRITERS[fmt]
        suffix = "" if w.extension in (".xyz", ".mol", ".pdb", ".sdf") else f"_{fmt}"
        name = "coord" if w.extension == "" else f"{stem}{suffix}{w.extension}"
        return {"filename": name, "text": text}
    else:
        raise GeometryError(f"unknown endpoint {path}")
    return s.state()


class Handler(BaseHTTPRequestHandler):
    server_version = "qcview"

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path.startswith("/api/"):
            return self._api(path, {})
        name = "index.html" if path == "/" else path.lstrip("/")
        full = os.path.normpath(os.path.join(WEB_DIR, name))
        if not full.startswith(WEB_DIR) or not os.path.isfile(full):
            return self._send(404, b"not found", "text/plain")
        with open(full, "rb") as fh:
            body = fh.read()
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        self._send(200, body, ctype)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON"})
        self._api(self.path, req)

    def _api(self, path, req):
        try:
            with SESSION.lock:
                result = handle_api(path, req)
            if isinstance(result, dict) and path != "/api/measure":
                result["stale"] = code_is_stale()
            self._json(200, result)
        except (GeometryError, ValueError, KeyError, IndexError) as exc:
            msg = str(exc) if not isinstance(exc, KeyError) else f"missing field {exc}"
            if code_is_stale():
                msg += " (qcview was updated on disk: close this server window and start it again)"
            self._json(400, {"error": msg})


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second process bind a port that is already in use, and
    # requests then reach whichever copy Windows picks (often an old one). Refuse instead.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


def _bind(port, attempts=20):
    """Bind 127.0.0.1:port, or the next free port if another program (or qcview) has it."""
    for p in range(port, port + attempts):
        try:
            return Server(("127.0.0.1", p), Handler)
        except OSError:
            if p == port:
                print(f"port {port} is busy (another qcview still running?) - trying the next one")
    raise SystemExit(f"no free port between {port} and {port + attempts - 1}")


def serve(path=None, port=8765, open_browser=True):
    if path:
        SESSION.open(load_path(path))
    httpd = _bind(port)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"qcview running at {url}  (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
