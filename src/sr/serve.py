"""sr serve - minimal webui: browse images, queue sr jobs, watch progress.

Progress comes from the sr CLI subprocess stdout (sr_vulkan debug lines),
parsed generically: `NN%` patterns and `end encode` lines.
"""

import argparse
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote

from sr.cli import _ALL_MODEL_NAMES, EXPORT_FORMATS, norm_format
from sr.cli import sr as _sr

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}
PCT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
DONE_RE = re.compile(r"end encode")
CT_BY_EXT = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
             ".bmp": "image/bmp", ".webp": "image/webp", ".gif": "image/gif"}

_state = {"seq": 0, "tasks": {}, "queue": queue.Queue(), "lock": threading.Lock()}


def _cli_cmd():
    # frozen exe runs the CLI itself; dev runs via `python -m sr`
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [sys.executable, "-m", "sr"]


def _roots(opts):
    """All image roots: `--dir` first, then dirs added from the webui."""
    dirs = getattr(opts, "dirs", None)
    return dirs if dirs else [opts.dir]


def _cfg_path():
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "sr-cli" / "serve-dirs.json"


def _load_extra_dirs():
    try:
        raw = json.loads(_cfg_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for item in raw if isinstance(raw, list) else []:
        p = Path(item).expanduser()
        if p.is_dir():
            out.append(p.resolve())
    return out


def _save_extra_dirs(opts):
    if not getattr(opts, "persist", True):
        return
    try:
        p = _cfg_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([str(d) for d in _roots(opts)[1:]],
                                ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


def _list_images(opts):
    out = []
    for i, base in enumerate(_roots(opts)):
        try:
            files = [p for p in base.iterdir()
                     if p.is_file() and p.suffix.lower() in IMG_EXTS]
        except OSError:
            continue
        for p in files:
            try:
                mtime = p.stat().st_mtime
            except OSError:
                mtime = 0.0
            out.append({"id": f"{i}/{p.name}", "name": p.name,
                        "dir": str(base), "mtime": mtime})
    return out


def _find_image(opts, ident):
    """Resolve an image id like `1/photo.png` (root index + file name)."""
    ident = unquote(ident or "")
    idx = 0
    if "/" in ident:
        head, _, ident = ident.partition("/")
        if not head.isdigit():
            return None
        idx = int(head)
    roots = _roots(opts)
    if idx >= len(roots):
        return None
    base = roots[idx].resolve()
    p = (base / ident).resolve()
    if base not in p.parents or p.suffix.lower() not in IMG_EXTS or not p.is_file():
        return None
    return p


MAX_TASKS = 200  # finished tasks kept in memory (oldest dropped first)
TERMINAL = ("done", "error", "cancelled")


def _worker(opts):
    while True:
        task = _state["queue"].get()
        if task.get("cancel"):
            task["status"] = "cancelled"
            continue
        src = Path(task["src"])
        out = Path(task["out"])
        task.update(status="running", t_start=time.time())
        cmd = _cli_cmd() + ["-i", str(src), "-o", str(out), "-s", str(task["scale"]),
                            "-m", task["model"], "-v"]
        if task["gpu"] == "cpu":
            cmd.append("--cpu")
        else:
            cmd += ["--gpu-id", str(task["gpu"])]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    errors="replace", bufsize=1)
            task["proc"] = proc
            if task.get("cancel"):  # cancelled while the process was starting
                proc.terminate()
            for line in proc.stdout:
                if task.get("cancel"):
                    break
                line = line.rstrip()
                if line:
                    task["log"].append(line)
                m = PCT_RE.search(line)
                if m:
                    task["pct"] = min(100.0, float(m.group(1)))
                elif DONE_RE.search(line):
                    task["pct"] = 100.0
            rc = proc.wait()
        except Exception as exc:  # noqa: BLE001 - report any worker failure to UI
            task["log"].append(f"[serve] worker error: {exc}")
            rc = -1
        task.pop("proc", None)
        if task.get("cancel"):
            task["status"] = "cancelled"
            task["log"].append("[serve] cancelled")
            continue
        ok = rc == 0 and out.is_file()
        task["status"] = "done" if ok else "error"
        if not ok:
            task["log"].append(f"[serve] failed (exit {rc})")


def _prune_tasks():
    """Drop the oldest finished tasks so a long-lived server keeps flat memory."""
    tasks = _state["tasks"]
    excess = len(tasks) - MAX_TASKS
    if excess <= 0:
        return
    for tid in [tid for tid, t in tasks.items() if t["status"] in TERMINAL][:excess]:
        tasks.pop(tid, None)


def _canonical_roots(dirs):
    """Expand, resolve and de-duplicate roots, keeping the original order."""
    out = []
    for d in dirs:
        p = Path(d).expanduser().resolve()
        if p not in out:
            out.append(p)
    return out


def _cancel_task(tid):
    """Cancel a queued task, or kill the subprocess of a running one.

    Returns the status the UI should show right away; the worker refines it
    (to "cancelled") once the subprocess is actually gone.
    """
    with _state["lock"]:
        task = _state["tasks"].get(tid)
        if not task or task["status"] in TERMINAL:
            return None
        task["cancel"] = True
        proc = task.get("proc")
        if proc is None:
            # still queued: the worker drops it when it pops the queue
            task["status"] = "cancelled"
            return "cancelled"
        task["status"] = "cancelling"
    try:
        proc.terminate()
    except (OSError, ValueError):
        pass
    return "cancelling"


def _add_task(img, scale, model, gpu, output, opts):
    src = _find_image(opts, img)
    if not src:
        return None
    if output:
        p = Path(unquote(output)).expanduser()
        p = (p if p.is_absolute() else src.parent / p)
        if p.suffix and norm_format(p.suffix) in EXPORT_FORMATS:
            out = p.resolve()
        elif not p.suffix:
            # a bare directory: keep the default file name inside it
            out = (p / f"{src.stem}_up{scale:g}.png").resolve()
        else:
            return None
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        out = (src.parent / "sr-output" / f"{src.stem}_up{scale:g}.png").resolve()
        out.parent.mkdir(exist_ok=True)
    with _state["lock"]:
        _state["seq"] += 1
        task = {"id": _state["seq"], "name": src.name, "img": img, "scale": scale,
                "model": model, "gpu": gpu, "src": str(src), "out": str(out),
                "status": "queued", "pct": None, "t_start": None,
                "log": deque(maxlen=20)}
        _state["tasks"][task["id"]] = task
        _prune_tasks()
    _state["queue"].put(task)
    return task


def _task_view(task):
    elapsed = round(time.time() - task["t_start"], 1) if task["t_start"] else 0
    return {"id": task["id"], "name": task["name"], "img": task["img"],
            "scale": task["scale"], "model": task["model"],
            "status": task["status"], "pct": task.get("pct"), "elapsed": elapsed,
            "log": list(task["log"]), "gpu": task["gpu"],
            "out": os.path.basename(task["out"])}


class Handler(BaseHTTPRequestHandler):
    opts = None  # set in run_server

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        opts = self.opts
        path, _, query = self.path.partition("?")
        if path == "/":
            html = (Path(__file__).with_name("webui.html")).read_bytes()
            self._send(200, html, "text/html; charset=utf-8")
        elif path == "/api/list":
            self._json({"images": _list_images(opts)})
        elif path == "/api/dirs":
            self._json({"dirs": [{"id": i, "path": str(d)}
                                 for i, d in enumerate(_roots(opts))]})
        elif path == "/api/models":
            self._json({"models": [m.removeprefix("MODEL_")
                                   for m in _ALL_MODEL_NAMES]})
        elif path == "/api/gpus":
            self._json({"gpus": self.opts.gpus})
        elif path == "/api/tasks":
            with _state["lock"]:
                tasks = [_task_view(t) for t in _state["tasks"].values()]
            self._json({"tasks": sorted(tasks, key=lambda t: -t["id"])})
        elif path == "/img":
            qs = parse_qs(query)
            ident = qs.get("id", qs.get("name", [""]))[0]
            f = _find_image(opts, ident)
            if not f:
                return self._json({"error": "not found"}, 404)
            self._send(200, f.read_bytes(), CT_BY_EXT.get(f.suffix.lower(),
                                                          "application/octet-stream"))
        elif path == "/out":
            with _state["lock"]:
                task = _state["tasks"].get(int(parse_qs(query).get("id", [0])[0]))
            f = Path(task["out"]) if task else None
            if not task or not f.is_file():
                return self._json({"error": "not found"}, 404)
            self._send(200, f.read_bytes(), CT_BY_EXT.get(f.suffix.lower(),
                                                          "application/octet-stream"))
        else:
            self._json({"error": "unknown path"}, 404)

    def do_POST(self):
        path, _, _query = self.path.partition("?")
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._json({"error": "bad json"}, 400)
        if path == "/api/dirs":
            raw = str(body.get("path", "")).strip()
            if not raw:
                return self._json({"error": "请填写目录路径"}, 400)
            p = Path(unquote(raw)).expanduser()
            if not p.is_absolute():
                p = Path.cwd() / p
            p = p.resolve()
            if not p.is_dir():
                return self._json({"error": f"目录不存在: {p}"}, 400)
            roots = _roots(self.opts)
            if p not in roots:
                if "dirs" not in vars(self.opts):
                    self.opts.dirs = list(roots)
                self.opts.dirs.append(p)
                _save_extra_dirs(self.opts)
            return self._json({"dirs": [{"id": i, "path": str(d)}
                                        for i, d in enumerate(_roots(self.opts))]})
        if path != "/api/task":
            return self._json({"error": "unknown path"}, 404)
        gpu = body.get("gpu", "cpu" if self.opts.cpu else self.opts.gpu_id)
        task = _add_task(body.get("img") or body.get("name", ""),
                         float(body.get("scale", 2)),
                         body.get("model") or self.opts.model, gpu,
                         body.get("output") or "", self.opts)
        if not task:
            return self._json({"error": "invalid image name"}, 400)
        self._json({"id": task["id"]})

    def do_DELETE(self):
        path, _, query = self.path.partition("?")
        try:
            idx = int(parse_qs(query).get("id", ["0"])[0])
        except ValueError:
            return self._json({"error": "bad id"}, 400)
        if path == "/api/task":
            status = _cancel_task(idx)
            if status is None:
                return self._json({"error": "任务不存在或已结束"}, 400)
            return self._json({"id": idx, "status": status, "cancelled": True})
        if path != "/api/dirs":
            return self._json({"error": "unknown path"}, 404)
        roots = _roots(self.opts)
        if idx <= 0 or idx >= len(roots):
            return self._json({"error": "只能移除后添加的目录"}, 400)
        if "dirs" not in vars(self.opts):
            self.opts.dirs = list(roots)
        self.opts.dirs.pop(idx)
        _save_extra_dirs(self.opts)
        self._json({"dirs": [{"id": i, "path": str(d)}
                             for i, d in enumerate(_roots(self.opts))]})


def _make_server(opts):
    opts.dirs = _canonical_roots(_roots(opts))
    # the worker shares this live list, so dirs removed or renumbered from the
    # UI never make a queued task run on a different image.
    threading.Thread(target=_worker, args=(opts,), daemon=True).start()

    Handler.opts = opts
    return ThreadingHTTPServer((opts.host, opts.port), Handler)


def run_server(argv=None):
    parser = argparse.ArgumentParser(prog="sr --web",
                                     description="Start the web UI to browse images and queue sr jobs")
    parser.add_argument("--dir", default=".", help="Directory with images (default: cwd)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Host/address to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000,
                        help="Port to listen on (default: 8000)")
    parser.add_argument("-s", "--scale", type=float, default=2.0,
                        help="Default scale factor for new jobs (default: 2)")
    parser.add_argument("-m", "--model", default="REALESRGAN_X4PLUS_UP4X",
                        help="Default model for new jobs")
    parser.add_argument("-g", "--gpu-id", type=int, default=0,
                        help="Default GPU ID for new jobs (default: 0)")
    parser.add_argument("--cpu", action="store_true",
                        help="Default new jobs to CPU instead of GPU")
    opts = parser.parse_args(argv)
    opts.dir = Path(opts.dir).resolve()
    if not opts.dir.is_dir():
        parser.error(f"not a directory: {opts.dir}")
    opts.persist = True
    opts.dirs = [opts.dir] + [d for d in _load_extra_dirs() if d != opts.dir]

    _sr.init()
    gpu_list = _sr.getGpuInfo() or []
    _sr.stop()
    opts.gpus = [{"id": i, "name": g} for i, g in enumerate(gpu_list)]

    srv = _make_server(opts)
    print(f"sr serve: http://{opts.host}:{opts.port}  (dir: {opts.dir}, "
          f"scale: {opts.scale:g}, model: {opts.model})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
