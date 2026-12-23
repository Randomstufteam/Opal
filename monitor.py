"""Live Opal training monitor (uses no GPU):  python monitor.py  ->  http://127.0.0.1:8001
  /        Opal Image monitor (ui/monitor_image.html)      /text   the old text-model monitor
  /video   Opal Video monitor (ui/monitor_video.html)"""
import json, os, re, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from opal.progress import read, PLAN

# picture files the image page may load: training inputs and what training writes (names checked, no other paths)
FILES = {"pics": ("data/opal_image/pics", re.compile(r"\d{5}\.jpg")),
         "previews": ("checkpoints/opal_image/previews", re.compile(r"\d{6}_\d\.jpg")),
         "drawn": ("checkpoints/opal_image/drawn", re.compile(r"\d{6}\.jpg")),
         "fast": ("checkpoints/opal_image/fast", re.compile(r"\d{6}_\d\.jpg")),
         "clips": ("data/opal_video/clips", re.compile(r"\d{6}\.mp4")),
         "vpreviews": ("checkpoints/opal_video/previews", re.compile(r"\d{6}_\d\.mp4"))}


def last_clips(n=12):
    """The newest cut clips, with where each came from (the tail of clips.jsonl)."""
    try:
        with open("data/opal_video/clips.jsonl", "rb") as f:
            start = f.seek(max(0, f.seek(0, 2) - 8000))
            lines = f.read().decode("utf-8", "ignore").splitlines()[1 if start else 0:]   # the first may be cut in half
            return [json.loads(x) for x in lines if x.endswith("}")][-n:]
    except (OSError, ValueError):
        return []


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        kind = "text/html; charset=utf-8"
        if path == "/":
            body = open("ui/monitor_image.html", "rb").read()
        elif path == "/video":
            body = open("ui/monitor_video.html", "rb").read()
        elif path == "/video/clips":
            body, kind = json.dumps(last_clips()).encode(), "application/json"
        elif path == "/video/made":                           # check_video_fast.py's test clips: "before" + latest
            try:
                body = open("checkpoints/opal_video/previews.json", "rb").read()
            except OSError:
                body = b"[]"
            kind = "application/json"
        elif path == "/text":
            body = open("ui/monitor.html", "rb").read()
        elif path == "/progress":
            body, kind = json.dumps({**read(), "plan": PLAN, "now": time.time()}).encode(), "application/json"
        elif path.startswith("/f/") and path.count("/") == 3:
            _, _, folder, name = path.split("/")
            if folder not in FILES or not FILES[folder][1].fullmatch(name):
                return self.send_error(404)
            try:
                body = open(os.path.join(FILES[folder][0], name), "rb").read()
                kind = "video/mp4" if name.endswith(".mp4") else "image/jpeg"
            except OSError:
                return self.send_error(404)
        else:
            return self.send_error(404)
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "")) if kind == "video/mp4" else None
        if m and (m[1] or m[2]):                              # iPhone Safari plays a video only when served in pieces
            a = int(m[1]) if m[1] else max(0, len(body) - int(m[2]))
            b = min(int(m[2]), len(body) - 1) if m[1] and m[2] else len(body) - 1
            if a >= len(body) or a > b:
                self.send_response(416); self.send_header("Content-Range", f"bytes */{len(body)}"); self.end_headers(); return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(body)}")
            body = body[a:b + 1]
        else:
            self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-cache" if kind in ("image/jpeg", "video/mp4") else "no-store")   # no-cache: a swapped run must not show old pictures
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("Opal training monitor at http://127.0.0.1:8001")
    ThreadingHTTPServer(("0.0.0.0", 8001), Handler).serve_forever()
