"""Serve the built public dashboard and proxy /api and /healthz to the local backend.

Used when the dashboard is exposed through a Cloudflare quick tunnel directly,
without Vercel: the page and the API share one origin, so the bundle can be built
with an empty VITE_API_BASE_URL and no VITE_WS_BASE_URL. WebSocket upgrades on
/ws/ are piped to the backend too, so one tunnel carries everything.

    python deploy/static_proxy.py [--port 8090] [--root dtn/backend/data/public-dashboard]
"""
from __future__ import annotations

import argparse
import http.client
import mimetypes
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

BACKEND = ("127.0.0.1", 8000)
HOP = {"connection", "keep-alive", "transfer-encoding", "upgrade", "proxy-connection", "te", "trailer", "host"}


class Handler(BaseHTTPRequestHandler):
    root: Path

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _proxy(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        conn = http.client.HTTPConnection(*BACKEND, timeout=120)
        try:
            conn.request(self.command, self.path, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
        except OSError:
            self.send_error(502, "backend unreachable")
            return
        finally:
            conn.close()
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in HOP and k.lower() != "content-length":
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _websocket(self) -> None:
        try:
            upstream = socket.create_connection(BACKEND, timeout=10)
        except OSError:
            self.send_error(502, "backend unreachable")
            return
        upstream.settimeout(None)
        crlf = "\r\n"
        head = self.requestline + crlf + "".join(f"{k}: {v}{crlf}" for k, v in self.headers.items()) + crlf
        upstream.sendall(head.encode("latin-1"))
        self.close_connection = True
        client = self.connection
        client.settimeout(None)

        def pump(src: socket.socket, dst: socket.socket) -> None:
            try:
                while data := src.recv(65536):
                    dst.sendall(data)
            except OSError:
                pass
            finally:
                for sock in (src, dst):
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

        back = threading.Thread(target=pump, args=(upstream, client), daemon=True)
        back.start()
        pump(client, upstream)
        back.join()
        upstream.close()

    def _static(self) -> None:
        path = urlsplit(self.path).path
        target = (self.root / path.lstrip("/")).resolve()
        if not str(target).startswith(str(self.root)) or not target.is_file():
            target = self.root / "index.html"  # single-page app fallback
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Robots-Tag", "noindex")
        self.send_header("Referrer-Policy", "no-referrer")
        cache = "public, max-age=31536000, immutable" if "/assets/" in path else "no-cache"
        self.send_header("Cache-Control", cache)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _route(self) -> None:
        path = urlsplit(self.path).path
        if path.startswith("/ws/") and self.headers.get("Upgrade", "").lower() == "websocket":
            self._websocket()
        elif path.startswith("/api/") or path == "/healthz":
            self._proxy()
        elif self.command in ("GET", "HEAD"):
            self._static()
        else:
            self.send_error(405)

    do_GET = do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = _route


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1] / "dtn/backend/data/public-dashboard"))
    a = ap.parse_args()
    Handler.root = Path(a.root).resolve()
    if not (Handler.root / "index.html").is_file():
        raise SystemExit(f"no index.html in {Handler.root}")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
