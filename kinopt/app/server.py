"""The GUI's HTTP server: Python standard library only, loopback only, one random token per session.

Security (the machine may be shared with other users):

- binds 127.0.0.1 on a free port chosen by the system;
- every request must carry the session token, in the URL (``?token=``) or the ``X-KinOpt-Token`` header; it is
  compared in constant time and requests without it get 403;
- the ``Host`` header must name the loopback address (against DNS rebinding);
- uploads: only the roles input1, ids (``.csv``) and network (the files of a ptmweave network), at most ``Session.max_upload_bytes`` (checked from
  Content-Length before the body is read);
- paths from the browser are resolved inside the working folder and refused if they leave it;
- responses carry ``Referrer-Policy: no-referrer`` (the token is in the URL), ``X-Content-Type-Options: nosniff``,
  ``X-Frame-Options: DENY`` and a Content-Security-Policy that allows only the app's own files.
"""
from __future__ import annotations

import hmac
import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources

from kinopt.app.backend import PathError, Session, UploadError

_STATIC = {"/static/app.js": "application/javascript; charset=utf-8",
           "/static/app.css": "text/css; charset=utf-8"}
_CSP = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; " \
       "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"


def _static_bytes(name: str) -> bytes:
    return resources.files("kinopt.app").joinpath("static", name).read_bytes()


class _Handler(BaseHTTPRequestHandler):
    server_version = "kinopt-app"
    sys_version = ""
    session: Session = None  # set per server

    # --------------------------------------------------------------------------------------- helpers

    def log_message(self, fmt, *args):  # no access log on the console (the URLs carry the token)
        return

    def _headers(self, status, ctype, length, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", _CSP)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def _send(self, status, body: bytes, ctype="application/json; charset=utf-8", extra=None):
        self._headers(status, ctype, len(body), extra)
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status, obj):
        self._send(status, json.dumps(obj, default=str, allow_nan=False).encode())

    def _error(self, status, message):
        self._json(status, {"error": message})

    def _authorized(self, query) -> bool:
        token = self.headers.get("X-KinOpt-Token") or (query.get("token") or [""])[0]
        if not hmac.compare_digest(token.encode(), self.session.token.encode()):
            return False
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        return host in ("127.0.0.1", "localhost", "::1")

    def _body_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > 1_000_000:
            raise ValueError("request too large")
        return json.loads(self.rfile.read(length) or b"{}")

    def _route(self):
        parsed = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        if not self._authorized(query):
            # drain a small body so the client sees the 403 instead of a reset connection
            length = int(self.headers.get("Content-Length") or 0)
            if 0 < length <= 1 << 16:
                self.rfile.read(length)
            self.close_connection = True
            self._error(403, "missing or wrong session token: open the URL printed by kinopt-app")
            return None, None
        return parsed.path, query

    # ------------------------------------------------------------------------------------------- GET

    def do_GET(self):  # noqa: N802
        path, query = self._route()
        if path is None:
            return
        s = self.session
        try:
            if path in ("/", "/index.html"):
                html = (_static_bytes("index.html").replace(b"__KINOPT_VERSION__", _version().encode())
                        .replace(b"__TOKEN__", urllib.parse.quote(s.token).encode()))
                self._send(200, html, "text/html; charset=utf-8")
            elif path in _STATIC:
                self._send(200, _static_bytes(path.rsplit("/", 1)[1]), _STATIC[path])
            elif path == "/api/state":
                self._json(200, {"version": _version(), "workdir": str(s.workdir), "files": s.files(),
                                 "defaults": s.defaults(), "runs": s.runs(),
                                 "max_upload_bytes": s.max_upload_bytes})
            elif path == "/api/run/status":
                self._json(200, s.status(query.get("run", [""])[0]))
            elif path == "/api/results":
                self._json(200, s.results(query.get("run", [""])[0]))
            elif path == "/api/bundle":
                bundle = s.bundle_path(query.get("run", [""])[0])
                data = bundle.read_bytes()
                self._send(200, data, "application/zip",
                           {"Content-Disposition": f'attachment; filename="{bundle.name}"'})
            else:
                self._error(404, "not found")
        except KeyError as exc:
            self._error(404, str(exc).strip("'\""))
        except FileNotFoundError as exc:
            self._error(404, str(exc))
        except PathError as exc:
            self._error(400, str(exc))

    do_HEAD = do_GET

    # ------------------------------------------------------------------------------------------ POST

    def do_POST(self):  # noqa: N802
        path, query = self._route()
        if path is None:
            return
        s = self.session
        try:
            if path == "/api/upload":
                role = query.get("role", [""])[0]
                filename = query.get("filename", [""])[0]
                length = int(self.headers.get("Content-Length") or -1)
                s.check_upload(role, filename, length)  # before reading the body
                data = self.rfile.read(length)
                self._json(200, {"path": s.save_upload(role, filename, data), "bytes": len(data)})
            elif path == "/api/validate":
                body = self._body_json()
                self._json(200, s.validate(body.get("settings", {})))
            elif path == "/api/config/check":
                body = self._body_json()
                cfg = s.run_config(body.get("settings", {}))
                self._json(200, {"ok": True, "config": cfg.to_dict()})
            elif path == "/api/run":
                body = self._body_json()
                run_id = s.start_run(body.get("settings", {}))
                self._json(200, {"run": run_id})
            elif path == "/api/run/cancel":
                body = self._body_json()
                s.cancel(body.get("run", ""))
                self._json(200, s.status(body.get("run", ""), log_lines=0))
            else:
                self._error(404, "not found")
        except UploadError as exc:
            self.close_connection = True
            self._error(exc.status, str(exc))
        except (PathError, ValueError, TypeError) as exc:
            self._error(400, str(exc))
        except KeyError as exc:
            self._error(404, str(exc).strip("'\""))
        except FileNotFoundError as exc:
            self._error(404, str(exc))


def _version() -> str:
    from kinopt import __version__
    return __version__


def make_server(session: Session, port: int = 0) -> ThreadingHTTPServer:
    """Create the GUI server for a session, bound to 127.0.0.1 (port 0: a free port chosen by the system).

    Args:
        session (Session): The session (working folder, token, limits).
        port (int): Port; 0 picks a free one.

    Returns:
        ThreadingHTTPServer: Call ``serve_forever()``; the port is ``server.server_address[1]``.
    """
    handler = type("KinOptHandler", (_Handler,), {"session": session})
    httpd = ThreadingHTTPServer(("127.0.0.1", int(port)), handler)
    httpd.daemon_threads = True
    return httpd


def url(httpd: ThreadingHTTPServer, session: Session) -> str:
    """The URL to open, with the session token."""
    return f"http://127.0.0.1:{httpd.server_address[1]}/?token={session.token}"
