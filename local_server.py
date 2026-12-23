"""
합창 악보 추출기 - 로컬 도우미 서버

Open Video Downloader / ytDownloader 같은 데스크톱 앱처럼, 내 PC에서 yt-dlp를
직접 실행해 YouTube 영상을 받아 웹앱(docs/)에 바로 넘겨준다.
클라우드 서버 IP가 아닌 내 PC의 IP로 받기 때문에 봇 확인 차단을 거의 받지 않는다.

    python local_server.py          # http://127.0.0.1:8765 에서 웹앱이 열립니다

- 웹앱(docs/)을 같은 주소에서 함께 서빙하므로, 링크 입력 → 추출이 한 화면에서 끝난다.
- 인터넷에 배포된 웹앱도 이 도우미가 켜져 있으면 자동으로 감지해 사용한다.
- 폰에서 쓰려면 mac_setup.py 로 맥에 설치한다. 도우미는 그대로 127.0.0.1 에만 열려 있고,
  Tailscale Serve 가 내 기기에서 온 요청만 넘겨준다 (--allow-host, --allow-user).
- 표준 라이브러리 + yt-dlp 만 필요하다 (streamlit/opencv 불필요).
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import shutil
import tempfile
import threading
import time
import uuid
import webbrowser
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import ytdl

APP_ID = "music-note-maker"
DEFAULT_PORT = 8765
# 이 도우미를 쓸 수 있는 공개 웹앱 주소 (Cloudflare, 옛 GitHub Pages)
WEB_ORIGINS = ["https://score-extractor.sungjoo420.workers.dev", "https://denny-hwang.github.io"]
DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
JOB_TTL_SEC = 30 * 60  # 완료 후 가져가지 않은 영상은 30분 뒤 삭제
# Tailscale Serve 를 거쳐 온 요청에 붙는 헤더. Host 가 무엇이든 이것이 있으면 바깥에서 온 것이다
PROXY_HEADERS = ("X-Forwarded-For", "Tailscale-User-Login", "Tailscale-Funnel-Request")
MAX_ACTIVE = 3         # 한꺼번에 받는 영상 수
SWEEP_SEC = 60

mimetypes.add_type("application/manifest+json", ".webmanifest")

_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
}


def is_youtube_url(url: str) -> bool:
    """호스트까지 엄격히 검사 (임의 URL을 yt-dlp에 넘기지 않기 위함)."""
    try:
        u = urlparse(url.strip())
    except ValueError:
        return False
    return (
        u.scheme in ("http", "https")
        and (u.hostname or "").lower() in _YOUTUBE_HOSTS
        and ytdl.is_valid_youtube_url(url)
    )


def classify_error(msg: str) -> str:
    low = msg.lower()
    if "private video" in low or "unavailable" in low:
        return "unavailable"
    if ytdl._is_drm(msg):
        return "drm"
    if ytdl._is_bot_block(msg):
        return "bot"
    return "other"


class Job:
    def __init__(self, url: str, max_height: int):
        self.id = uuid.uuid4().hex
        self.url = url
        self.max_height = max_height
        self.status = "downloading"  # downloading | done | error
        self.progress = 0.0
        self.error = ""
        self.error_kind = ""
        self.path = ""
        self.title = ""
        self.tmp_dir = tempfile.mkdtemp(prefix="score_yt_")
        self.finished_at = 0.0

    def to_dict(self) -> dict:
        d = {"id": self.id, "status": self.status, "progress": round(self.progress, 4)}
        if self.status == "done":
            d["size"] = os.path.getsize(self.path)
            d["filename"] = os.path.basename(self.path)
            d["title"] = self.title
        elif self.status == "error":
            d["error"] = self.error
            d["error_kind"] = self.error_kind
        return d

    def cleanup(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)


class JobStore:
    def __init__(self, cookies_from_browser: str | None, proxy: str | None):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self.cookies_from_browser = cookies_from_browser
        self.proxy = proxy

    def start(self, url: str, max_height: int) -> Job:
        self.sweep()
        job = Job(url, max_height)
        with self._lock:
            self._jobs[job.id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def active(self) -> int:
        with self._lock:
            return sum(j.status == "downloading" for j in self._jobs.values())

    def _run(self, job: Job):
        def on_progress(ratio, phase):
            # 다운로드 재시도 시 진행률이 뒤로 가지 않도록 phase 와 무관하게 그대로 반영
            job.progress = float(ratio)

        try:
            job.path = ytdl.download_youtube_video(
                job.url,
                job.tmp_dir,
                job.max_height,
                on_progress,
                cookiesfrombrowser=self.cookies_from_browser,
                proxy=self.proxy,
                browser_compatible=True,
                info_cb=lambda info: setattr(job, "title", info.get("title") or ""),
            )
            job.progress = 1.0
            job.status = "done"
        except Exception as e:  # noqa: BLE001
            job.error = str(e)
            job.error_kind = classify_error(job.error)
            job.status = "error"
            job.cleanup()
        job.finished_at = time.time()

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def remove(self, job_id: str):
        with self._lock:
            job = self._jobs.pop(job_id, None)
        if job:
            job.cleanup()

    def sweep(self):
        now = time.time()
        with self._lock:
            old = [
                j.id
                for j in self._jobs.values()
                if j.finished_at and now - j.finished_at > JOB_TTL_SEC
            ]
        for jid in old:
            self.remove(jid)

    def empty(self) -> bool:
        with self._lock:
            return not self._jobs

    def cleanup_all(self):
        with self._lock:
            ids = list(self._jobs)
        for jid in ids:
            self.remove(jid)


def normalize_host(value: str) -> str:
    """'https://name.ts.net:443/' → 'name.ts.net' (브라우저가 보내는 Host 와 같은 모양)."""
    host = value.strip().lower()
    host = host.split("://", 1)[-1].split("/", 1)[0]
    return host.removesuffix(":443")


class Handler(SimpleHTTPRequestHandler):
    server_version = "ScoreHelper/1.0"
    store: JobStore
    allowed_origins: set[str]
    allowed_hosts: set[str]
    tailnet_hosts: set[str] = set()
    allowed_users: set[str] = set()

    # ── 보안: 이 컴퓨터와, 허용한 Tailscale 주소만 ──
    def _tailnet_ok(self) -> bool:
        """Tailscale Serve 가 붙인 로그인 이름으로 내 기기인지 확인한다.

        Serve 는 바깥에서 온 같은 이름의 헤더를 지우고 자기가 확인한 값만 넣는다. 인터넷에 공개하는
        Funnel 요청에는 이 헤더가 없으므로, 실수로 공개해도 여기서 막힌다.
        """
        user = (self.headers.get("Tailscale-User-Login") or "").strip().lower()
        return bool(user) and (not self.allowed_users or user in self.allowed_users)

    def _guard(self) -> bool:
        """Host(DNS rebinding 방지)와 Origin(허용된 페이지만) 검사."""
        host = (self.headers.get("Host") or "").lower()
        if host in self.tailnet_hosts or any(h in self.headers for h in PROXY_HEADERS):
            if not self._tailnet_ok():
                self.send_error(HTTPStatus.FORBIDDEN, "Not allowed")
                return False
        elif host not in self.allowed_hosts:
            self.send_error(HTTPStatus.FORBIDDEN, "Invalid Host")
            return False
        origin = self.headers.get("Origin")
        if origin and origin.lower() not in self.allowed_origins:
            self.send_error(HTTPStatus.FORBIDDEN, "Origin not allowed")
            return False
        return True

    def _cors(self):
        origin = self.headers.get("Origin")
        if origin and origin.lower() in self.allowed_origins:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Expose-Headers", "Content-Length")

    def _json(self, obj: dict, status: int = 200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        # 개발 중 정적 파일 캐시로 인한 혼동 방지
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):  # 상태 폴링 로그는 생략
        if "/api/jobs/" in self.path and self.command == "GET" and not self.path.endswith("/file"):
            return
        super().log_message(fmt, *args)

    # ── 라우팅 ──
    def do_OPTIONS(self):
        if not self._guard():
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        # Chrome Private/Local Network Access 사전 요청 허용
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if not self._guard():
            return
        path = urlparse(self.path).path
        if path == "/api/health":
            import yt_dlp

            return self._json(
                {
                    "ok": True,
                    "app": APP_ID,
                    "ytdlp": yt_dlp.version.__version__,
                    "js": bool(ytdl.find_js_runtimes()),
                }
            )
        if path.startswith("/api/jobs/"):
            parts = path.strip("/").split("/")  # api, jobs, <id>[, file]
            job = self.store.get(parts[2]) if len(parts) >= 3 else None
            if job is None:
                return self._json({"error": "작업을 찾을 수 없습니다."}, 404)
            if len(parts) == 3:
                return self._json(job.to_dict())
            if len(parts) == 4 and parts[3] == "file":
                return self._send_file(job)
        if path.startswith("/api/"):
            return self._json({"error": "not found"}, 404)
        return super().do_GET()

    def do_POST(self):
        if not self._guard():
            return
        if urlparse(self.path).path != "/api/download":
            return self._json({"error": "not found"}, 404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            data = json.loads(self.rfile.read(min(length, 65536)) or b"{}")
            url = str(data.get("url", "")).strip()
            max_height = int(data.get("max_height", 1080))
        except (ValueError, AttributeError):
            return self._json({"error": "잘못된 요청입니다."}, 400)
        if not is_youtube_url(url):
            return self._json({"error": "유효한 YouTube 링크가 아닙니다."}, 400)
        if self.store.active() >= MAX_ACTIVE:
            return self._json({"error": "다른 영상을 받는 중입니다. 잠시 뒤에 다시 시도해주세요."}, 429)
        max_height = min(max(max_height, 144), 2160)
        job = self.store.start(url, max_height)
        self._json(job.to_dict(), 202)

    def do_DELETE(self):
        if not self._guard():
            return
        parts = urlparse(self.path).path.strip("/").split("/")
        if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
            self.store.remove(parts[2])
            return self._json({"ok": True})
        self._json({"error": "not found"}, 404)

    def _send_file(self, job: Job):
        if job.status != "done":
            return self._json({"error": "아직 다운로드가 끝나지 않았습니다."}, 409)
        ctype = mimetypes.guess_type(job.path)[0] or "application/octet-stream"
        size = os.path.getsize(job.path)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        try:
            with open(job.path, "rb") as f:
                shutil.copyfileobj(f, self.wfile, 1024 * 1024)
        except (BrokenPipeError, ConnectionResetError):
            return
        # 폰은 받다가 끊길 수 있으므로 여기서 지우지 않는다. 웹앱이 다 받은 뒤 DELETE 로 지우고,
        # 그러지 못한 파일은 sweep 이 지운다


def build_server(
    port: int = DEFAULT_PORT,
    allow_origins: list[str] | None = None,
    cookies_from_browser: str | None = None,
    proxy: str | None = None,
    allow_hosts: list[str] | None = None,
    allow_users: list[str] | None = None,
) -> ThreadingHTTPServer:
    store = JobStore(cookies_from_browser, proxy)
    handler = partial(Handler, directory=DOCS_DIR)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    port = httpd.server_address[1]
    Handler.store = store
    Handler.allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
    origins.update(o.strip().rstrip("/").lower() for o in (allow_origins or []) if o.strip())
    Handler.tailnet_hosts = {normalize_host(h) for h in (allow_hosts or []) if h.strip()}
    Handler.allowed_users = {u.strip().lower() for u in (allow_users or []) if u.strip()}
    origins.update(f"https://{h}" for h in Handler.tailnet_hosts)
    Handler.allowed_origins = origins
    return httpd


def housekeeping(httpd: ThreadingHTTPServer, store: JobStore, restart_hours: float):
    """남은 영상을 지우고, restart_hours 가 지나면 쉬는 틈에 끝낸다.

    늘 켜 두는 설치에서는 launchd 가 곧바로 다시 켜고, 그때 run_local.sh 가 yt-dlp 를 갱신한다.
    """
    started = time.time()
    while True:
        time.sleep(SWEEP_SEC)
        store.sweep()
        if restart_hours and time.time() - started > restart_hours * 3600 and store.empty():
            httpd.shutdown()
            return


def main():
    ap = argparse.ArgumentParser(description="합창 악보 추출기 로컬 도우미 서버")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument(
        "--allow-origin",
        action="append",
        default=list(WEB_ORIGINS),
        help="이 도우미를 사용할 수 있는 웹페이지 origin (여러 번 지정 가능)",
    )
    ap.add_argument(
        "--cookies-from-browser",
        metavar="BROWSER",
        help="로그인이 필요한 영상용: chrome / edge / firefox / safari 등의 쿠키 사용",
    )
    ap.add_argument("--no-browser", action="store_true", help="브라우저를 자동으로 열지 않음")
    ap.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="NAME.ts.net[:PORT]",
        help="Tailscale Serve 로 폰에서 여는 주소 (여러 번 지정 가능)",
    )
    ap.add_argument(
        "--allow-user",
        action="append",
        default=[],
        metavar="LOGIN",
        help="--allow-host 주소를 쓸 수 있는 Tailscale 로그인. 없으면 내 tailnet 의 모든 사용자",
    )
    ap.add_argument(
        "--restart-hours",
        type=float,
        default=0,
        help="이 시간이 지나면 쉬는 틈에 종료 (자동으로 다시 켜지는 설치에서 yt-dlp 갱신용)",
    )
    args = ap.parse_args()

    httpd = build_server(
        args.port,
        args.allow_origin,
        args.cookies_from_browser,
        os.environ.get("YTDLP_PROXY") or None,
        args.allow_host,
        args.allow_user,
    )
    threading.Thread(
        target=housekeeping, args=(httpd, Handler.store, args.restart_hours), daemon=True
    ).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print("🎵 합창 악보 추출기 - 로컬 도우미 실행 중")
    print(f"   웹앱 주소: {url}")
    for h in sorted(Handler.tailnet_hosts):
        print(f"   폰에서: https://{h}/")
    if not ytdl.find_js_runtimes():
        print("   ⚠️ deno 나 node 22 이상이 없어 일부 YouTube 영상을 받지 못할 수 있습니다.")
    print("   종료하려면 Ctrl+C 를 누르세요.")
    if not args.no_browser:
        threading.Timer(0.6, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        Handler.store.cleanup_all()
        httpd.server_close()
        print("\n종료했습니다.")


if __name__ == "__main__":
    main()
