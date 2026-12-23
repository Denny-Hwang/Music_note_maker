"""로컬 도우미의 접근 검사와 다운로드 흐름. 실행: python3 -m unittest discover -s tests"""
import http.client
import json
import os
import sys
import threading
import time
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.modules.setdefault("yt_dlp", types.SimpleNamespace(version=types.SimpleNamespace(__version__="시험")))

import local_server  # noqa: E402

HOST = "mac.tail1234.ts.net:8444"
ME = {"Host": HOST, "Tailscale-User-Login": "me@example.com"}


def fake_download(url, dst, max_height, progress_cb, info_cb=None, **_):
    progress_cb(0.5, "downloading")
    path = os.path.join(dst, "yt_video.mp4")
    with open(path, "wb") as f:
        f.write(b"x" * 200000)
    info_cb({"title": "[합창악보] 새 노래로"})
    return path


class HelperTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        local_server.ytdl.download_youtube_video = fake_download
        cls.httpd = local_server.build_server(
            0, local_server.WEB_ORIGINS, allow_hosts=[f"https://{HOST}/"], allow_users=["Me@example.com"]
        )
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        local_server.Handler.store.cleanup_all()
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def call(self, method, path, headers=None, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, json.dumps(body) if body else None, headers or {})
        r = c.getresponse()
        return r.status, r.read(), r

    def test_this_computer(self):
        self.assertEqual(self.call("GET", "/api/health")[0], 200)
        self.assertEqual(self.call("GET", "/api/health", {"Host": "evil.example"})[0], 403)

    def test_only_my_tailscale_login(self):
        self.assertEqual(self.call("GET", "/", ME)[0], 200)
        self.assertEqual(self.call("GET", "/", {**ME, "Tailscale-User-Login": "other@example.com"})[0], 403)
        self.assertEqual(self.call("GET", "/", {"Host": HOST})[0], 403)  # Funnel 로 온 요청

    def test_forwarded_request_is_never_local(self):
        self.assertEqual(self.call("GET", "/", {"X-Forwarded-For": "100.64.0.9"})[0], 403)

    def test_origin(self):
        ok = self.call("GET", "/api/health", {**ME, "Origin": f"https://{HOST}"})
        self.assertEqual((ok[0], ok[2].getheader("Access-Control-Allow-Origin")), (200, f"https://{HOST}"))
        for origin in ("https://score-extractor.sungjoo420.workers.dev", "https://denny-hwang.github.io"):
            r = self.call("GET", "/api/health", {"Origin": origin})
            self.assertEqual((r[0], r[2].getheader("Access-Control-Allow-Origin")), (200, origin))
        for origin in ("https://evil.example", "https://other.workers.dev"):
            self.assertEqual(self.call("GET", "/api/health", {**ME, "Origin": origin})[0], 403)

    def test_download_can_be_resumed_then_deleted(self):
        s, b, _ = self.call("POST", "/api/download", ME, {"url": "https://youtu.be/abcdefghijk"})
        self.assertEqual(s, 202)
        job = json.loads(b)
        for _ in range(50):
            job = json.loads(self.call("GET", f"/api/jobs/{job['id']}", ME)[1])
            if job["status"] == "done":
                break
            time.sleep(0.05)
        self.assertEqual((job["status"], job["size"]), ("done", 200000))
        for _ in range(2):  # 받다가 끊겨도 다시 받을 수 있다
            self.assertEqual(len(self.call("GET", f"/api/jobs/{job['id']}/file", ME)[1]), 200000)
        path = local_server.Handler.store.get(job["id"]).path
        self.assertEqual(self.call("DELETE", f"/api/jobs/{job['id']}", ME)[0], 200)
        self.assertFalse(os.path.exists(path))
        self.assertEqual(self.call("GET", f"/api/jobs/{job['id']}/file", ME)[0], 404)

    def test_only_youtube(self):
        self.assertEqual(self.call("POST", "/api/download", ME, {"url": "https://evil.example/?v=youtu.be/abc"})[0], 400)

    def test_manifest_type(self):
        self.assertEqual(self.call("GET", "/manifest.webmanifest")[2].getheader("Content-Type"), "application/manifest+json")


if __name__ == "__main__":
    unittest.main()
