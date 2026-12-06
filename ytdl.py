"""
YouTube 영상 다운로드 공용 모듈 (yt-dlp 래퍼).

Streamlit 앱(app.py)과 로컬 도우미 서버(local_server.py)가 함께 사용한다.
"""

import os
import re

_YOUTUBE_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?v=|embed/|shorts/|live/)|youtu\.be/)[\w\-]+",
    re.IGNORECASE,
)


def is_valid_youtube_url(url: str) -> bool:
    """유튜브 URL 형식인지 간단히 검증."""
    return bool(url) and bool(_YOUTUBE_RE.search(url.strip()))


def _is_bot_block(msg: str) -> bool:
    """봇 확인/로그인 요구성 차단 메시지 여부."""
    m = msg.lower()
    return (
        "sign in to confirm" in m
        or "confirm you" in m
        or "not a bot" in m
        or "bot" in m
    )


def _is_drm(msg: str) -> bool:
    """DRM 보호 영상 메시지 여부."""
    return "drm" in msg.lower()


def _should_retry_other_client(msg: str) -> bool:
    """다른 player_client로 재시도할 가치가 있는 오류인지.

    봇 차단, DRM(tv 클라이언트가 일반 영상에 DRM 플래그를 잘못 붙이는
    알려진 이슈 포함), 포맷 미탐색, 403 차단은 client 전환으로
    해결되는 경우가 있다.
    """
    m = msg.lower()
    return (
        _is_bot_block(msg)
        or _is_drm(msg)
        or "requested format is not available" in m
        or "http error 403" in m
        or "fragment" in m
    )


def _resolve_downloaded_path(dst_dir: str, prepared: str) -> str:
    """prepare_filename 결과와 실제 파일이 다를 수 있어 실제 파일을 탐색."""
    if os.path.exists(prepared):
        return prepared
    candidates = [
        os.path.join(dst_dir, f)
        for f in os.listdir(dst_dir)
        if f.startswith("yt_video.") and not f.endswith(".part")
    ]
    if not candidates:
        raise RuntimeError("다운로드된 영상 파일을 찾을 수 없습니다.")
    return max(candidates, key=os.path.getsize)


def download_youtube_video(
    url: str,
    dst_dir: str,
    max_height: int,
    progress_cb=None,
    cookiefile: str | None = None,
    cookiesfrombrowser: str | None = None,
    proxy: str | None = None,
    browser_compatible: bool = False,
) -> str:
    """yt-dlp로 유튜브 영상을 다운로드하고 저장된 파일 경로를 반환.

    악보 프레임 추출용이므로 오디오는 생략하고 해상도 상한을 두어 빠르게 받는다.
    봇 확인/오탐 DRM/403 차단 시 여러 player_client와 missing_pot 포맷으로
    자동 재시도한다.

    browser_compatible=True 이면 브라우저 <video>가 바로 디코딩할 수 있는
    코덱(H.264 mp4 → VP9 webm 순)을 우선 선택한다 (정적 웹앱용).
    """
    import yt_dlp

    def _hook(d):
        if progress_cb is None:
            return
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            done = d.get("downloaded_bytes", 0)
            if total:
                progress_cb(min(done / total, 1.0), "downloading")
        elif d.get("status") == "finished":
            progress_cb(1.0, "finished")

    h = f"[height<={max_height}]"
    if browser_compatible:
        fmt = (
            f"bestvideo{h}[vcodec^=avc1]/"
            f"bestvideo{h}[vcodec^=vp09]/bestvideo{h}[vcodec^=vp9]/"
            f"best{h}[ext=mp4]/best{h}/best"
        )
    else:
        fmt = f"bestvideo{h}[ext=mp4]/bestvideo{h}/best{h}/best"

    base_opts = {
        # 오디오 불필요 → video-only 우선, 해상도 상한 적용, 폴백으로 progressive/best
        "format": fmt,
        "outtmpl": os.path.join(dst_dir, "yt_video.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_hook],
        "retries": 3,
        "socket_timeout": 30,
    }
    if cookiefile:
        base_opts["cookiefile"] = cookiefile
    if cookiesfrombrowser:
        base_opts["cookiesfrombrowser"] = (cookiesfrombrowser,)
    if proxy:
        base_opts["proxy"] = proxy

    # 차단 우회를 위한 extractor_args 시도 순서
    # - web_embedded를 tv보다 먼저: tv 클라이언트의 오탐 DRM 이슈 회피
    # - 마지막 두 개는 PO 토큰 없이 숨겨진 포맷을 강제 사용(missing_pot)
    ea_attempts = [
        None,
        {"player_client": ["web_embedded"]},
        {"player_client": ["tv"]},
        {"player_client": ["ios"]},
        {"player_client": ["android"]},
        {"player_client": ["mweb"]},
        {"formats": ["missing_pot"]},
        {"player_client": ["web_embedded", "tv"], "formats": ["missing_pot"]},
    ]
    last_err: Exception | None = None

    for ea in ea_attempts:
        opts = dict(base_opts)
        if ea:
            opts["extractor_args"] = {"youtube": ea}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                prepared = ydl.prepare_filename(info)
            return _resolve_downloaded_path(dst_dir, prepared)
        except Exception as e:  # noqa: BLE001
            last_err = e
            # 봇 차단/DRM/포맷 미탐색은 다른 client로 재시도, 그 외 오류는 즉시 전달
            if _should_retry_other_client(str(e)):
                continue
            raise

    raise last_err if last_err else RuntimeError("영상 다운로드에 실패했습니다.")
