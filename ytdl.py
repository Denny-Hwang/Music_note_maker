"""
YouTube 영상 다운로드 공용 모듈 (yt-dlp 래퍼).

Streamlit 앱(app.py)과 로컬 도우미 서버(local_server.py)가 함께 사용한다.
"""

import os
import re
import shutil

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


def find_js_runtimes() -> dict:
    """yt-dlp 가 YouTube 를 풀 때 쓰는 JavaScript 실행기(deno 또는 node 22 이상)를 찾는다.

    로그인할 때 자동으로 켜진 도우미는 PATH 가 짧아 못 찾는 일이 많으므로 흔한 설치 위치도 본다.
    """
    extra = ["/opt/homebrew/bin", "/usr/local/bin", os.path.expanduser("~/.deno/bin")]
    path = os.pathsep.join([os.environ.get("PATH", ""), *extra])
    found = {name: shutil.which(name, path=path) for name in ("deno", "node")}
    return {name: {"path": p} for name, p in found.items() if p}


def download_youtube_video(
    url: str,
    dst_dir: str,
    max_height: int,
    progress_cb=None,
    cookiefile: str | None = None,
    cookiesfrombrowser: str | None = None,
    proxy: str | None = None,
    browser_compatible: bool = False,
    info_cb=None,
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
    runtimes = find_js_runtimes()
    if runtimes:
        base_opts["js_runtimes"] = runtimes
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
            if info_cb is not None:
                info_cb(info)
            return _resolve_downloaded_path(dst_dir, prepared)
        except Exception as e:  # noqa: BLE001
            last_err = e
            # 봇 차단/DRM/포맷 미탐색은 다른 client로 재시도, 그 외 오류는 즉시 전달
            if _should_retry_other_client(str(e)):
                continue
            raise

    raise last_err if last_err else RuntimeError("영상 다운로드에 실패했습니다.")


# ──────────────────────────────────────────────
# 곡 이름 추출 / 파일 이름 정리 (docs/app.js 의 guessSongTitle 과 같은 규칙)
# ──────────────────────────────────────────────
_VIDEO_EXT_RE = re.compile(r"\.(mp4|webm|mkv|mov|avi|m4v|flv|wmv|3gp)$", re.IGNORECASE)
_DOWNLOADER_RE = re.compile(
    r"^\s*(?:ytdown|y2mate|ssyoutube|savefrom|ytmp3|ytmp4|yt1s|snapsave|"
    r"loader|cobalt|9convert|x2download|ssstik)[\w.]*\s*[-_|]\s*",
    re.IGNORECASE,
)
_YT_ID_TAIL_RE = re.compile(r"\s*[\[(][\w-]{11}[\])]\s*$")
_RES_RE = re.compile(
    r"[\s_\-]*[\[(]?\b(?:\d{3,4}p(?:60|50|30)?|4k|8k|hd|fhd|uhd)\b[\])]?",
    re.IGNORECASE,
)
_DUP_SUFFIX_RE = re.compile(r"\s*\(\d{1,2}\)\s*$")
_TAG_WORDS = (
    "악보|합창악보|합창곡|합창|혼성합창|여성합창|남성합창|(?:혼성|여성|남성)?\\d부|동요|성가|찬양|"
    "파트(?:연습|별)?|연습용?|가사|자막|반주|mr|ar|"
    "satb|ssa|ssaa|ttbb|sa|tb|score|sheet\\s*music|sheet|lyrics?|practice|"
    "official|audio|video|m/?v|full|ver\\.?|version|hd|4k|\\d{3,4}p"
)
_TAG_RE = re.compile(r"[\[(【「『{][^\])】」』}]*?(?:%s)[^\])】」』}]*[\])】」』}]" % _TAG_WORDS, re.IGNORECASE)
_EDGE_WORD_RE = re.compile(
    r"^(?:%s)(?:[\s\-_|·~:]+|$)|(?:^|[\s\-_|·~:]+)(?:%s)$" % (_TAG_WORDS, _TAG_WORDS),
    re.IGNORECASE,
)
_SEP_EDGE_RE = re.compile(r"^[\s\-_|·~:.,]+|[\s\-_|·~:.,]+$")
_UNSAFE_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def guess_song_title(name: str) -> str:
    """영상 파일 이름/유튜브 제목에서 곡 이름을 추정한다.

    예) "ytdown.to - [합창악보] 사랑으로 (SATB) 1080p.mp4" → "사랑으로"
    추정이 실패하면 확장자만 뗀 원래 이름을 돌려준다.
    """
    if not name:
        return ""
    base = re.split(r"[\\/]", name.strip())[-1]
    base = _VIDEO_EXT_RE.sub("", base)
    original = base.replace("_", " ").strip()
    t = _DOWNLOADER_RE.sub("", base)
    t = t.replace("_", " ")
    t = _YT_ID_TAIL_RE.sub("", t)
    t = _DUP_SUFFIX_RE.sub("", t)
    t = _TAG_RE.sub(" ", t)
    t = _RES_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t)
    for _ in range(5):
        before = t
        t = _SEP_EDGE_RE.sub("", t)
        t = _EDGE_WORD_RE.sub("", t)
        if t == before:
            break
    t = re.sub(r"\s+", " ", t).strip()
    return t or _SEP_EDGE_RE.sub("", original)


def safe_filename(name: str, fallback: str = "악보") -> str:
    """파일 이름으로 쓸 수 없는 문자를 정리한다."""
    t = _UNSAFE_RE.sub("_", name or "")
    t = re.sub(r"\s+", " ", t).strip().strip(".").strip()
    return t[:100].strip() or fallback
