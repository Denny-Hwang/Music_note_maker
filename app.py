"""
합창 악보 추출기 - Streamlit 웹앱
악보 영상 업로드 → 악보 프레임 자동 추출 → 중복 제거 → 인터랙티브 크롭 → A4 PDF/PNG 내보내기
"""

import os
import shutil
import tempfile

import cv2
import imagehash
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_cropper import st_cropper

from exporter import (
    DEFAULT_QUALITY,
    QUALITY_PRESETS,
    create_auto_layout_pdf,
    create_image_zip,
    create_individual_pdf,
)
from frame_extract import extract_score_frames, find_candidates, ghost_limit, video_info
from ytdl import (
    _is_bot_block,
    _is_drm,
    download_youtube_video,
    guess_song_title,
    is_valid_youtube_url,
    safe_filename,
)

# ──────────────────────────────────────────────
# 페이지 설정
# ──────────────────────────────────────────────
st.set_page_config(page_title="악보 추출기", layout="wide")


# ──────────────────────────────────────────────
# Session state 초기화
# ──────────────────────────────────────────────
def _init_state():
    defaults = {
        "extracted_frames": [],
        "timestamps": [],
        "selected": [],
        "individual_crops": {},
        "applied_crop": None,       # 전체 적용된 크롭 값
        "show_preview": False,
        "export_name": "",          # 내보내기 파일 이름 (곡 이름)
        "video_path": "",           # 추출에 쓴 영상 (구간 다시 추출용)
        "video_dir": "",
        "video_duration": 0.0,
        "rescan_candidates": [],    # 구간 다시 추출 후보 [{"img", "ts"}]
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ──────────────────────────────────────────────
# 유틸리티 함수
# ──────────────────────────────────────────────
# YouTube 다운로드 관련 함수는 ytdl.py(공용 모듈)로 분리


def apply_crop(img: Image.Image, top: float, bottom: float, left: float, right: float) -> Image.Image:
    """퍼센트 기반 크롭 적용."""
    w, h = img.size
    x1 = int(w * left / 100)
    y1 = int(h * top / 100)
    x2 = int(w * (100 - right) / 100)
    y2 = int(h * (100 - bottom) / 100)
    if x2 <= x1 or y2 <= y1:
        return img
    return img.crop((x1, y1, x2, y2))


def create_crop_preview(img: Image.Image, top: float, bottom: float, left: float, right: float) -> Image.Image:
    """크롭 미리보기: 반투명 오버레이 + 빨간 테두리."""
    preview = img.copy().convert("RGBA")
    overlay = Image.new("RGBA", preview.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    w, h = img.size
    x1 = int(w * left / 100)
    y1 = int(h * top / 100)
    x2 = int(w * (100 - right) / 100)
    y2 = int(h * (100 - bottom) / 100)

    # 반투명 마스크 (크롭 영역 밖)
    mask_color = (0, 0, 0, 120)
    if y1 > 0:
        draw.rectangle([0, 0, w, y1], fill=mask_color)
    if y2 < h:
        draw.rectangle([0, y2, w, h], fill=mask_color)
    if x1 > 0:
        draw.rectangle([0, y1, x1, y2], fill=mask_color)
    if x2 < w:
        draw.rectangle([x2, y1, w, y2], fill=mask_color)

    # 빨간 테두리
    border_width = max(2, min(w, h) // 200)
    draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0, 255), width=border_width)

    preview = Image.alpha_composite(preview, overlay)
    return preview.convert("RGB")


def get_cropped_images(frames, selected, applied_crop, individual_crops):
    """선택된 프레임에 크롭을 적용한 이미지 리스트 반환."""
    images = []
    for i, img in enumerate(frames):
        if not selected[i]:
            continue
        ind_crop = individual_crops.get(i)
        if ind_crop:
            images.append(apply_crop(img, **ind_crop))
        elif applied_crop:
            images.append(apply_crop(img, **applied_crop))
        else:
            images.append(img)
    return images


# ──────────────────────────────────────────────
# 프레임 목록 변경 도우미
# ──────────────────────────────────────────────
_FRAME_WIDGET_PREFIXES = ("sel_", "use_ind_", "ind_top_", "ind_bot_", "ind_left_", "ind_right_")


def _reset_frame_widgets():
    """프레임 index 기반 위젯 상태를 지운다 (프레임 목록이 바뀐 뒤 어긋나지 않도록).

    위젯들은 selected / individual_crops 에서 값을 다시 읽어 그려진다.
    """
    for k in list(st.session_state.keys()):
        if isinstance(k, str) and k.startswith(_FRAME_WIDGET_PREFIXES) and k[k.rfind("_") + 1:].isdigit():
            del st.session_state[k]


def _add_rescan_candidates():
    """구간 다시 추출에서 고른 후보를 시간 순서에 맞춰 끼워 넣는다."""
    picked = [
        c for k, c in enumerate(st.session_state.rescan_candidates)
        if st.session_state.get(f"rescan_pick_{k}")
    ]
    if not picked:
        return
    ss = st.session_state
    rows = [
        {"img": img, "ts": ts, "sel": sel, "crop": ss.individual_crops.get(i)}
        for i, (img, ts, sel) in enumerate(zip(ss.extracted_frames, ss.timestamps, ss.selected))
    ]
    rows += [{"img": c["img"], "ts": c["ts"], "sel": True, "crop": None} for c in picked]
    rows.sort(key=lambda r: r["ts"])
    ss.extracted_frames = [r["img"] for r in rows]
    ss.timestamps = [r["ts"] for r in rows]
    ss.selected = [r["sel"] for r in rows]
    ss.individual_crops = {i: r["crop"] for i, r in enumerate(rows) if r["crop"]}
    for k in range(len(ss.rescan_candidates)):
        ss.pop(f"rescan_pick_{k}", None)
    ss.rescan_candidates = []
    ss.rescan_added = len(picked)
    for _k in ("_png_data", "_auto_pdf_data", "_ind_pdf_data"):
        ss.pop(_k, None)
    _reset_frame_widgets()


# ──────────────────────────────────────────────
# 사이드바
# ──────────────────────────────────────────────
st.sidebar.title("🎵 악보 추출기")
st.sidebar.markdown("YouTube 링크를 넣거나 영상 파일을 업로드하면 악보 프레임을 자동 추출합니다.")

input_mode = st.sidebar.radio(
    "입력 방식",
    ["YouTube 링크", "파일 업로드"],
    horizontal=True,
    key="input_mode",
)

youtube_url = ""
uploaded_video = None


def _default_proxy() -> str:
    """secrets 또는 환경변수에 설정된 프록시 URL (UI 없이 조용히 적용)."""
    try:
        p = st.secrets.get("YTDLP_PROXY", "")
    except Exception:
        p = ""
    return p or os.environ.get("YTDLP_PROXY", "")


proxy_url = _default_proxy()

if input_mode == "YouTube 링크":
    youtube_url = st.sidebar.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v=...",
        help="악보가 포함된 유튜브 영상 링크를 붙여넣으세요.",
    )
    max_res = st.sidebar.select_slider(
        "다운로드 최대 해상도",
        options=[480, 720, 1080, 1440, 2160],
        value=1080,
        help="악보 글자가 선명하려면 720p 이상을 권장합니다.",
    )

    _ytdown_url = (
        f"https://app.ytdown.to/en35/?url={youtube_url.strip()}"
        if youtube_url.strip()
        else "https://app.ytdown.to/en35/"
    )
    st.sidebar.caption(
        f"💡 다운로드가 실패하면 [ytdown.to에서 직접 받기]({_ytdown_url}) → "
        "받은 파일을 **파일 업로드**로 올려주세요."
    )
else:
    uploaded_video = st.sidebar.file_uploader(
        "영상 파일 업로드",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        help="악보가 포함된 영상 파일을 업로드하세요.",
    )
    max_res = 1080

st.sidebar.markdown("---")
st.sidebar.subheader("추출 설정")

frame_interval = st.sidebar.slider(
    "프레임 추출 간격 (초)", min_value=0.5, max_value=5.0, value=1.0, step=0.5
)
brightness_thresh = st.sidebar.slider(
    "밝기 임계값 (%)", min_value=20, max_value=80, value=40, step=5
)
st.sidebar.caption("화면의 흰 부분이 이 비율 이상이면 악보로 인식 · ↑ 엄격(악보가 빠질 수 있음) · ↓ 느슨(악보 아닌 화면도 섞임)")
hash_threshold = st.sidebar.slider(
    "중복 제거 임계값 (해밍 거리)", min_value=1, max_value=25, value=10, step=1
)
st.sidebar.caption("이보다 덜 다르면 같은 페이지로 보고 합침 · ↑ 많이 합침(비슷한 다른 페이지가 빠질 수 있음) · ↓ 덜 합침(같은 페이지가 여러 장 남음)")

extract_btn = st.sidebar.button("🎼 악보 추출 시작", width="stretch")

# ──────────────────────────────────────────────
# 메인 영역
# ──────────────────────────────────────────────
st.title("합창 악보 추출기")
st.caption("악보 영상 업로드 → 악보 프레임 추출 → 크롭 → PDF/PNG 내보내기")

# ── 추출 로직 ──
if extract_btn:
    use_url = input_mode == "YouTube 링크"
    has_input = (use_url and is_valid_youtube_url(youtube_url)) or (
        not use_url and uploaded_video is not None
    )

    if not has_input:
        if use_url:
            st.error("유효한 YouTube 링크를 입력해주세요.")
        else:
            st.error("사이드바에서 영상 파일을 업로드해주세요.")
    else:
        tmp_dir = tempfile.mkdtemp()
        keep_video = False
        try:
            with st.status("악보 추출 중...", expanded=True) as status:
                # 1) 입력 소스에서 영상 파일 준비
                if use_url:
                    st.write("YouTube 영상을 다운로드하고 있습니다...")
                    dl_progress = st.progress(0)

                    def _on_progress(ratio, phase):
                        dl_progress.progress(ratio)

                    video_title = {"title": ""}

                    try:
                        video_path = download_youtube_video(
                            youtube_url.strip(),
                            tmp_dir,
                            max_res,
                            _on_progress,
                            proxy=proxy_url.strip() or None,
                            info_cb=lambda info: video_title.update(title=info.get("title") or ""),
                        )
                        source_name = video_title["title"]
                        size_mb = os.path.getsize(video_path) / (1024 * 1024)
                        st.write(f"다운로드 완료 ({size_mb:.1f} MB)")
                    except Exception as e:
                        msg = str(e)
                        if _is_bot_block(msg):
                            _u = youtube_url.strip()
                            st.error("YouTube가 서버 접근을 차단했습니다(봇 확인 요구).")
                            st.markdown(
                                f"👉 [ytdown.to에서 이 영상 직접 받기](https://app.ytdown.to/en35/?url={_u}) "
                                "→ 받은 파일을 **파일 업로드** 방식으로 올려주세요."
                            )
                        elif _is_drm(msg):
                            st.error(
                                "🔒 DRM으로 보호된 영상입니다. "
                                "이런 영상은 어떤 다운로더로도 받을 수 없습니다."
                            )
                            _u = youtube_url.strip()
                            st.markdown(
                                "YouTube 영화·렌탈·일부 공식 프리미엄 콘텐츠는 스트림이 암호화되어 "
                                "다운로드가 원천 차단됩니다. 단, 일반 영상인데 이 오류가 나왔다면 "
                                "오탐일 수 있습니다.\n\n"
                                "**대안**\n"
                                f"- 외부 다운로더로 시도: [ytdown.to로 이 영상 열기](https://app.ytdown.to/en35/?url={_u}) "
                                "→ 받아지면 **파일 업로드**로 올려주세요.\n"
                                "- 같은 악보의 **DRM 없는 다른 영상**을 찾아 링크를 넣어보세요.\n"
                                "- 화면에 악보가 보인다면 **화면 녹화**한 파일을 **파일 업로드** 방식으로 올려 추출할 수 있습니다."
                            )
                        elif "Private video" in msg or "unavailable" in msg.lower():
                            st.error("비공개이거나 사용할 수 없는 영상입니다. 다른 링크를 사용해주세요.")
                        else:
                            st.error(f"영상 다운로드 실패: {msg}")
                        status.update(label="다운로드 실패", state="error")
                        st.stop()
                else:
                    st.write("영상 파일을 준비하고 있습니다...")
                    source_name = uploaded_video.name
                    video_ext = os.path.splitext(uploaded_video.name)[1] or ".mp4"
                    video_path = os.path.join(tmp_dir, f"video{video_ext}")
                    with open(video_path, "wb") as vf:
                        vf.write(uploaded_video.getvalue())

                # 2) 프레임 추출 + 악보 감지 + 중복 제거 (읽으면서 바로 처리)
                st.write("악보 프레임을 찾고 있습니다...")
                progress_bar = st.progress(0)
                try:
                    unique_frames, stats = extract_score_frames(
                        video_path, frame_interval, brightness_thresh / 100, hash_threshold,
                        progress_cb=lambda r: progress_bar.progress(min(max(r, 0.0), 1.0)),
                    )
                except Exception as e:
                    st.error(f"프레임 추출 실패: {e}")
                    status.update(label="프레임 추출 실패", state="error")
                    st.stop()

                st.write(f"총 {stats['sampled']}개 지점 확인 · 악보 프레임 {stats['score']}개 감지됨")

                if not unique_frames:
                    st.warning("악보 프레임을 찾을 수 없습니다. 밝기 임계값을 조절해보세요.")
                    status.update(label="악보 미감지", state="error")
                    st.stop()

                dropped = stats["transition_dropped"]
                st.write(
                    f"고유 프레임 {len(unique_frames)}개 (중복 {stats['score'] - stats['unique']}개 제거"
                    + (f", 페이지 전환 중 겹친 프레임 {dropped}개 제외)" if dropped else ")")
                )
                status.update(label=f"추출 완료! (고유 프레임 {len(unique_frames)}개)", state="complete")

            # session_state에 저장
            pil_frames = []
            timestamps = []
            for frame, ts in unique_frames:
                pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                pil_frames.append(pil_img)
                timestamps.append(ts)

            st.session_state.extracted_frames = pil_frames
            st.session_state.timestamps = timestamps
            st.session_state.selected = [True] * len(pil_frames)
            st.session_state.individual_crops = {}
            st.session_state.applied_crop = None
            st.session_state.show_preview = False
            # 내보내기 파일 이름 기본값 = 영상 이름에서 추정한 곡 이름
            st.session_state.export_name = guess_song_title(source_name)
            for _k in ("_png_data", "_auto_pdf_data", "_ind_pdf_data"):
                st.session_state.pop(_k, None)
            _reset_frame_widgets()

            # 구간 다시 추출을 위해 영상은 남겨 두고, 이전 영상은 지운다
            if st.session_state.video_dir and st.session_state.video_dir != tmp_dir:
                shutil.rmtree(st.session_state.video_dir, ignore_errors=True)
            st.session_state.video_dir = tmp_dir
            st.session_state.video_path = video_path
            fps, total = video_info(video_path)
            st.session_state.video_duration = total / fps if fps else 0.0
            st.session_state.rescan_candidates = []
            keep_video = True

        finally:
            if not keep_video:
                shutil.rmtree(tmp_dir, ignore_errors=True)

# ── 결과 표시 ──
if st.session_state.extracted_frames:
    frames = st.session_state.extracted_frames
    timestamps = st.session_state.timestamps

    st.markdown("---")
    st.subheader(f"추출된 악보 프레임 ({len(frames)}개)")

    # ── 전체 크롭 설정 ──
    st.markdown("### ✂️ 전체 크롭 설정")
    st.caption("첫 번째 이미지를 기준으로 크롭 영역을 설정한 뒤, '전체 적용' 버튼을 눌러주세요.")

    crop_mode = st.radio(
        "크롭 방식 선택",
        ["이미지에서 드래그", "슬라이더", "숫자 입력"],
        horizontal=True,
        key="crop_mode",
    )

    ref_img = frames[0]
    img_w, img_h = ref_img.size

    if crop_mode == "이미지에서 드래그":
        st.markdown("**첫 번째 이미지에서 크롭 영역을 드래그하세요**")
        cropped_result = st_cropper(
            ref_img,
            realtime_update=True,
            box_color="#FF0000",
            aspect_ratio=None,
            return_type="both",
            key="image_cropper",
        )
        # return_type="both" → (cropped_image, box_dict)
        if isinstance(cropped_result, tuple):
            _, box = cropped_result
        else:
            box = {"left": 0, "top": 0, "width": img_w, "height": img_h}

        crop_left = max(0.0, box["left"] / img_w * 100)
        crop_top = max(0.0, box["top"] / img_h * 100)
        crop_right = max(0.0, 100 - (box["left"] + box["width"]) / img_w * 100)
        crop_bottom = max(0.0, 100 - (box["top"] + box["height"]) / img_h * 100)
        st.caption(f"위: {crop_top:.1f}% | 아래: {crop_bottom:.1f}% | 왼쪽: {crop_left:.1f}% | 오른쪽: {crop_right:.1f}%")

    elif crop_mode == "슬라이더":
        crop_h_range = st.slider(
            "좌우 크롭 범위 (%)",
            min_value=0.0, max_value=100.0, value=(0.0, 100.0), step=0.1,
            key="crop_h_slider",
        )
        crop_v_range = st.slider(
            "상하 크롭 범위 (%)",
            min_value=0.0, max_value=100.0, value=(0.0, 100.0), step=0.1,
            key="crop_v_slider",
        )
        crop_left = crop_h_range[0]
        crop_right = 100 - crop_h_range[1]
        crop_top = crop_v_range[0]
        crop_bottom = 100 - crop_v_range[1]

        st.markdown("**크롭 미리보기**")
        preview = create_crop_preview(ref_img, crop_top, crop_bottom, crop_left, crop_right)
        st.image(preview, width="stretch")

    else:  # 숫자 입력
        col_crop1, col_crop2, col_crop3, col_crop4 = st.columns(4)
        with col_crop1:
            crop_top = st.number_input("위 (%)", 0.0, 49.0, 0.0, step=0.1, format="%.1f", key="crop_top")
        with col_crop2:
            crop_bottom = st.number_input("아래 (%)", 0.0, 49.0, 0.0, step=0.1, format="%.1f", key="crop_bottom")
        with col_crop3:
            crop_left = st.number_input("왼쪽 (%)", 0.0, 49.0, 0.0, step=0.1, format="%.1f", key="crop_left")
        with col_crop4:
            crop_right = st.number_input("오른쪽 (%)", 0.0, 49.0, 0.0, step=0.1, format="%.1f", key="crop_right")

        st.markdown("**크롭 미리보기**")
        preview = create_crop_preview(ref_img, crop_top, crop_bottom, crop_left, crop_right)
        st.image(preview, width="stretch")

    # 전체 적용 버튼
    col_apply1, col_apply2 = st.columns(2)
    with col_apply1:
        if st.button("✅ 전체 적용", width="stretch", type="primary"):
            pending = {"top": crop_top, "bottom": crop_bottom, "left": crop_left, "right": crop_right}
            if any(v > 0 for v in pending.values()):
                st.session_state.applied_crop = pending
            else:
                st.session_state.applied_crop = None
            st.session_state.show_preview = False
            st.rerun()
    with col_apply2:
        if st.button("🔄 크롭 초기화", width="stretch"):
            st.session_state.applied_crop = None
            st.session_state.individual_crops = {}
            st.session_state.show_preview = False
            st.rerun()

    # 현재 적용된 크롭 상태 표시
    ac = st.session_state.applied_crop
    if ac:
        st.success(f"적용된 크롭 — 위: {ac['top']:.1f}% | 아래: {ac['bottom']:.1f}% | 왼쪽: {ac['left']:.1f}% | 오른쪽: {ac['right']:.1f}%")
    else:
        st.info("크롭 미적용 (원본)")

    # ── 프레임 선택 ──
    st.markdown("### 📋 프레임 선택")
    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        if st.button("전체 선택", width="stretch"):
            st.session_state.selected = [True] * len(frames)
            st.rerun()
    with col_sel2:
        if st.button("전체 해제", width="stretch"):
            st.session_state.selected = [False] * len(frames)
            st.rerun()

    # ── 그리드 표시 (적용된 크롭 기준) ──
    cols_per_row = st.select_slider(
        "🔍 보기 크기",
        options=[4, 3, 2, 1],
        value=3,
        format_func=lambda n: {4: "작게", 3: "보통", 2: "크게", 1: "아주 크게"}[n],
        help="한 줄에 보이는 프레임 수를 조절합니다. 이미지에 마우스를 올리면 나오는 확대 버튼으로 전체 화면으로 볼 수도 있습니다.",
    )
    for row_start in range(0, len(frames), cols_per_row):
        cols = st.columns(cols_per_row)
        for col_idx in range(cols_per_row):
            i = row_start + col_idx
            if i >= len(frames):
                break
            with cols[col_idx]:
                # 개별 크롭 > 전체 적용 크롭 > 원본
                ind_crop = st.session_state.individual_crops.get(i)
                if ind_crop:
                    display_img = apply_crop(frames[i], **ind_crop)
                elif st.session_state.applied_crop:
                    display_img = apply_crop(frames[i], **st.session_state.applied_crop)
                else:
                    display_img = frames[i]

                st.image(display_img, caption=f"#{i + 1} ({timestamps[i]:.1f}초)", width="stretch")

                st.session_state.selected[i] = st.checkbox(
                    "선택", value=st.session_state.selected[i], key=f"sel_{i}"
                )

                # 개별 크롭 오버라이드
                with st.expander(f"개별 크롭 #{i + 1}"):
                    use_individual = st.checkbox(
                        "개별 크롭 사용", key=f"use_ind_{i}",
                        value=i in st.session_state.individual_crops,
                    )
                    if use_individual:
                        cur = st.session_state.individual_crops.get(i) or {}
                        ind_top = st.number_input("위 (%)", 0.0, 49.0, float(cur.get("top", 0.0)), step=0.1, format="%.1f", key=f"ind_top_{i}")
                        ind_bottom = st.number_input("아래 (%)", 0.0, 49.0, float(cur.get("bottom", 0.0)), step=0.1, format="%.1f", key=f"ind_bot_{i}")
                        ind_left = st.number_input("왼쪽 (%)", 0.0, 49.0, float(cur.get("left", 0.0)), step=0.1, format="%.1f", key=f"ind_left_{i}")
                        ind_right = st.number_input("오른쪽 (%)", 0.0, 49.0, float(cur.get("right", 0.0)), step=0.1, format="%.1f", key=f"ind_right_{i}")
                        st.session_state.individual_crops[i] = {
                            "top": ind_top,
                            "bottom": ind_bottom,
                            "left": ind_left,
                            "right": ind_right,
                        }
                    else:
                        st.session_state.individual_crops.pop(i, None)

    # ── 누락된 구간 다시 추출 ──
    if st.session_state.pop("rescan_added", 0):
        st.success("선택한 프레임을 추가했습니다.")
    video_ok = bool(st.session_state.video_path) and os.path.exists(st.session_state.video_path)
    # expander 는 재실행 때 접혀 버려 조작 중에 내용이 사라지므로, 상태가 유지되는 토글을 쓴다
    st.markdown("---")
    rescan_open = st.toggle("🔎 누락된 구간 다시 추출", key="rescan_open",
                            help="빠진 페이지가 있을 때 특정 프레임 앞/뒤 구간을 다시 확인합니다.")
    if rescan_open:
        if not video_ok:
            st.info("원본 영상이 없어 다시 추출할 수 없습니다. 영상을 다시 추출해주세요.")
        else:
            st.caption("빠진 페이지가 있으면, 그 근처 프레임을 기준으로 앞이나 뒤 구간을 촘촘히 다시 확인해 원하는 화면을 추가할 수 있습니다.")
            rc1, rc2, rc3 = st.columns(3)
            base = rc1.selectbox(
                "기준 프레임", list(range(len(frames))),
                format_func=lambda k: f"#{k + 1} ({timestamps[k]:.1f}초)", key="rescan_base",
            )
            direction = rc2.radio("방향", ["앞 구간", "뒤 구간"], horizontal=True, key="rescan_dir")
            step = rc3.select_slider("확인 간격 (초)", options=[0.25, 0.5, 1.0], value=0.5, key="rescan_step")
            if direction == "앞 구간":
                r_start = timestamps[base - 1] if base > 0 else 0.0
                r_end = timestamps[base]
            else:
                r_start = timestamps[base]
                r_end = timestamps[base + 1] if base + 1 < len(frames) else st.session_state.video_duration
            only_score = st.checkbox("악보로 보이는 화면만", value=True, key="rescan_only_score")
            st.caption(f"{r_start:.1f}초 ~ {r_end:.1f}초 구간을 {step}초 간격으로 확인합니다.")
            if st.button("🔎 후보 찾기", key="rescan_find"):
                with st.spinner("구간을 확인하고 있습니다..."):
                    found = find_candidates(
                        st.session_state.video_path, r_start, r_end, step,
                        brightness_thresh / 100 if only_score else None,
                    )
                for k in range(len(st.session_state.rescan_candidates)):
                    st.session_state.pop(f"rescan_pick_{k}", None)
                limit = ghost_limit([cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR) for im in frames])
                existing = [imagehash.phash(im) for im in frames]
                cand_list = []
                for f, ts, g in found:
                    img = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                    h = imagehash.phash(img)
                    cand_list.append({
                        "img": img, "ts": ts,
                        "ghost": limit is not None and g > limit,
                        # 이미 있는 프레임과 사실상 같은 화면 (구간 경계의 기준 프레임 등)
                        "similar": any(h - e < hash_threshold for e in existing),
                    })
                st.session_state.rescan_candidates = cand_list
                if not found:
                    st.warning("이 구간에서 새 화면을 찾지 못했습니다. 간격을 줄이거나 '악보로 보이는 화면만'을 끄고 다시 시도해보세요.")

            cands = st.session_state.rescan_candidates
            if cands:
                st.write(f"후보 {len(cands)}개 · 추가할 화면을 선택해주세요. (⚠️ 겹침 = 페이지 전환 중인 화면, 기존과 비슷 = 이미 있는 프레임과 같은 화면)")
                for row in range(0, len(cands), 4):
                    ccols = st.columns(4)
                    for j in range(4):
                        k = row + j
                        if k >= len(cands):
                            break
                        with ccols[j]:
                            st.image(cands[k]["img"], width="stretch")
                            label = f"{cands[k]['ts']:.1f}초"
                            if cands[k].get("ghost"):
                                label += " · ⚠️ 겹침"
                            elif cands[k].get("similar"):
                                label += " · 기존과 비슷"
                            st.checkbox(label, key=f"rescan_pick_{k}",
                                        help="페이지 전환 중이라 앞뒤 페이지가 겹쳐 보이는 화면" if cands[k].get("ghost") else None)
                st.button("➕ 선택한 프레임 추가", on_click=_add_rescan_candidates, type="primary", key="rescan_add")

    # ── 내보내기 ──
    st.markdown("---")
    st.subheader("📤 내보내기")

    selected_count = sum(st.session_state.selected)
    if selected_count == 0:
        st.warning("내보낼 프레임을 선택해주세요.")
    else:
        st.info(f"선택된 프레임: {selected_count}개")

        export_name = st.text_input(
            "파일 이름 (곡 이름)",
            key="export_name",
            placeholder="예: 사랑으로",
            help="영상 이름에서 곡 이름을 자동으로 추정했습니다. 원하는 이름으로 바꿀 수 있습니다.",
        )
        base_name = safe_filename(export_name)

        def _clear_exports():
            for _k in ("_png_data", "_auto_pdf_data", "_ind_pdf_data"):
                st.session_state.pop(_k, None)

        quality = st.selectbox(
            "화질 / 용량",
            list(QUALITY_PRESETS),
            index=list(QUALITY_PRESETS).index(DEFAULT_QUALITY),
            format_func=lambda k: QUALITY_PRESETS[k][0],
            key="export_quality",
            on_change=_clear_exports,
            help="악보는 흑백 JPEG로도 충분히 선명합니다. 컬러가 필요하면 고화질을 고르세요.",
        )

        def _size(b: bytes) -> str:
            return f"{len(b) / 1e6:.1f} MB" if len(b) >= 1e6 else f"{max(1, len(b) // 1000)} KB"

        # 최종 미리보기 (버튼으로 토글)
        if st.button("👀 최종 미리보기 보기/숨기기", width="stretch"):
            st.session_state.show_preview = not st.session_state.show_preview
            st.rerun()

        if st.session_state.show_preview:
            st.markdown("#### 최종 미리보기")
            preview_images = get_cropped_images(
                frames, st.session_state.selected,
                st.session_state.applied_crop, st.session_state.individual_crops,
            )
            for i, img in enumerate(preview_images):
                st.image(img, caption=f"score_{i + 1:03d}", width="stretch")

        # 내보내기 버튼들
        st.markdown("---")
        export_cols = st.columns(3)

        with export_cols[0]:
            st.markdown("**이미지 ZIP**")
            if st.button("📦 이미지 ZIP 생성", width="stretch", key="gen_png"):
                with st.spinner("이미지 ZIP 생성 중..."):
                    imgs = get_cropped_images(
                        frames, st.session_state.selected,
                        st.session_state.applied_crop, st.session_state.individual_crops,
                    )
                    st.session_state["_png_data"] = create_image_zip(imgs, base_name, quality)
            if st.session_state.get("_png_data"):
                st.download_button(
                    f"⬇️ 이미지 ZIP 다운로드 ({_size(st.session_state['_png_data'])})",
                    data=st.session_state["_png_data"],
                    file_name=f"{base_name}.zip",
                    mime="application/zip",
                    width="stretch",
                )

        with export_cols[1]:
            st.markdown("**A4 PDF (자동 배치)**")
            margin_mm = st.number_input("여백 (mm)", 5, 30, 10, key="pdf_margin")
            spacing_mm = st.number_input("이미지 간격 (mm)", 0, 20, 5, key="pdf_spacing")
            if st.button("📄 자동 배치 PDF 생성", width="stretch", key="gen_auto_pdf"):
                with st.spinner("PDF 생성 중..."):
                    imgs = get_cropped_images(
                        frames, st.session_state.selected,
                        st.session_state.applied_crop, st.session_state.individual_crops,
                    )
                    st.session_state["_auto_pdf_data"] = create_auto_layout_pdf(imgs, margin_mm, spacing_mm, quality)
            if st.session_state.get("_auto_pdf_data"):
                st.download_button(
                    f"⬇️ 자동 배치 PDF 다운로드 ({_size(st.session_state['_auto_pdf_data'])})",
                    data=st.session_state["_auto_pdf_data"],
                    file_name=f"{base_name}.pdf",
                    mime="application/pdf",
                    width="stretch",
                )

        with export_cols[2]:
            st.markdown("**개별 PDF**")
            if st.button("📄 개별 PDF 생성", width="stretch", key="gen_ind_pdf"):
                with st.spinner("PDF 생성 중..."):
                    imgs = get_cropped_images(
                        frames, st.session_state.selected,
                        st.session_state.applied_crop, st.session_state.individual_crops,
                    )
                    st.session_state["_ind_pdf_data"] = create_individual_pdf(imgs, quality)
            if st.session_state.get("_ind_pdf_data"):
                st.download_button(
                    f"⬇️ 개별 PDF 다운로드 ({_size(st.session_state['_ind_pdf_data'])})",
                    data=st.session_state["_ind_pdf_data"],
                    file_name=f"{base_name}_개별.pdf",
                    mime="application/pdf",
                    width="stretch",
                )
