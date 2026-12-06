"""
영상에서 악보 프레임 추출 (Streamlit 앱용, docs/app.js 와 같은 흐름).

속도 개선
- 프레임을 시점마다 seek 하지 않고 처음부터 순서대로 읽는다. seek 는 매번
  직전 키프레임부터 다시 디코딩하므로 간격이 짧을수록 손해가 크다.
  (간격이 길면 seek 가 오히려 빨라 그때는 seek 를 쓴다)
- 읽으면서 바로 판별·중복 제거해 모든 프레임을 메모리에 모으지 않는다.
- 직전에 분석한 프레임과 사실상 같은 화면이면 악보 판별·해시 계산을 건너뛴다.
  악보 영상은 같은 페이지가 몇 초씩 멈춰 있어 대부분의 프레임이 여기에 해당한다.

악보 판별(is_score_frame)은 원본 해상도 그대로 수행해 결과가 바뀌지 않게 한다.
"""

from __future__ import annotations

from typing import Callable, Iterator

import cv2
import imagehash
import numpy as np
from PIL import Image

from score_dedup import Deduper, ghost_score

SEEK_MIN_INTERVAL = 4.0   # 이 간격(초) 이상이면 순차 읽기 대신 seek
THUMB_SIZE = (64, 36)     # 같은 화면 비교용 썸네일
SAME_DIFF = 0.5           # 썸네일 평균 밝기 차이가 이보다 작으면 같은 화면
# 재추출 후보의 '겹침' 표시 기준: 서로 다른 페이지끼리 비교하므로 중복 제거(8%)보다 넉넉히
OVERLAP_TAG_RATIO = 1.25
OVERLAP_TAG_MIN_DIFF = 0.06


def is_score_frame(frame: np.ndarray, brightness_threshold: float) -> bool:
    """밝기 + 수평선 감지로 악보 프레임 여부 판단."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 밝기 분석
    bright_ratio = np.mean(gray > 200)
    if bright_ratio < brightness_threshold:
        return False

    # 수평선 감지
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )
    h, w = binary.shape
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 5, 1))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)

    # 수평선이 있는 행 카운트
    row_sums = np.sum(horizontal, axis=1)
    line_rows = np.where(row_sums > w * 0.3 * 255)[0]

    if len(line_rows) == 0:
        return False

    # distinct 수평선 그룹 카운트 (10px 이상 간격)
    groups = 1
    for i in range(1, len(line_rows)):
        if line_rows[i] - line_rows[i - 1] > 10:
            groups += 1

    return groups >= 3


def video_info(video_path: str) -> tuple[float, int]:
    """(fps, 전체 프레임 수)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("영상 파일을 열 수 없습니다.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, total


def iter_frames(
    video_path: str, interval: float, start: float = 0.0, end: float | None = None
) -> Iterator[tuple[np.ndarray, float, float]]:
    """interval(초) 간격의 (frame, timestamp, 진행률 0~1) 를 순서대로 내보낸다."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("영상 파일을 열 수 없습니다.")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(fps * interval))
        first = max(0, int(round(start * fps)))
        last = total - 1 if end is None else min(total - 1, int(round(end * fps)))
        if last < first:
            return
        span = max(1, last - first)

        if interval >= SEEK_MIN_INTERVAL:
            idx = first
            while idx <= last:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, idx / fps, (idx - first) / span
                idx += step
            return

        if first > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        for idx in range(first, last + 1):
            if not cap.grab():
                break
            if (idx - first) % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            yield frame, idx / fps, (idx - first) / span
    finally:
        cap.release()


def _thumb(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, THUMB_SIZE, interpolation=cv2.INTER_AREA).astype(np.int16)


def extract_score_frames(
    video_path: str,
    interval: float,
    brightness_threshold: float,
    hash_threshold: int,
    progress_cb: Callable[[float], None] | None = None,
) -> tuple[list[tuple[np.ndarray, float]], dict]:
    """영상 → (고유 악보 프레임 목록, 통계)."""
    dedup = Deduper(hash_threshold, interval)
    stats = {"sampled": 0, "score": 0, "analyzed": 0}
    ref_thumb = None
    ref_is_score = False

    for frame, ts, ratio in iter_frames(video_path, interval):
        stats["sampled"] += 1
        thumb = _thumb(frame)
        same = ref_thumb is not None and float(np.mean(np.abs(thumb - ref_thumb))) < SAME_DIFF

        if same:
            if ref_is_score:
                stats["score"] += 1
                dedup.repeat(ts)
        else:
            stats["analyzed"] += 1
            ref_thumb = thumb
            ref_is_score = is_score_frame(frame, brightness_threshold)
            if ref_is_score:
                stats["score"] += 1
                dedup.add(frame, ts)

        if progress_cb and stats["sampled"] % 5 == 0:
            progress_cb(ratio)

    if progress_cb:
        progress_cb(1.0)
    result = dedup.result()
    stats["unique"] = dedup.raw_count
    stats["transition_dropped"] = dedup.raw_count - len(result)
    return result, stats


def ghost_limit(frames_bgr: list[np.ndarray]) -> float | None:
    """이미 추출된 프레임들의 겹침 점수 기준선 → 이보다 높으면 '겹침' 으로 표시."""
    if not frames_bgr:
        return None
    base = float(np.median([ghost_score(f) for f in frames_bgr]))
    return max(base * OVERLAP_TAG_RATIO, base + OVERLAP_TAG_MIN_DIFF)


def find_candidates(
    video_path: str,
    start: float,
    end: float,
    interval: float,
    brightness_threshold: float | None,
    max_count: int = 60,
) -> list[tuple[np.ndarray, float, float]]:
    """수동 재추출: 구간 안에서 서로 다른 화면들을 (frame, ts, 겹침 점수) 후보로 돌려준다.

    brightness_threshold 가 None 이면 악보 판별 없이 모든 화면을 후보로 삼는다.
    연속으로 같은 화면(썸네일·해시가 거의 같음)은 하나만 남긴다.
    """
    out: list[tuple[np.ndarray, float, float]] = []
    prev_thumb = None
    prev_hash = None
    for frame, ts, _ in iter_frames(video_path, interval, start, end):
        thumb = _thumb(frame)
        if prev_thumb is not None and float(np.mean(np.abs(thumb - prev_thumb))) < SAME_DIFF:
            continue
        prev_thumb = thumb
        if brightness_threshold is not None and not is_score_frame(frame, brightness_threshold):
            continue
        h = imagehash.phash(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if prev_hash is not None and h - prev_hash < 3:
            continue
        prev_hash = h
        out.append((frame, ts, ghost_score(frame)))
        if len(out) >= max_count:
            break
    return out
