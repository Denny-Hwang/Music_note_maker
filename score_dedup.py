"""
악보 프레임 중복 제거 (전환 효과로 겹친 프레임 배제).

악보 영상은 페이지가 넘어갈 때 크로스페이드로 이전/다음 페이지가 겹쳐 보이는
프레임이 생긴다. 예전에는 "먼저 나온 프레임"을 남겼기 때문에, 겹친 프레임이
깨끗한 페이지보다 먼저 샘플링되면 깨끗한 쪽이 중복으로 지워지는 문제가 있었다.

개선된 규칙 (docs/app.js 의 같은 로직과 동일):
1. 같은 페이지로 판단되는 프레임끼리는 "더 깨끗한"(겹침 점수가 낮은) 프레임을 남긴다.
2. 잠깐만 나타나고(전환 구간) 다른 페이지들보다 확연히 겹쳐 보이는 프레임은 버린다.

겹침 점수(ghost score): 잉크(배경보다 어두운 픽셀) 중 진한 검정이 아닌 회색 픽셀의
비율. 반투명하게 겹친 음표·가사는 회색으로 나타나므로 점수가 올라간다.
"""

from __future__ import annotations

import math

import cv2
import imagehash
import numpy as np
from PIL import Image

GHOST_W = 480            # 겹침 점수 계산용 다운스케일 폭
REPLACE_MARGIN = 0.01    # 이만큼 이상 더 깨끗해야 대표 프레임 교체
GHOST_RATIO = 1.08       # 기준(중앙값)보다 8% 이상 높으면 겹친 프레임으로 간주
GHOST_MIN_DIFF = 0.02    # 단, 절대 차이도 이 이상이어야 함
TRANSIENT_SEC = 1.5      # 이 시간 이하로만 보인 프레임만 전환 프레임 후보


def ghost_score(frame_bgr: np.ndarray) -> float:
    """겹침 점수 (0~1, 높을수록 반투명하게 겹친 잉크가 많음)."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w > GHOST_W:
        gray = cv2.resize(gray, (GHOST_W, max(1, round(h * GHOST_W / w))), interpolation=cv2.INTER_AREA)
    bg = float(np.median(gray))
    ink = int(np.count_nonzero(gray < bg - 30))
    if ink == 0:
        return 0.0
    dark = int(np.count_nonzero(gray < bg * 0.5))
    return 1.0 - dark / ink


class Deduper:
    """프레임을 하나씩 받아 같은 페이지끼리 묶는다 (스트리밍용).

    add() 로 분석한 프레임을 넣고, 직전 분석 프레임과 사실상 같은 프레임은
    repeat() 로 해시 계산 없이 묶음 횟수만 올린다.
    """

    def __init__(self, threshold: int, interval: float = 1.0):
        self.threshold = threshold
        self.interval = interval
        self.entries: list[dict] = []
        self._last: dict | None = None  # 마지막으로 add() 된 프레임이 들어간 묶음

    def add(self, frame: np.ndarray, ts: float) -> None:
        h = imagehash.phash(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        g = ghost_score(frame)

        best, best_d = None, self.threshold
        for e in self.entries:
            d = h - e["hash"]
            if d < best_d:
                best, best_d = e, d

        if best is None:
            best = {"frame": frame, "ts": ts, "hash": h, "ghost": g,
                    "first": ts, "last": ts, "count": 1}
            self.entries.append(best)
        else:
            best["count"] += 1
            best["last"] = ts
            if g < best["ghost"] - REPLACE_MARGIN:
                best.update(frame=frame, ts=ts, hash=h, ghost=g)
        self._last = best

    def repeat(self, ts: float) -> None:
        """직전 add() 프레임과 같은 화면이 다시 나옴."""
        if self._last is not None:
            self._last["count"] += 1
            self._last["last"] = ts

    @property
    def raw_count(self) -> int:
        return len(self.entries)

    def result(self) -> list[tuple[np.ndarray, float]]:
        kept = drop_transition_entries(self.entries, self.interval, self.threshold)
        return [(e["frame"], e["ts"]) for e in kept]


def remove_duplicates(
    frames: list[tuple[np.ndarray, float]], threshold: int, interval: float = 1.0
) -> list[tuple[np.ndarray, float]]:
    """perceptual hash 로 중복 제거 + 전환(겹침) 프레임 배제."""
    d = Deduper(threshold, interval)
    for frame, ts in frames:
        d.add(frame, ts)
    return d.result()


def drop_transition_entries(entries: list[dict], interval: float, threshold: int) -> list[dict]:
    """전환(겹침) 프레임 제거.

    잠깐만 보였고(전환 구간) 다른 페이지보다 확연히 겹쳐 보이는 항목 중,
    시간상 이웃한 깨끗한 페이지와 닮은 것만 제거한다. 겹친 프레임이 그 페이지의
    유일한 기록이라면(깨끗한 순간이 샘플링되지 않음) 페이지를 잃지 않도록 남긴다.
    """
    if len(entries) < 2:
        return entries
    stable = [e["ghost"] for e in entries if e["count"] >= 2] or [e["ghost"] for e in entries]
    base = float(np.median(stable))
    limit = max(base * GHOST_RATIO, base + GHOST_MIN_DIFF)
    max_count = max(1, math.ceil(TRANSIENT_SEC / max(interval, 1e-6) - 1e-9))

    cand = {
        i for i, e in enumerate(entries)
        if e["count"] <= max_count and e["last"] - e["first"] <= TRANSIENT_SEC + 1e-9 and e["ghost"] > limit
    }
    near = 2 * threshold
    drop = set()
    for i in cand:
        prev = next((j for j in range(i - 1, -1, -1) if j not in cand), None)
        nxt = next((j for j in range(i + 1, len(entries)) if j not in cand), None)
        if any(j is not None and entries[i]["hash"] - entries[j]["hash"] < near for j in (prev, nxt)):
            drop.add(i)
    return [e for i, e in enumerate(entries) if i not in drop]
