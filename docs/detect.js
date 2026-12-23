/*
 * 악보 화면 판별 · 같은 페이지 비교 (순수 계산만, DOM 없음)
 *
 * 입력은 흑백 픽셀 배열뿐이라 브라우저와 Node(tests/)에서 똑같이 돌아간다.
 *
 * 판별: 화면이 얼마나 밝은지가 아니라 "간격이 고른 다섯 줄(오선)"이 있는지를 본다.
 *       그래서 회색 종이, 어두운 배경에 흰 악보, 테두리 안의 작은 악보,
 *       한두 마디만 있는 마지막 페이지도 악보로 인정한다.
 * 비교: 오선을 지우고 남은 음표·가사의 위치를 비교한다. 오선은 어느 페이지나 비슷해서
 *       그대로 비교하면 다른 페이지가 같아 보이고, 색으로 비교하면 진행 표시가
 *       움직일 때마다 다른 페이지로 보인다.
 */
(function (root) {
  "use strict";

  const INK_C = 10;          // 주변 평균보다 이만큼 어두우면(밝으면) 잉크
  const MIN_RUN = 0.045;     // 화면 폭 대비 이 길이 이상 이어진 가로줄만 오선 후보
  const BLOCK = 24;          // 비교용 칸 한 변(px)
  const BLOCK_SAME = 0.65;   // 칸 안의 잉크가 이만큼 겹치면 그 칸은 그대로인 것
  const PAPER_TOL = 40;      // 종이 밝기로 인정하는 오차 (형광 표시가 지나가는 칸도 종이로 본다)
  const TALL_RUN = 0.12;     // 화면 높이 대비 이보다 긴 세로줄은 진행 표시선·형광 테두리로 보고 비교에서 뺀다

  function toGray(imageData) {
    const { data, width, height } = imageData;
    const gray = new Uint8ClampedArray(width * height);
    for (let i = 0, p = 0; i < data.length; i += 4, p++) {
      gray[p] = (data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114) | 0;
    }
    return gray;
  }

  // 주변(정사각형) 평균과 비교해 잉크를 찾는다. dir=1 어두운 잉크, dir=-1 밝은 잉크
  function inkMasks(gray, w, h) {
    const iw = w + 1;
    const integral = new Uint32Array(iw * (h + 1));
    for (let y = 0; y < h; y++) {
      let rowSum = 0;
      for (let x = 0; x < w; x++) {
        rowSum += gray[y * w + x];
        integral[(y + 1) * iw + x + 1] = integral[y * iw + x + 1] + rowSum;
      }
    }
    const rad = Math.max(5, Math.round(w / 96));
    const diff = new Int16Array(w * h); // 주변 평균 - 픽셀
    for (let y = 0; y < h; y++) {
      const y1 = Math.max(0, y - rad);
      const y2 = Math.min(h - 1, y + rad) + 1;
      for (let x = 0; x < w; x++) {
        const x1 = Math.max(0, x - rad);
        const x2 = Math.min(w - 1, x + rad) + 1;
        const s =
          integral[y2 * iw + x2] - integral[y1 * iw + x2] - integral[y2 * iw + x1] + integral[y1 * iw + x1];
        diff[y * w + x] = s / ((x2 - x1) * (y2 - y1)) - gray[y * w + x];
      }
    }
    return (dir) => {
      const mask = new Uint8Array(w * h);
      for (let i = 0; i < mask.length; i++) if (diff[i] * dir >= INK_C) mask[i] = 1;
      return mask;
    };
  }

  // 긴 가로줄을 찾아 mask 에 2 로 표시하고, 줄 묶음 [{ y, x1, x2, len }] 을 돌려준다
  function findLines(mask, w, h) {
    const minRun = Math.max(12, Math.floor(w * MIN_RUN));
    const rows = [];
    for (let y = 0; y < h; y++) {
      const off = y * w;
      let len = 0;
      let x1 = w;
      let x2 = 0;
      let start = -1;
      let last = -1;
      const close = () => {
        if (start >= 0 && last - start + 1 >= minRun) {
          len += last - start + 1;
          if (start < x1) x1 = start;
          if (last > x2) x2 = last;
          for (let x = start; x <= last; x++) if (mask[off + x]) mask[off + x] = 2;
        }
        start = -1;
      };
      for (let x = 0; x < w; x++) {
        if (mask[off + x]) {
          if (start < 0) start = x;
          last = x;
        } else if (start >= 0 && x - last > 2) close();
      }
      close();
      if (len) rows.push({ y, len, x1, x2 });
    }
    const lines = [];
    for (const r of rows) {
      const g = lines[lines.length - 1];
      if (g && r.y - g.yEnd <= 1) {
        g.yEnd = r.y;
        g.wy += r.y * r.len;
        g.sum += r.len;
        g.len = Math.max(g.len, r.len);
        g.x1 = Math.min(g.x1, r.x1);
        g.x2 = Math.max(g.x2, r.x2);
      } else lines.push({ yEnd: r.y, wy: r.y * r.len, sum: r.len, len: r.len, x1: r.x1, x2: r.x2 });
    }
    return lines.map((g) => ({ y: g.wy / g.sum, len: g.len, x1: g.x1, x2: g.x2 }));
  }

  // 간격이 고른 다섯 줄 = 오선
  function findStaves(lines, h) {
    const staves = [];
    const maxGap = h * 0.06;
    let i = 0;
    while (i < lines.length) {
      let found = null;
      for (let j = i + 1; j < lines.length && !found; j++) {
        const s = lines[j].y - lines[i].y;
        if (s < 2.5) continue;
        if (s > maxGap) break;
        const tol = Math.max(1.2, s * 0.2);
        const picked = [i, j];
        let k = j + 1;
        while (picked.length < 5 && k < lines.length) {
          // 줄 위치는 1px 단위로 흔들리므로 바로 앞 줄에서 한 칸씩 재어 오차가 쌓이지 않게 한다
          const want = lines[picked[picked.length - 1]].y + s;
          if (lines[k].y > want + tol) break;
          if (Math.abs(lines[k].y - want) <= tol) picked.push(k);
          k++;
        }
        if (picked.length < 5) continue;
        const five = picked.map((n) => lines[n]);
        const x1 = Math.max(...five.map((l) => l.x1));
        const x2 = Math.min(...five.map((l) => l.x2));
        const longest = Math.max(...five.map((l) => l.x2 - l.x1));
        if (x2 - x1 < longest * 0.6) continue;
        found = {
          top: five[0].y,
          bottom: five[4].y,
          x1: Math.min(...five.map((l) => l.x1)),
          x2: Math.max(...five.map((l) => l.x2)),
          next: picked[4] + 1,
        };
      }
      if (found) {
        staves.push(found);
        i = found.next;
      } else i++;
    }
    return staves;
  }

  // 세로 악보 한 쪽이 통째로 작게 나오면 다섯 줄이 서로 붙어 하나씩 가려지지 않는다.
  // 그때는 양 끝이 나란한 긴 줄이 아주 많은지로 대신 판단한다
  const DENSE_LINES = 12;
  function denseBlock(lines, w) {
    const long = lines.filter((l) => l.len >= w * 0.2);
    let best = [];
    for (const a of long) {
      const same = long.filter((l) => Math.abs(l.x1 - a.x1) <= w * 0.03 && Math.abs(l.x2 - a.x2) <= w * 0.03);
      if (same.length > best.length) best = same;
    }
    if (best.length < DENSE_LINES) return null;
    return {
      top: best[0].y,
      bottom: best[best.length - 1].y,
      x1: Math.min(...best.map((l) => l.x1)),
      x2: Math.max(...best.map((l) => l.x2)),
    };
  }

  // 찾은 가로줄(mask 2)의 평균 밝기
  function lineLevel(gray, mask) {
    let sum = 0;
    let n = 0;
    for (let i = 0; i < mask.length; i++)
      if (mask[i] === 2) {
        sum += gray[i];
        n++;
      }
    return n ? sum / n : 0;
  }

  function medianIn(gray, w, box) {
    const hist = new Uint32Array(256);
    let n = 0;
    for (let y = Math.floor(box.top); y <= box.bottom; y++)
      for (let x = Math.floor(box.x1); x <= box.x2; x++) {
        hist[gray[y * w + x]]++;
        n++;
      }
    let acc = 0;
    for (let v = 0; v < 256; v++) {
      acc += hist[v];
      if (acc * 2 >= n) return v;
    }
    return 255;
  }

  // 음표 기둥보다 훨씬 긴 세로줄을 mask 에 2 로 표시 (진행 표시선, 형광 칸 테두리, 큰 괄호)
  function markTallLines(mask, w, h) {
    const minRun = Math.max(20, Math.floor(h * TALL_RUN));
    for (let x = 0; x < w; x++) {
      let start = -1;
      let last = -1;
      const close = () => {
        if (start >= 0 && last - start + 1 >= minRun) {
          for (let y = start; y <= last; y++) if (mask[y * w + x]) mask[y * w + x] = 2;
        }
        start = -1;
      };
      for (let y = 0; y < h; y++) {
        if (mask[y * w + x]) {
          if (start < 0) start = y;
          last = y;
        } else if (start >= 0 && y - last > 2) close();
      }
      close();
    }
  }

  // 폭 k 창의 이동 최댓값(sign=1)·최솟값(-1)을 제자리에서 계산. step 은 옆 픽셀까지 거리(가로 1, 세로 w),
  // step 이 음수면 창이 왼쪽·위로 열린다. 창을 두 배씩 늘려 가므로 창이 커도 빠르다
  function slide(a, step, k, sign) {
    const n = a.length;
    for (let size = 1; size < k; ) {
      const add = Math.min(size, k - size);
      const o = Math.abs(step) * add;
      if (step > 0 && sign > 0) for (let i = 0; i < n - o; i++) { if (a[i + o] > a[i]) a[i] = a[i + o]; }
      else if (step > 0) for (let i = 0; i < n - o; i++) { if (a[i + o] < a[i]) a[i] = a[i + o]; }
      else if (sign > 0) for (let i = n - 1; i >= o; i--) { if (a[i - o] > a[i]) a[i] = a[i - o]; }
      else for (let i = n - 1; i >= o; i--) { if (a[i - o] < a[i]) a[i] = a[i - o]; }
      size += add;
    }
  }

  /*
   * 오선과 긴 세로줄을 뺀 음표·가사의 픽셀 지도 (1 = 잉크).
   * 진행 표시 칸의 가장자리도 주변 평균보다 어두워 잉크로 잡히므로, 글자보다 큰 얼룩은 남기고
   * 글자만 메운 바탕과 비교해 실제로 어두운(밝은) 것만 남긴다.
   */
  function signature(gray, mask, w, dir) {
    const k = 2 * Math.max(5, Math.round(w / 96)) + 1;
    const bg = new Uint8Array(gray);
    for (const step of [1, w]) slide(bg, step, k, dir);
    for (const step of [-1, -w]) slide(bg, step, k, -dir);
    const sig = new Uint8Array(mask.length);
    for (let i = 0; i < mask.length; i++) if (mask[i] === 1 && (bg[i] - gray[i]) * dir >= INK_C) sig[i] = 1;
    return sig;
  }

  /*
   * 두 화면의 음표·가사가 얼마나 같은지 (0~1).
   * 화면을 작은 칸으로 나눠 "내용이 그대로인 칸"의 잉크 비율을 센다. 전체 평균으로 재면
   * 음표는 같고 가사만 다른 2절이 같은 페이지로 묻히기 때문이다.
   */
  function similarity(a, b, w) {
    if (!a || !b || a.length !== b.length) return 0;
    const bw = Math.ceil(w / BLOCK);
    const n = bw * Math.ceil(a.length / w / BLOCK);
    const ink = new Uint32Array(n);
    const hit = new Uint32Array(n);
    for (let i = 0; i < a.length; i++) {
      const both = a[i] + b[i];
      if (!both) continue;
      const x = i % w;
      const k = (((i - x) / w / BLOCK) | 0) * bw + ((x / BLOCK) | 0);
      ink[k] += both;
      if (both === 2) hit[k] += 2;
    }
    let total = 0;
    let kept = 0;
    for (let k = 0; k < n; k++) {
      total += ink[k];
      if (hit[k] >= ink[k] * BLOCK_SAME) kept += ink[k];
    }
    return total ? kept / total : 1;
  }

  // sig 자리의 평균 밝기. 같은 페이지라도 나타나거나 사라지는 중이면 잉크가 옅다
  function inkLevel(gray, sig) {
    let sum = 0;
    let n = 0;
    for (let i = 0; i < sig.length; i++)
      if (sig[i]) {
        sum += gray[i];
        n++;
      }
    return n ? sum / n : 0;
  }

  // a 의 잉크 중 b 나 c 에도 있는 비율. 앞뒤 페이지가 겹친 화면이면 1 에 가깝다
  function coveredBy(a, b, c) {
    let ink = 0;
    let hit = 0;
    for (let i = 0; i < a.length; i++) {
      if (!a[i]) continue;
      ink++;
      if ((b && b[i]) || (c && c[i])) hit++;
    }
    return ink ? hit / ink : 0;
  }

  // 종이 안에서 잉크가 있는 영역 (0~1 비율). 여백을 자동으로 잘라낼 때 쓴다
  function contentBox(gray, mask, w, h, paper) {
    const row = new Uint32Array(h);
    const col = new Uint32Array(w);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        if (Math.abs(gray[y * w + x] - paper) <= PAPER_TOL) {
          row[y]++;
          col[x]++;
        }
    const range = (arr) => {
      const half = Math.max(...arr) / 2;
      let a = 0;
      let b = arr.length - 1;
      while (a < b && arr[a] < half) a++;
      while (b > a && arr[b] < half) b--;
      return [a, b];
    };
    let [y1, y2] = range(row);
    let [x1, x2] = range(col);
    // 테두리와 맞닿은 곳은 경계 자체가 잉크로 잡히므로 조금 안쪽만 본다
    if (y1 > 0) y1 += 3;
    if (y2 < h - 1) y2 -= 3;
    if (x1 > 0) x1 += 3;
    if (x2 < w - 1) x2 -= 3;
    let top = h;
    let bottom = -1;
    let left = w;
    let right = -1;
    for (let y = y1; y <= y2; y++)
      for (let x = x1; x <= x2; x++)
        if (mask[y * w + x]) {
          if (y < top) top = y;
          bottom = y;
          if (x < left) left = x;
          if (x > right) right = x;
        }
    if (bottom < 0) return null;
    return { left: left / w, right: (right + 1) / w, top: top / h, bottom: (bottom + 1) / h };
  }

  /*
   * 화면 하나 분석.
   * minPaper: 종이색(오선 주변 바탕색)이 화면에서 차지해야 하는 최소 비율 (0~1)
   * 반환: { isScore, staves, paper, paperRatio, dark, content, sig }
   */
  function analyze(gray, w, h, minPaper) {
    const maskFor = inkMasks(gray, w, h);
    for (const dir of [1, -1]) {
      const mask = maskFor(dir);
      const lines = findLines(mask, w, h);
      const staves = findStaves(lines, h);
      const box = staves.length
        ? {
            top: staves[0].top,
            bottom: staves[staves.length - 1].bottom,
            x1: Math.min(...staves.map((s) => s.x1)),
            x2: Math.max(...staves.map((s) => s.x2)),
          }
        : denseBlock(lines, w);
      if (!box) continue;
      const paper = medianIn(gray, w, box);
      if ((paper - lineLevel(gray, mask)) * dir < INK_C) continue; // 줄 사이 빈칸을 줄로 잘못 본 경우
      let same = 0;
      for (let i = 0; i < gray.length; i++) if (Math.abs(gray[i] - paper) <= PAPER_TOL) same++;
      const paperRatio = same / gray.length;
      if (paperRatio < minPaper) continue;
      markTallLines(mask, w, h);
      const content = contentBox(gray, mask, w, h, paper);
      return { isScore: true, staves, box, paper, paperRatio, dark: dir < 0, content, sig: signature(gray, mask, w, dir) };
    }
    return { isScore: false, staves: [], sig: null };
  }

  const api = { toGray, analyze, similarity, coveredBy, inkLevel };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ScoreDetect = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
