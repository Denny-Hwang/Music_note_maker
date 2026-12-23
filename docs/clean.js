/*
 * 진행 표시 지우기: 같은 페이지를 여러 번 찍은 화면에서, 지나가는 표시(형광 칸, 재생 막대,
 * 색이 바뀌는 가사)를 빼고 악보만 남긴다.
 *
 * 화면을 작은 칸으로 나누고 칸마다 표시가 없는 화면만 골라 픽셀별 중앙값을 낸다. 표시가 한 곳에
 * 오래 머물러도 그 칸이 비어 있던 화면이 한 번만 있으면 지워진다.
 *  - 색 표시: 종이·잉크에는 없는 색이 칸에 섞인다
 *  - 회색 칸: 칸의 종이 밝기가 페이지 종이와 다르다
 *  - 페이지가 보이는 내내 표시가 덮고 있던 칸: 다른 칸에서 알아낸 표시색만큼 되돌린다
 *  - 가는 검은 막대: 색도 밝기도 음표와 같으므로 중앙값에 맡긴다
 */
(function (root) {
  "use strict";

  const TILES = 80;        // 가로 칸 수
  const COLOR_NOISE = 0.1; // 압축 때문에 생기는 색 번짐은 표시로 보지 않는다
  const COST_TOL = 0.012;  // 가장 깨끗한 화면과 이만큼까지는 똑같이 깨끗하다고 본다
  const DIRTY = 0.03;      // 칸의 종이색이 이보다 다르면 표시가 덮은 것
  const STRIP = 0.03;      // 칸의 이만큼이 표시색이면 일부가 덮인 것
  const ALWAYS = 0.2;      // 오선 가장자리의 회색은 칸의 이만큼을 채우지 못한다
  const TINT_TOL = 10;     // 표시색으로 인정하는 오차
  const STILL = 14;        // 화면 사이 차이가 이보다 작은 픽셀은 바뀌지 않은 것
  const CHANGED = 40;      // 결과가 이만큼 달라진 픽셀을 '지운 곳'으로 센다

  function middle(arr) {
    const a = Float64Array.from(arr).sort();
    return a.length ? a[a.length >> 1] : 0;
  }

  /*
   * frames: 같은 크기 RGBA 배열들 (frames[0] 이 대표 화면), dark: 어두운 배경에 흰 악보인가
   * 반환: { data, changed } changed = 대표 화면에서 달라진 픽셀 비율
   */
  function compose(frames, w, h, dark) {
    const n = frames.length;
    const out = new Uint8ClampedArray(frames[0]);
    if (n < 2) return { data: out, changed: 0 };
    const flip = dark ? 255 : 0; // 어두운 악보는 뒤집어서 흰 종이로 놓고 계산한다
    const T = Math.max(8, Math.round(w / TILES));
    const cols = Math.ceil(w / T);
    const rows = Math.ceil(h / T);
    const tiles = cols * rows;

    // 화면마다 똑같은 칸은 대표 화면을 그대로 쓴다
    const moved = new Uint8Array(tiles);
    for (let f = 1; f < n; f++) {
      const a = frames[0];
      const b = frames[f];
      for (let y = 0; y < h; y++) {
        const row = ((y / T) | 0) * cols;
        for (let x = 0; x < cols; x++) {
          if (moved[row + x]) continue;
          for (let i = (y * w + x * T) * 4, e = (y * w + Math.min(w, (x + 1) * T)) * 4; i < e; i++)
            if (a[i] - b[i] >= STILL || b[i] - a[i] >= STILL) {
              moved[row + x] = 1;
              break;
            }
        }
      }
    }

    if (!moved.includes(1)) return { data: out, changed: 0 };

    // 1) 칸·화면마다 종이색 = 가장 밝은 쪽 픽셀들의 평균
    const paper = frames.map(() => new Float32Array(tiles * 3));
    const hist = new Uint16Array(256);
    for (let f = 0; f < n; f++) {
      const d = frames[f];
      for (let t = 0; t < tiles; t++) {
        const x0 = (t % cols) * T;
        const y0 = ((t / cols) | 0) * T;
        const x1 = Math.min(w, x0 + T);
        const y1 = Math.min(h, y0 + T);
        hist.fill(0);
        let cnt = 0;
        for (let y = y0; y < y1; y += 2)
          for (let i = (y * w + x0) * 4, e = (y * w + x1) * 4; i < e; i += 8) {
            hist[((d[i] ^ flip) * 77 + (d[i + 1] ^ flip) * 151 + (d[i + 2] ^ flip) * 28) >> 8]++;
            cnt++;
          }
        let lim = 255;
        for (let acc = 0; lim > 0; lim--) {
          acc += hist[lim];
          if (acc * 3 >= cnt) break;
        }
        let r = 0;
        let g = 0;
        let b = 0;
        let m = 0;
        for (let y = y0; y < y1; y += 2)
          for (let i = (y * w + x0) * 4, e = (y * w + x1) * 4; i < e; i += 8) {
            const R = d[i] ^ flip;
            const G = d[i + 1] ^ flip;
            const B = d[i + 2] ^ flip;
            if ((R * 77 + G * 151 + B * 28) >> 8 < lim) continue;
            r += R;
            g += G;
            b += B;
            m++;
          }
        paper[f][t * 3] = r / m;
        paper[f][t * 3 + 1] = g / m;
        paper[f][t * 3 + 2] = b / m;
      }
    }

    // 2) 페이지 종이색. 표시가 지나간 칸마다 가장 밝았던 화면의 색을 모은다. 바뀌지 않은 칸은
    // 스포트라이트 영상에서 내내 어두웠던 곳일 수 있어 보지 않는다
    const best = [[], [], []];
    for (let t = 0; t < tiles; t++) {
      if (!moved[t]) continue;
      let bf = 0;
      let bl = -1;
      for (let f = 0; f < n; f++) {
        const l = paper[f][t * 3] + paper[f][t * 3 + 1] + paper[f][t * 3 + 2];
        if (l > bl) {
          bl = l;
          bf = f;
        }
      }
      for (let c = 0; c < 3; c++) best[c].push(paper[bf][t * 3 + c]);
    }
    const P = best.map((a) => Math.max(1, middle(a)));

    const shiftOf = (f, t) =>
      Math.max(Math.abs(paper[f][t * 3] - P[0]) / P[0], Math.abs(paper[f][t * 3 + 1] - P[1]) / P[1],
               Math.abs(paper[f][t * 3 + 2] - P[2]) / P[2]);

    // 표시가 덮은 종이색: 칸마다 페이지 종이와 가장 달랐던 색을 모은다. 여러 색이면 쓰지 않는다
    const tints = [];
    for (let t = 0; t < tiles; t++) {
      if (!moved[t]) continue;
      let wf = 0;
      for (let f = 1; f < n; f++) if (shiftOf(f, t) > shiftOf(wf, t)) wf = f;
      if (shiftOf(wf, t) > DIRTY) tints.push([0, 1, 2].map((c) => paper[wf][t * 3 + c]));
    }
    let D = [0, 1, 2].map((c) => middle(tints.map((q) => q[c])));
    const near = (q) => q.every((x, c) => Math.abs(x - D[c]) <= TINT_TOL);
    if (tints.length < tiles * 0.01 || tints.filter(near).length < tints.length * 0.6 || Math.min(...D) < 30) D = null;

    // 3) 칸·화면마다 표시가 묻은 정도
    const own = frames.map(() => new Float32Array(tiles));
    const seen = new Uint8Array(tiles); // 표시에 가려지지 않은 화면이 한 번이라도 있는 칸
    const kr = 1 / P[0];
    const kg = 1 / P[1];
    const kb = 1 / P[2];
    // 칸 일부만 덮인 회색 표시도 센다. 오선 가장자리의 회색과 헷갈리지 않게, 다른 화면에서는
    // 종이였던 픽셀만 본다
    const strip = new Float32Array(tiles);
    const shade = D && P[1] - D[1] > 3 * TINT_TOL; // 종이와 밝기로 구별되는 표시
    const top = new Uint8Array(shade ? w * h : 0);
    if (shade)
      for (const d of frames)
        for (let p = 0, i = 1; p < top.length; p++, i += 4) {
          const g = d[i] ^ flip;
          if (g > top[p]) top[p] = g;
        }
    for (let f = 0; f < n; f++) {
      const d = frames[f];
      const sum = own[f];
      strip.fill(0);
      for (let y = 0; y < h; y++) {
        const row = ((y / T) | 0) * cols;
        for (let x = 0; x < cols; x++) {
          let s = 0;
          let q = 0;
          for (let i = (y * w + x * T) * 4, e = (y * w + Math.min(w, (x + 1) * T)) * 4; i < e; i += 4) {
            const r = (d[i] ^ flip) * kr;
            const g = (d[i + 1] ^ flip) * kg;
            const b = (d[i + 2] ^ flip) * kb;
            const c = Math.max(r, g, b) - Math.min(r, g, b);
            if (c > COLOR_NOISE) s += c;
            else if (shade && top[i >> 2] >= P[1] - TINT_TOL && Math.abs((d[i] ^ flip) - D[0]) <= TINT_TOL && Math.abs((d[i + 1] ^ flip) - D[1]) <= TINT_TOL &&
                     Math.abs((d[i + 2] ^ flip) - D[2]) <= TINT_TOL) q++;
          }
          sum[row + x] += s;
          strip[row + x] += q;
        }
      }
      for (let t = 0; t < tiles; t++) {
        const area = (Math.min(w, ((t % cols) + 1) * T) - (t % cols) * T) *
                     (Math.min(h, (((t / cols) | 0) + 1) * T) - ((t / cols) | 0) * T);
        const shift = shiftOf(f, t);
        const part = strip[t] / area;
        // 원래 색이 있는 로고 같은 칸과 헷갈리지 않게, 가려진 칸인지는 표시색으로만 판단한다
        if (!(part > STRIP || (D && near([0, 1, 2].map((c) => paper[f][t * 3 + c]))))) seen[t] = 1;
        sum[t] = sum[t] / area + (shift > DIRTY ? shift : 0) + (part > STRIP ? part : 0);
      }
    }
    // 어느 화면에서나 표시색인 픽셀이 많은 칸 (스포트라이트 영상에서 한 번도 밝아지지 않은 곳)
    const always = new Float32Array(tiles);
    if (shade)
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++)
          if (Math.abs(top[y * w + x] - D[1]) <= TINT_TOL) always[((y / T) | 0) * cols + ((x / T) | 0)] += 1 / (T * T);
    // 표시 가장자리가 살짝 걸친 칸도 잡히도록 이웃 칸을 조금 섞는다
    const cost = own.map((s) => {
      const o = new Float32Array(tiles);
      for (let t = 0; t < tiles; t++) {
        const x = t % cols;
        let m = 0;
        for (const [k, ok] of [[t - 1, x > 0], [t + 1, x < cols - 1], [t - cols, t >= cols], [t + cols, t + cols < tiles]])
          if (ok && s[k] > m) m = s[k];
        o[t] = s[t] + m * 0.5;
      }
      return o;
    });

    // 4) 칸마다 깨끗한 화면만 골라 픽셀별 중앙값
    const use = [];
    const v = new Uint8Array(n);
    let changed = 0;
    for (let t = 0; t < tiles; t++) {
      let min = Infinity;
      for (let f = 0; f < n; f++) min = Math.min(min, cost[f][t]);
      const dirty = D && (!seen[t] || always[t] > ALWAYS);
      if (!moved[t] && !dirty) continue;
      use.length = 0;
      for (let f = 0; f < n; f++) if (dirty || cost[f][t] <= min + COST_TOL) use.push(frames[f]);
      const m = use.length;
      const keep = cost[0][t] <= min + COST_TOL; // 대표 화면도 이 칸은 깨끗하다
      const x0 = (t % cols) * T;
      const y0 = ((t / cols) | 0) * T;
      const x1 = Math.min(w, x0 + T);
      const y1 = Math.min(h, y0 + T);
      for (let y = y0; y < y1; y++)
        for (let i = (y * w + x0) * 4, e = (y * w + x1) * 4; i < e; i += 4) {
          let diff = 0;
          if (dirty) {
            // 깨끗한 화면이 없는 칸: 픽셀마다 색이 가장 덜 묻고 밝은 값을 쓰고, 그래도 남은 표시색은 되돌린다
            let bl = -Infinity;
            let loG = 255;
            let hiG = 0;
            let r = 0;
            let g = 0;
            let b = 0;
            for (let k = 0; k < m; k++) {
              const u = use[k];
              const R = u[i] ^ flip;
              const G = u[i + 1] ^ flip;
              const B = u[i + 2] ^ flip;
              if (G < loG) loG = G;
              if (G > hiG) hiG = G;
              const nr = R * kr;
              const ng = G * kg;
              const nb = B * kb;
              const l = nr + ng + nb - 9 * Math.max(0, Math.max(nr, ng, nb) - Math.min(nr, ng, nb) - COLOR_NOISE);
              if (l > bl) {
                bl = l;
                r = R;
                g = G;
                b = B;
              }
            }
            // 화면마다 그대로인데 표시색보다 밝지 않으면 내내 표시에 덮여 있던 픽셀이다. 잉크도 함께 옅어져
            // 있으므로 지우지 않고 종이 밝기에 맞춰 되돌린다
            if (hiG - loG < STILL && r <= D[0] + TINT_TOL && g <= D[1] + TINT_TOL && b <= D[2] + TINT_TOL) {
              r *= P[0] / D[0];
              g *= P[1] / D[1];
              b *= P[2] / D[2];
            }
            out[i] = Math.min(255, r) ^ flip;
            out[i + 1] = Math.min(255, g) ^ flip;
            out[i + 2] = Math.min(255, b) ^ flip;
            for (let c = 0; c < 3; c++) diff = Math.max(diff, Math.abs(out[i + c] - frames[0][i + c]));
            if (diff > CHANGED) changed++;
            continue;
          }
          for (let c = 0; c < 3; c++) {
            let lo = 255;
            let hi = 0;
            for (let k = 0; k < m; k++) {
              const q = use[k][i + c];
              if (q < lo) lo = q;
              if (q > hi) hi = q;
            }
            if (keep && hi - lo < STILL) continue;
            for (let k = 0; k < m; k++) {
              const q = use[k][i + c] ^ flip;
              let j = k;
              for (; j > 0 && v[j - 1] > q; j--) v[j] = v[j - 1];
              v[j] = q;
            }
            const q = v[m >> 1] ^ flip; // 짝수면 둘 가운데 밝은 쪽 (표시는 대개 종이를 어둡게 한다)
            diff = Math.max(diff, Math.abs(q - frames[0][i + c]));
            out[i + c] = q;
          }
          if (diff > CHANGED) changed++;
        }
    }
    return { data: out, changed: changed / (w * h) };
  }

  const api = { compose };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ScoreClean = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
