/*
 * 합창 악보 추출기 - 정적 웹앱 (GitHub Pages)
 * 서버 없이 브라우저 안에서 동작합니다.
 * 영상 업로드 → 프레임 추출 → 악보 감지 → 중복 제거 → 크롭 → PDF/PNG 내보내기
 *
 * Streamlit 버전(app.py)의 로직을 클라이언트 JS로 이식한 것입니다.
 * YouTube 링크는 브라우저가 직접 받을 수 없으므로, 내 PC에서 실행되는
 * 로컬 도우미(local_server.py, yt-dlp)가 받아서 넘겨줍니다.
 * 도우미가 없으면 외부 다운로더 안내 + 파일 업로드로 대체합니다.
 */

const MAX_STORE_W = 1280; // 저장 프레임 최대 가로 폭 (메모리·품질 균형)
const DETECT_W = 480;     // 악보 감지용 다운스케일 폭

// ──────────────────────────────────────────────
// 전역 상태
// ──────────────────────────────────────────────
const state = {
  frames: [],          // [{ canvas, timestamp, selected }]
  appliedCrop: null,   // { top, bottom, left, right } (전체 적용)
  individualCrops: {}, // { index: {top,bottom,left,right} }
  pendingCrop: { top: 0, bottom: 0, left: 0, right: 0 },
  refImage: null,      // 크롭 기준 이미지 (첫 프레임 canvas)
  sourceName: "",      // 영상 파일 이름 또는 YouTube 제목 (곡 이름 추정용)
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

// ──────────────────────────────────────────────
// 유틸
// ──────────────────────────────────────────────
function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2), v);
    } else node.setAttribute(k, v);
  }
  for (const c of [].concat(children)) {
    if (c == null) continue;
    node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
  }
  return node;
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = el("a", { href: url, download: filename });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ──────────────────────────────────────────────
// 곡 이름 추출 / 파일 이름 정리 (ytdl.py 의 guess_song_title 과 같은 규칙)
// ──────────────────────────────────────────────
const TAG_WORDS =
  "악보|합창악보|합창곡|합창|혼성합창|여성합창|남성합창|(?:혼성|여성|남성)?\\d부|동요|성가|찬양|" +
  "파트(?:연습|별)?|연습용?|가사|자막|반주|mr|ar|" +
  "satb|ssa|ssaa|ttbb|sa|tb|score|sheet\\s*music|sheet|lyrics?|practice|" +
  "official|audio|video|m/?v|full|ver\\.?|version|hd|4k|\\d{3,4}p";
const VIDEO_EXT_RE = /\.(mp4|webm|mkv|mov|avi|m4v|flv|wmv|3gp)$/i;
const DOWNLOADER_RE =
  /^\s*(?:ytdown|y2mate|ssyoutube|savefrom|ytmp3|ytmp4|yt1s|snapsave|loader|cobalt|9convert|x2download|ssstik)[\w.]*\s*[-_|]\s*/i;
const YT_ID_TAIL_RE = /\s*[\[(][\w-]{11}[\])]\s*$/;
const RES_RE = /[\s_\-]*[\[(]?\b(?:\d{3,4}p(?:60|50|30)?|4k|8k|hd|fhd|uhd)\b[\])]?/gi;
const DUP_SUFFIX_RE = /\s*\(\d{1,2}\)\s*$/;
const TAG_RE = new RegExp(
  `[\\[(【「『{][^\\])】」』}]*?(?:${TAG_WORDS})[^\\])】」』}]*[\\])】」』}]`,
  "gi"
);
const EDGE_WORD_RE = new RegExp(
  `^(?:${TAG_WORDS})(?:[\\s\\-_|·~:]+|$)|(?:^|[\\s\\-_|·~:]+)(?:${TAG_WORDS})$`,
  "i"
);
const SEP_EDGE_RE = /^[\s\-_|·~:.,]+|[\s\-_|·~:.,]+$/g;

function guessSongTitle(name) {
  if (!name) return "";
  let base = name.trim().split(/[\\/]/).pop().replace(VIDEO_EXT_RE, "");
  const original = base.replace(/_/g, " ").trim();
  let t = base.replace(DOWNLOADER_RE, "").replace(/_/g, " ");
  t = t.replace(YT_ID_TAIL_RE, "").replace(DUP_SUFFIX_RE, "");
  t = t.replace(TAG_RE, " ").replace(RES_RE, " ").replace(/\s+/g, " ");
  for (let i = 0; i < 5; i++) {
    const before = t;
    t = t.replace(SEP_EDGE_RE, "").replace(EDGE_WORD_RE, "");
    if (t === before) break;
  }
  t = t.replace(/\s+/g, " ").trim();
  return t || original.replace(SEP_EDGE_RE, "");
}

function safeFilename(name, fallback = "악보") {
  let t = (name || "").replace(/[\\/:*?"<>|\x00-\x1f]/g, "_");
  t = t.replace(/\s+/g, " ").trim().replace(/^\.+|\.+$/g, "").trim();
  return t.slice(0, 100).trim() || fallback;
}

function exportBaseName() {
  return safeFilename($("#exportName").value);
}

function dataURLToBase64(dataURL) {
  return dataURL.split(",")[1];
}

// ──────────────────────────────────────────────
// 프레임 추출 (HTML5 video + canvas)
// ──────────────────────────────────────────────
function loadVideo(file) {
  return new Promise((resolve, reject) => {
    const video = document.createElement("video");
    video.preload = "auto";
    video.muted = true;
    video.playsInline = true;
    video.src = URL.createObjectURL(file);
    video.onloadedmetadata = () => resolve(video);
    video.onerror = () =>
      reject(
        new Error(
          "영상을 열 수 없습니다. 브라우저가 이 형식을 지원하지 않을 수 있습니다 (mp4/webm/mov 권장)."
        )
      );
  });
}

function seek(video, time) {
  return new Promise((resolve, reject) => {
    const onSeeked = () => {
      video.removeEventListener("seeked", onSeeked);
      resolve();
    };
    video.addEventListener("seeked", onSeeked);
    const onErr = () => {
      video.removeEventListener("error", onErr);
      reject(new Error("프레임 seek 실패"));
    };
    video.addEventListener("error", onErr, { once: true });
    video.currentTime = Math.min(time, Math.max(0, video.duration - 0.05));
  });
}

// ──────────────────────────────────────────────
// 악보 프레임 감지 (밝기 + 수평선/오선 감지)
// app.py 의 is_score_frame 을 이식
// ──────────────────────────────────────────────
function toGray(imageData) {
  const { data, width, height } = imageData;
  const gray = new Uint8ClampedArray(width * height);
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    // OpenCV BGR2GRAY 와 동일 가중치
    gray[p] = (data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114) | 0;
  }
  return gray;
}

// 적분영상 기반 15x15 박스 평균으로 adaptiveThreshold(GAUSSIAN 근사)
function isScoreFrame(gray, w, h, brightnessThreshold) {
  const n = w * h;

  // 1) 밝기: >200 픽셀 비율
  let bright = 0;
  for (let i = 0; i < n; i++) if (gray[i] > 200) bright++;
  if (bright / n < brightnessThreshold) return false;

  // 2) 적분영상
  // integral[(y+1)*(w+1)+(x+1)]
  const iw = w + 1;
  const integral = new Float64Array(iw * (h + 1));
  for (let y = 0; y < h; y++) {
    let rowSum = 0;
    for (let x = 0; x < w; x++) {
      rowSum += gray[y * w + x];
      integral[(y + 1) * iw + (x + 1)] =
        integral[y * iw + (x + 1)] + rowSum;
    }
  }
  const rad = 7; // 15x15 (blockSize 15)
  const C = 10;
  const boxMean = (x, y) => {
    const x1 = Math.max(0, x - rad);
    const y1 = Math.max(0, y - rad);
    const x2 = Math.min(w - 1, x + rad);
    const y2 = Math.min(h - 1, y + rad);
    const area = (x2 - x1 + 1) * (y2 - y1 + 1);
    const s =
      integral[(y2 + 1) * iw + (x2 + 1)] -
      integral[y1 * iw + (x2 + 1)] -
      integral[(y2 + 1) * iw + x1] +
      integral[y1 * iw + x1];
    return s / area;
  };

  // 3) on-mask (BINARY_INV): on = gray <= localMean - C, 그리고
  //    수평 커널 open(길이 k) 근사: 길이 k 이상 런만 남김
  const k = Math.max(1, Math.floor(w / 5));
  const lineThresh = w * 0.3;
  const lineRows = [];
  for (let y = 0; y < h; y++) {
    let survive = 0;
    let run = 0;
    for (let x = 0; x < w; x++) {
      const on = gray[y * w + x] <= boxMean(x, y) - C;
      if (on) {
        run++;
      } else {
        if (run >= k) survive += run;
        run = 0;
      }
    }
    if (run >= k) survive += run;
    if (survive > lineThresh) lineRows.push(y);
  }

  if (lineRows.length === 0) return false;

  // 4) distinct 수평선 그룹 카운트
  const gap = Math.max(3, Math.round(h / 100));
  let groups = 1;
  for (let i = 1; i < lineRows.length; i++) {
    if (lineRows[i] - lineRows[i - 1] > gap) groups++;
  }
  return groups >= 3;
}

// ──────────────────────────────────────────────
// Perceptual Hash (imagehash.phash 이식: 32x32 → DCT → 8x8 → median)
// ──────────────────────────────────────────────
const DCT_N = 32;
const dctCos = (() => {
  // cos[k][x] = cos(pi/N * (x+0.5) * k)
  const t = [];
  for (let k = 0; k < DCT_N; k++) {
    t[k] = new Float64Array(DCT_N);
    for (let x = 0; x < DCT_N; x++) {
      t[k][x] = Math.cos((Math.PI / DCT_N) * (x + 0.5) * k);
    }
  }
  return t;
})();

function phash(canvas) {
  const c = document.createElement("canvas");
  c.width = DCT_N;
  c.height = DCT_N;
  const ctx = c.getContext("2d");
  ctx.drawImage(canvas, 0, 0, DCT_N, DCT_N);
  const img = ctx.getImageData(0, 0, DCT_N, DCT_N).data;
  const px = new Float64Array(DCT_N * DCT_N);
  for (let i = 0, p = 0; i < img.length; i += 4, p++) {
    px[p] = img[i] * 0.299 + img[i + 1] * 0.587 + img[i + 2] * 0.114;
  }
  // 행 방향 DCT
  const tmp = new Float64Array(DCT_N * DCT_N);
  for (let y = 0; y < DCT_N; y++) {
    for (let k = 0; k < DCT_N; k++) {
      let s = 0;
      const cos = dctCos[k];
      for (let x = 0; x < DCT_N; x++) s += px[y * DCT_N + x] * cos[x];
      tmp[y * DCT_N + k] = s;
    }
  }
  // 열 방향 DCT
  const dct = new Float64Array(DCT_N * DCT_N);
  for (let x = 0; x < DCT_N; x++) {
    for (let k = 0; k < DCT_N; k++) {
      let s = 0;
      const cos = dctCos[k];
      for (let y = 0; y < DCT_N; y++) s += tmp[y * DCT_N + x] * cos[y];
      dct[k * DCT_N + x] = s;
    }
  }
  // 좌상단 8x8
  const low = [];
  for (let y = 0; y < 8; y++)
    for (let x = 0; x < 8; x++) low.push(dct[y * DCT_N + x]);
  const sorted = [...low].sort((a, b) => a - b);
  const med = (sorted[31] + sorted[32]) / 2;
  return low.map((v) => (v > med ? 1 : 0));
}

// ──────────────────────────────────────────────
// 전환(크로스페이드) 프레임 배제 - score_dedup.py 와 같은 규칙
// 겹침 점수: 잉크(배경보다 어두운 픽셀) 중 진한 검정이 아닌 회색 픽셀 비율.
// 반투명하게 겹친 이전/다음 페이지가 회색으로 남아 점수가 올라간다.
// ──────────────────────────────────────────────
const REPLACE_MARGIN = 0.01; // 이만큼 이상 더 깨끗해야 대표 프레임 교체
const GHOST_RATIO = 1.08;    // 기준(중앙값)보다 8% 이상 높으면 겹친 프레임
const GHOST_MIN_DIFF = 0.02;
const TRANSIENT_SEC = 1.5;   // 이 시간 이하로만 보인 프레임만 전환 프레임 후보

function median(arr) {
  const a = [...arr].sort((x, y) => x - y);
  const m = a.length >> 1;
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}

function ghostScore(gray) {
  // 배경 밝기 = 중앙값 (히스토그램으로 계산)
  const hist = new Uint32Array(256);
  for (let i = 0; i < gray.length; i++) hist[gray[i]]++;
  let acc = 0;
  let bg = 255;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc * 2 >= gray.length) {
      bg = v;
      break;
    }
  }
  let ink = 0;
  let dark = 0;
  const inkT = bg - 30;
  const darkT = bg * 0.5;
  for (let i = 0; i < gray.length; i++) {
    if (gray[i] < inkT) {
      ink++;
      if (gray[i] < darkT) dark++;
    }
  }
  return ink ? 1 - dark / ink : 0;
}

// 잠깐만 보였고 확연히 겹쳐 보이는 항목 중, 시간상 이웃한 깨끗한 페이지와 닮은 것만 제거.
// 겹친 프레임이 그 페이지의 유일한 기록이면 페이지를 잃지 않도록 남긴다.
function dropTransitionEntries(entries, interval, threshold) {
  if (entries.length < 2) return entries;
  const stable = entries.filter((e) => e.count >= 2).map((e) => e.ghost);
  const base = median(stable.length ? stable : entries.map((e) => e.ghost));
  const limit = Math.max(base * GHOST_RATIO, base + GHOST_MIN_DIFF);
  const maxCount = Math.max(1, Math.ceil(TRANSIENT_SEC / interval - 1e-9));
  const cand = new Set();
  entries.forEach((e, i) => {
    if (e.count <= maxCount && e.last - e.first <= TRANSIENT_SEC + 1e-9 && e.ghost > limit) cand.add(i);
  });
  const near = 2 * threshold;
  const drop = new Set();
  for (const i of cand) {
    let prev = i - 1;
    while (prev >= 0 && cand.has(prev)) prev--;
    let next = i + 1;
    while (next < entries.length && cand.has(next)) next++;
    const close = [prev, next].some(
      (j) => j >= 0 && j < entries.length && hamming(entries[i].hash, entries[j].hash) < near
    );
    if (close) drop.add(i);
  }
  return entries.filter((_, i) => !drop.has(i));
}

function hamming(a, b) {
  let d = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) d++;
  return d;
}

// ──────────────────────────────────────────────
// 크롭
// ──────────────────────────────────────────────
function applyCrop(srcCanvas, crop) {
  if (!crop) return srcCanvas;
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const x1 = Math.round((w * crop.left) / 100);
  const y1 = Math.round((h * crop.top) / 100);
  const x2 = Math.round((w * (100 - crop.right)) / 100);
  const y2 = Math.round((h * (100 - crop.bottom)) / 100);
  if (x2 <= x1 || y2 <= y1) return srcCanvas;
  const c = document.createElement("canvas");
  c.width = x2 - x1;
  c.height = y2 - y1;
  c.getContext("2d").drawImage(srcCanvas, x1, y1, x2 - x1, y2 - y1, 0, 0, x2 - x1, y2 - y1);
  return c;
}

function effectiveCrop(i) {
  if (state.individualCrops[i]) return state.individualCrops[i];
  return state.appliedCrop;
}

function getCroppedImages() {
  const out = [];
  state.frames.forEach((f, i) => {
    if (!f.selected) return;
    out.push(applyCrop(f.canvas, effectiveCrop(i)));
  });
  return out;
}

// ──────────────────────────────────────────────
// 내보내기 (PNG ZIP, A4 PDF)
// ──────────────────────────────────────────────
async function exportPngZip() {
  const imgs = getCroppedImages();
  const base = exportBaseName();
  const zip = new JSZip();
  imgs.forEach((c, i) => {
    const name = `${base}_${String(i + 1).padStart(3, "0")}.png`;
    zip.file(name, dataURLToBase64(c.toDataURL("image/png")), { base64: true });
  });
  const blob = await zip.generateAsync({ type: "blob" });
  downloadBlob(blob, `${base}.zip`);
}

function exportAutoPdf(marginMm, spacingMm) {
  const { jsPDF } = window.jspdf;
  const pdf = new jsPDF({ unit: "mm", format: "a4" });
  const pageW = 210;
  const pageH = 297;
  const contentW = pageW - 2 * marginMm;
  let y = marginMm;
  const imgs = getCroppedImages();
  imgs.forEach((c) => {
    const dispW = contentW;
    const dispH = contentW * (c.height / c.width);
    if (y + dispH > pageH - marginMm && y > marginMm) {
      pdf.addPage();
      y = marginMm;
    }
    pdf.addImage(c.toDataURL("image/png"), "PNG", marginMm, y, dispW, dispH);
    y += dispH + spacingMm;
  });
  pdf.save(`${exportBaseName()}.pdf`);
}

function exportIndividualPdf() {
  const { jsPDF } = window.jspdf;
  const pdf = new jsPDF({ unit: "mm", format: "a4" });
  const pageW = 210;
  const pageH = 297;
  const margin = 10;
  const contentW = pageW - 2 * margin;
  const contentH = pageH - 2 * margin;
  const imgs = getCroppedImages();
  imgs.forEach((c, i) => {
    if (i > 0) pdf.addPage();
    const ratio = c.width / c.height;
    let dispW, dispH;
    if (contentW / ratio <= contentH) {
      dispW = contentW;
      dispH = contentW / ratio;
    } else {
      dispH = contentH;
      dispW = contentH * ratio;
    }
    const x = (pageW - dispW) / 2;
    const y = (pageH - dispH) / 2;
    pdf.addImage(c.toDataURL("image/png"), "PNG", x, y, dispW, dispH);
  });
  pdf.save(`${exportBaseName()}_개별.pdf`);
}

// ──────────────────────────────────────────────
// 크롭 에디터 (기준 이미지 위 드래그 + 숫자 입력)
// ──────────────────────────────────────────────
function drawCropPreview() {
  const canvas = $("#cropCanvas");
  const img = state.refImage;
  if (!img) return;
  const maxW = 640;
  const scale = Math.min(1, maxW / img.width);
  canvas.width = Math.round(img.width * scale);
  canvas.height = Math.round(img.height * scale);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

  const { top, bottom, left, right } = state.pendingCrop;
  const w = canvas.width;
  const h = canvas.height;
  const x1 = (w * left) / 100;
  const y1 = (h * top) / 100;
  const x2 = (w * (100 - right)) / 100;
  const y2 = (h * (100 - bottom)) / 100;

  // 바깥 마스크
  ctx.fillStyle = "rgba(0,0,0,0.5)";
  if (y1 > 0) ctx.fillRect(0, 0, w, y1);
  if (y2 < h) ctx.fillRect(0, y2, w, h - y2);
  if (x1 > 0) ctx.fillRect(0, y1, x1, y2 - y1);
  if (x2 < w) ctx.fillRect(x2, y1, w - x2, y2 - y1);
  // 빨간 테두리
  ctx.strokeStyle = "#ff0000";
  ctx.lineWidth = 2;
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
}

function syncCropInputs() {
  $("#cropTop").value = state.pendingCrop.top.toFixed(1);
  $("#cropBottom").value = state.pendingCrop.bottom.toFixed(1);
  $("#cropLeft").value = state.pendingCrop.left.toFixed(1);
  $("#cropRight").value = state.pendingCrop.right.toFixed(1);
}

function setupCropDrag() {
  const canvas = $("#cropCanvas");
  let dragging = false;
  let start = null;

  const pos = (e) => {
    const r = canvas.getBoundingClientRect();
    const cx = (e.touches ? e.touches[0].clientX : e.clientX) - r.left;
    const cy = (e.touches ? e.touches[0].clientY : e.clientY) - r.top;
    return {
      x: Math.max(0, Math.min(1, cx / r.width)),
      y: Math.max(0, Math.min(1, cy / r.height)),
    };
  };

  const begin = (e) => {
    e.preventDefault();
    dragging = true;
    start = pos(e);
  };
  const move = (e) => {
    if (!dragging) return;
    e.preventDefault();
    const cur = pos(e);
    const l = Math.min(start.x, cur.x) * 100;
    const rr = (1 - Math.max(start.x, cur.x)) * 100;
    const t = Math.min(start.y, cur.y) * 100;
    const b = (1 - Math.max(start.y, cur.y)) * 100;
    state.pendingCrop = { top: t, bottom: b, left: l, right: rr };
    syncCropInputs();
    drawCropPreview();
  };
  const end = () => {
    dragging = false;
  };

  canvas.addEventListener("mousedown", begin);
  window.addEventListener("mousemove", move);
  window.addEventListener("mouseup", end);
  canvas.addEventListener("touchstart", begin, { passive: false });
  window.addEventListener("touchmove", move, { passive: false });
  window.addEventListener("touchend", end);
}

// ──────────────────────────────────────────────
// 결과 렌더링
// ──────────────────────────────────────────────
function renderCropStatus() {
  const box = $("#cropStatus");
  const ac = state.appliedCrop;
  if (ac) {
    box.className = "notice ok";
    box.textContent = `적용된 크롭 — 위: ${ac.top.toFixed(1)}% | 아래: ${ac.bottom.toFixed(
      1
    )}% | 왼쪽: ${ac.left.toFixed(1)}% | 오른쪽: ${ac.right.toFixed(1)}%`;
  } else {
    box.className = "notice info";
    box.textContent = "크롭 미적용 (원본)";
  }
}

function renderGrid() {
  const grid = $("#frameGrid");
  grid.innerHTML = "";
  state.frames.forEach((f, i) => {
    const cropped = applyCrop(f.canvas, effectiveCrop(i));
    const img = el("img", { src: cropped.toDataURL("image/png"), title: "클릭하여 크게 보기" });
    img.addEventListener("click", () => openLightbox(i));

    const checkbox = el("input", { type: "checkbox" });
    checkbox.checked = f.selected;
    checkbox.addEventListener("change", () => {
      f.selected = checkbox.checked;
      card.classList.toggle("deselected", !f.selected);
      updateExportSummary();
    });

    const card = el("div", { class: "frame-card" + (f.selected ? "" : " deselected") }, [
      img,
      el("div", { class: "meta" }, [
        el("label", { class: "sel" }, [checkbox, `#${i + 1} (${f.timestamp.toFixed(1)}초)`]),
      ]),
      buildIndividualCrop(i),
    ]);
    grid.appendChild(card);
  });
}

function buildIndividualCrop(i) {
  const details = el("details");
  const summary = el("summary", { text: `개별 크롭 #${i + 1}` });
  const has = !!state.individualCrops[i];

  const useCb = el("input", { type: "checkbox" });
  useCb.checked = has;

  const cur = state.individualCrops[i] || { top: 0, bottom: 0, left: 0, right: 0 };
  const mk = (label, key) => {
    const inp = el("input", {
      type: "number",
      min: "0",
      max: "49",
      step: "0.1",
      value: cur[key],
    });
    inp.addEventListener("change", () => {
      if (!state.individualCrops[i]) return;
      state.individualCrops[i][key] = clampPct(parseFloat(inp.value) || 0);
      renderGridCard(i);
    });
    return el("div", { class: "field" }, [el("label", { text: label }), inp]);
  };

  const gridEl = el("div", { class: "crop-grid" }, [
    mk("위 %", "top"),
    mk("아래 %", "bottom"),
    mk("왼쪽 %", "left"),
    mk("오른쪽 %", "right"),
  ]);
  gridEl.style.display = has ? "grid" : "none";

  useCb.addEventListener("change", () => {
    if (useCb.checked) {
      state.individualCrops[i] = { ...cur };
      gridEl.style.display = "grid";
    } else {
      delete state.individualCrops[i];
      gridEl.style.display = "none";
    }
    renderGridCard(i);
  });

  const toggle = el("label", { class: "sel", style: "margin:6px 0" }, [
    useCb,
    "개별 크롭 사용",
  ]);
  details.appendChild(summary);
  details.appendChild(toggle);
  details.appendChild(gridEl);
  return details;
}

function clampPct(v) {
  return Math.max(0, Math.min(49, v));
}

// 개별 카드 미리보기만 갱신 (전체 재렌더 없이)
// ──────────────────────────────────────────────
// 프레임 크게 보기 (라이트박스)
// ──────────────────────────────────────────────
let lbIndex = -1;

function openLightbox(i) {
  lbIndex = i;
  const f = state.frames[i];
  $("#lbImg").src = applyCrop(f.canvas, effectiveCrop(i)).toDataURL("image/png");
  $("#lbCaption").textContent = `#${i + 1} (${f.timestamp.toFixed(1)}초) · ${i + 1} / ${state.frames.length}`;
  $("#lbSelect").checked = f.selected;
  $("#lbPrev").disabled = i === 0;
  $("#lbNext").disabled = i === state.frames.length - 1;
  $("#lightbox").classList.remove("hidden");
  document.body.style.overflow = "hidden";
}

function closeLightbox() {
  lbIndex = -1;
  $("#lightbox").classList.add("hidden");
  $("#lbBody").classList.remove("actual");
  $("#lbActual").textContent = "원본 크기";
  document.body.style.overflow = "";
}

function setupLightbox() {
  const toggleActual = () => {
    const actual = $("#lbBody").classList.toggle("actual");
    $("#lbActual").textContent = actual ? "화면에 맞춤" : "원본 크기";
  };
  $("#lbClose").addEventListener("click", closeLightbox);
  $("#lbActual").addEventListener("click", toggleActual);
  $("#lbImg").addEventListener("click", toggleActual);
  $("#lbPrev").addEventListener("click", () => lbIndex > 0 && openLightbox(lbIndex - 1));
  $("#lbNext").addEventListener(
    "click",
    () => lbIndex < state.frames.length - 1 && openLightbox(lbIndex + 1)
  );
  $("#lbBody").addEventListener("click", (e) => {
    if (e.target.id === "lbBody") closeLightbox();
  });
  $("#lbSelect").addEventListener("change", (e) => {
    if (lbIndex < 0) return;
    state.frames[lbIndex].selected = e.target.checked;
    const card = $$("#frameGrid .frame-card")[lbIndex];
    if (card) {
      card.classList.toggle("deselected", !e.target.checked);
      card.querySelector('input[type="checkbox"]').checked = e.target.checked;
    }
    updateExportSummary();
  });
  document.addEventListener("keydown", (e) => {
    if (lbIndex < 0) return;
    if (e.key === "Escape") closeLightbox();
    else if (e.key === "ArrowLeft") $("#lbPrev").click();
    else if (e.key === "ArrowRight") $("#lbNext").click();
  });

  // 썸네일 보기 크기 (1: 작게 ~ 4: 한 줄에 하나)
  const sizes = { 1: "220px", 2: "340px", 3: "520px", 4: "100%" };
  const zoom = $("#thumbZoom");
  const applyZoom = () => $("#frameGrid").style.setProperty("--thumb", sizes[zoom.value]);
  zoom.addEventListener("input", applyZoom);
  applyZoom();
}

function renderGridCard(i) {
  const cards = $$("#frameGrid .frame-card");
  const card = cards[i];
  if (!card) return;
  const cropped = applyCrop(state.frames[i].canvas, effectiveCrop(i));
  card.querySelector("img").src = cropped.toDataURL("image/png");
}

function updateExportSummary() {
  const count = state.frames.filter((f) => f.selected).length;
  const box = $("#exportSummary");
  const exportArea = $("#exportButtons");
  if (count === 0) {
    box.className = "notice warn";
    box.textContent = "내보낼 프레임을 선택해주세요.";
    exportArea.classList.add("hidden");
  } else {
    box.className = "notice info";
    box.textContent = `선택된 프레임: ${count}개`;
    exportArea.classList.remove("hidden");
  }
}

function showResults() {
  $("#resultsSection").classList.remove("hidden");
  // 크롭 기준 이미지 = 첫 프레임
  state.refImage = state.frames[0].canvas;
  state.pendingCrop = { top: 0, bottom: 0, left: 0, right: 0 };
  syncCropInputs();
  drawCropPreview();
  renderCropStatus();
  renderGrid();
  updateExportSummary();
  $("#resultCount").textContent = `추출된 악보 프레임 (${state.frames.length}개)`;
  // 내보내기 파일 이름 기본값 = 영상 이름에서 추정한 곡 이름
  $("#exportName").value = guessSongTitle(state.sourceName);
  $("#resultsSection").scrollIntoView({ behavior: "smooth" });
}

// ──────────────────────────────────────────────
// 메인 추출 파이프라인
// ──────────────────────────────────────────────
// 진행 상태 표시 (reset=true 면 로그를 비우고 새로 시작)
function statusUI(reset) {
  const bar = $("#progressBar > div");
  const log = $("#statusLog");
  $("#statusBox").classList.remove("hidden");
  if (reset) log.textContent = "";
  bar.style.width = "0%";
  return {
    addLog: (m) => {
      log.textContent += m + "\n";
    },
    setProgress: (ratio) => {
      bar.style.width = `${(Math.min(1, Math.max(0, ratio)) * 100).toFixed(1)}%`;
    },
  };
}

// ──────────────────────────────────────────────
// 로컬 도우미 (local_server.py) 연동 - YouTube 링크 다운로드
// ──────────────────────────────────────────────
const HELPER_APP_ID = "music-note-maker";
const HELPER_DEFAULT = "http://127.0.0.1:8765";
const YT_RE =
  /^https?:\/\/(?:(?:www\.|m\.|music\.)?youtube\.com\/(?:watch\?(?:.*&)?v=|embed\/|shorts\/|live\/)|youtu\.be\/)[\w-]+/i;

const helper = { base: null, version: "" };

function isYoutubeUrl(u) {
  return YT_RE.test(u.trim());
}

async function probeHelper(base) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 2000);
  try {
    const res = await fetch(`${base}/api/health`, { signal: ctrl.signal, cache: "no-store" });
    if (!res.ok) return null;
    const info = await res.json();
    return info.app === HELPER_APP_ID ? info : null;
  } catch (e) {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

// 도우미가 이 페이지를 직접 서빙 중이면 같은 origin, 아니면(GitHub Pages 등) 기본 포트 확인
async function detectHelper() {
  const candidates = [];
  if (["127.0.0.1", "localhost"].includes(location.hostname)) candidates.push(location.origin);
  if (!candidates.includes(HELPER_DEFAULT)) candidates.push(HELPER_DEFAULT);

  helper.base = null;
  for (const base of candidates) {
    const info = await probeHelper(base);
    if (info) {
      helper.base = base;
      helper.version = info.ytdlp || "";
      break;
    }
  }
  renderHelperStatus();
  return helper.base !== null;
}

function renderHelperStatus() {
  const ok = $("#helperOk");
  const missing = $("#helperMissing");
  ok.classList.toggle("hidden", !helper.base);
  missing.classList.toggle("hidden", !!helper.base);
  if (helper.base) {
    ok.textContent =
      "✅ 로컬 도우미 연결됨 — 링크만 넣고 추출을 시작하세요." +
      (helper.version ? ` (yt-dlp ${helper.version})` : "");
  }
}

function describeDownloadError(job) {
  switch (job.error_kind) {
    case "bot":
      return "YouTube가 접근을 차단했습니다(봇 확인 요구). 잠시 후 다시 시도하거나, 도우미를 --cookies-from-browser 옵션으로 실행해보세요.";
    case "drm":
      return "DRM으로 보호된 영상입니다. 이런 영상은 어떤 다운로더로도 받을 수 없습니다.";
    case "unavailable":
      return "비공개이거나 사용할 수 없는 영상입니다. 다른 링크를 사용해주세요.";
    default:
      return "영상 다운로드 실패: " + (job.error || "알 수 없는 오류");
  }
}

async function downloadViaHelper(url, maxHeight, ui) {
  const api = `${helper.base}/api`;
  let res;
  try {
    res = await fetch(`${api}/download`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, max_height: maxHeight }),
    });
  } catch (e) {
    helper.base = null;
    renderHelperStatus();
    throw new Error("로컬 도우미에 연결할 수 없습니다. 도우미가 실행 중인지 확인해주세요.");
  }
  let job = await res.json();
  if (!res.ok) throw new Error(job.error || "다운로드를 시작할 수 없습니다.");

  while (job.status === "downloading") {
    ui.setProgress(job.progress);
    await new Promise((r) => setTimeout(r, 500));
    const poll = await fetch(`${api}/jobs/${job.id}`, { cache: "no-store" });
    job = await poll.json();
    if (!poll.ok) throw new Error(job.error || "다운로드 상태를 확인할 수 없습니다.");
  }
  if (job.status === "error") throw new Error(describeDownloadError(job));

  ui.setProgress(1);
  ui.addLog(`다운로드 완료 (${(job.size / 1024 / 1024).toFixed(1)} MB)`);
  state.sourceName = job.title || "";
  const fileRes = await fetch(`${api}/jobs/${job.id}/file`);
  if (!fileRes.ok) throw new Error("다운로드된 영상을 가져오지 못했습니다.");
  return await fileRes.blob();
}

async function runFromYoutube(url) {
  const ui = statusUI(true);
  state.sourceName = "";
  if (!helper.base && !(await detectHelper())) {
    ui.addLog("❌ 로컬 도우미를 찾을 수 없습니다. 위 안내에 따라 도우미를 실행해주세요.");
    return;
  }
  ui.addLog("YouTube 영상을 다운로드하는 중...");
  let blob;
  try {
    blob = await downloadViaHelper(url, parseInt($("#maxRes").value, 10), ui);
  } catch (e) {
    ui.addLog("❌ " + e.message);
    return;
  }
  await runExtraction(blob, { append: true });
}

async function runExtraction(file, { append = false } = {}) {
  const interval = parseFloat($("#frameInterval").value);
  const brightness = parseInt($("#brightness").value, 10) / 100;
  const hashThresh = parseInt($("#hashThreshold").value, 10);

  const { addLog, setProgress } = statusUI(!append);

  let video;
  try {
    addLog("영상을 불러오는 중...");
    video = await loadVideo(file);
  } catch (e) {
    addLog("❌ " + e.message);
    return;
  }

  const duration = video.duration;
  if (!isFinite(duration) || duration <= 0) {
    addLog("❌ 영상 길이를 확인할 수 없습니다.");
    return;
  }

  // 저장 캔버스 스케일
  const vidW = video.videoWidth;
  const vidH = video.videoHeight;
  const storeScale = Math.min(1, MAX_STORE_W / vidW);
  const storeW = Math.round(vidW * storeScale);
  const storeH = Math.round(vidH * storeScale);
  const detScale = DETECT_W / storeW;
  const detW = DETECT_W;
  const detH = Math.max(1, Math.round(storeH * detScale));

  const bigCanvas = el("canvas", {});
  bigCanvas.width = storeW;
  bigCanvas.height = storeH;
  const bigCtx = bigCanvas.getContext("2d", { willReadFrequently: false });

  const detCanvas = el("canvas", {});
  detCanvas.width = detW;
  detCanvas.height = detH;
  const detCtx = detCanvas.getContext("2d", { willReadFrequently: true });

  const timestamps = [];
  for (let t = 0; t < duration; t += interval) timestamps.push(t);

  addLog(`총 ${timestamps.length}개 지점에서 프레임을 확인합니다...`);

  // 같은 페이지 묶음: { canvas, timestamp, hash, ghost, first, last, count }
  const entries = [];
  let scoreCount = 0;

  for (let idx = 0; idx < timestamps.length; idx++) {
    try {
      await seek(video, timestamps[idx]);
    } catch (e) {
      break;
    }
    bigCtx.drawImage(video, 0, 0, storeW, storeH);
    detCtx.drawImage(bigCanvas, 0, 0, detW, detH);
    const gray = toGray(detCtx.getImageData(0, 0, detW, detH));

    if (isScoreFrame(gray, detW, detH, brightness)) {
      scoreCount++;
      const h = phash(bigCanvas);
      const g = ghostScore(gray);
      const ts = timestamps[idx];
      let best = null;
      let bestD = hashThresh;
      for (const e of entries) {
        const d = hamming(h, e.hash);
        if (d < bestD) {
          best = e;
          bestD = d;
        }
      }
      if (!best) {
        const copy = el("canvas", {});
        copy.width = storeW;
        copy.height = storeH;
        copy.getContext("2d").drawImage(bigCanvas, 0, 0);
        entries.push({ canvas: copy, timestamp: ts, hash: h, ghost: g, first: ts, last: ts, count: 1 });
      } else {
        best.count++;
        best.last = ts;
        // 같은 페이지라면 더 깨끗한(덜 겹친) 프레임으로 교체
        if (g < best.ghost - REPLACE_MARGIN) {
          best.canvas.getContext("2d").drawImage(bigCanvas, 0, 0);
          Object.assign(best, { timestamp: ts, hash: h, ghost: g });
        }
      }
    }

    setProgress((idx + 1) / timestamps.length);
    if (idx % 5 === 0) await new Promise((r) => setTimeout(r, 0)); // UI 양보
  }

  URL.revokeObjectURL(video.src);

  const keptFrames = dropTransitionEntries(entries, interval, hashThresh).map((e) => ({
    canvas: e.canvas,
    timestamp: e.timestamp,
    selected: true,
  }));
  const dropped = entries.length - keptFrames.length;

  addLog(`악보 프레임 ${scoreCount}개 감지됨`);
  addLog(
    `고유 프레임 ${keptFrames.length}개 (중복 ${scoreCount - entries.length}개 제거` +
      (dropped ? `, 페이지 전환 중 겹친 프레임 ${dropped}개 제외)` : ")")
  );

  if (keptFrames.length === 0) {
    addLog("⚠️ 악보 프레임을 찾을 수 없습니다. 밝기 임계값을 조절해보세요.");
    return;
  }

  addLog(`✅ 추출 완료! (고유 프레임 ${keptFrames.length}개)`);
  state.frames = keptFrames;
  state.appliedCrop = null;
  state.individualCrops = {};
  showResults();
}

// ──────────────────────────────────────────────
// 이벤트 바인딩
// ──────────────────────────────────────────────
function bindEvents() {
  setupLightbox();

  // 입력 방식 전환 (YouTube 링크 / 파일 업로드)
  let inputMode = "url";
  $$(".seg-btn").forEach((b) =>
    b.addEventListener("click", () => {
      inputMode = b.dataset.mode;
      $$(".seg-btn").forEach((x) => x.classList.toggle("active", x === b));
      $("#urlPane").classList.toggle("hidden", inputMode !== "url");
      $("#filePane").classList.toggle("hidden", inputMode !== "file");
    })
  );

  // 로컬 도우미 감지
  detectHelper();
  $("#helperRetry").addEventListener("click", async (e) => {
    e.target.disabled = true;
    await detectHelper();
    e.target.disabled = false;
  });
  // 도우미를 나중에 켜고 돌아왔을 때 자동으로 다시 확인
  window.addEventListener("focus", () => {
    if (!helper.base) detectHelper();
  });
  $("#ytUrl").addEventListener("keydown", (e) => {
    if (e.key === "Enter") $("#extractBtn").click();
  });

  // 슬라이더 값 표시
  const bindRange = (id, out, fmt = (v) => v) => {
    const s = $(id);
    const o = $(out);
    const update = () => (o.textContent = fmt(s.value));
    s.addEventListener("input", update);
    update();
  };
  bindRange("#frameInterval", "#frameIntervalVal", (v) => `${v}초`);
  bindRange("#brightness", "#brightnessVal", (v) => `${v}%`);
  bindRange("#hashThreshold", "#hashThresholdVal", (v) => v);

  // 추출 시작
  $("#extractBtn").addEventListener("click", async () => {
    const useUrl = inputMode === "url";
    const url = $("#ytUrl").value.trim();
    const file = $("#videoFile").files[0];
    if (useUrl && !isYoutubeUrl(url)) {
      alert("유효한 YouTube 링크를 입력해주세요.");
      return;
    }
    if (!useUrl && !file) {
      alert("영상 파일을 먼저 선택해주세요.");
      return;
    }
    const btn = $("#extractBtn");
    btn.disabled = true;
    btn.textContent = "추출 중...";
    try {
      if (useUrl) await runFromYoutube(url);
      else {
        state.sourceName = file.name;
        await runExtraction(file);
      }
    } catch (e) {
      console.error(e);
      alert("추출 중 오류: " + e.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "🎼 악보 추출 시작";
    }
  });

  // 크롭 드래그 + 숫자 입력
  setupCropDrag();
  ["Top", "Bottom", "Left", "Right"].forEach((k) => {
    $(`#crop${k}`).addEventListener("change", (e) => {
      state.pendingCrop[k.toLowerCase()] = clampPct(parseFloat(e.target.value) || 0);
      syncCropInputs();
      drawCropPreview();
    });
  });

  // 전체 적용 / 초기화
  $("#applyCrop").addEventListener("click", () => {
    const p = state.pendingCrop;
    state.appliedCrop = Object.values(p).some((v) => v > 0) ? { ...p } : null;
    renderCropStatus();
    renderGrid();
  });
  $("#resetCrop").addEventListener("click", () => {
    state.appliedCrop = null;
    state.individualCrops = {};
    state.pendingCrop = { top: 0, bottom: 0, left: 0, right: 0 };
    syncCropInputs();
    drawCropPreview();
    renderCropStatus();
    renderGrid();
  });

  // 전체 선택 / 해제
  $("#selectAll").addEventListener("click", () => {
    state.frames.forEach((f) => (f.selected = true));
    renderGrid();
    updateExportSummary();
  });
  $("#deselectAll").addEventListener("click", () => {
    state.frames.forEach((f) => (f.selected = false));
    renderGrid();
    updateExportSummary();
  });

  // 미리보기
  $("#togglePreview").addEventListener("click", () => {
    const box = $("#previewArea");
    if (box.classList.contains("hidden")) {
      box.innerHTML = "";
      getCroppedImages().forEach((c, i) => {
        box.appendChild(
          el("figure", { style: "margin:0 0 12px" }, [
            el("img", { src: c.toDataURL("image/png"), style: "max-width:100%;border:1px solid var(--border);border-radius:8px" }),
            el("figcaption", { class: "log", text: `score_${String(i + 1).padStart(3, "0")}` }),
          ])
        );
      });
      box.classList.remove("hidden");
    } else {
      box.classList.add("hidden");
    }
  });

  // 내보내기
  $("#exportPng").addEventListener("click", async (e) => {
    e.target.disabled = true;
    try {
      await exportPngZip();
    } finally {
      e.target.disabled = false;
    }
  });
  $("#exportAutoPdf").addEventListener("click", () => {
    const m = parseFloat($("#pdfMargin").value) || 10;
    const s = parseFloat($("#pdfSpacing").value) || 5;
    exportAutoPdf(m, s);
  });
  $("#exportIndPdf").addEventListener("click", () => exportIndividualPdf());

  // 도우미 없이 쓰는 경우: ytdown.to 링크 갱신
  const ytInput = $("#ytUrl");
  const ytLink = $("#ytLink");
  const updateYt = () => {
    const u = ytInput.value.trim();
    ytLink.href = u
      ? `https://app.ytdown.to/en35/?url=${encodeURIComponent(u)}`
      : "https://app.ytdown.to/en35/";
  };
  ytInput.addEventListener("input", updateYt);
  updateYt();
}

document.addEventListener("DOMContentLoaded", bindEvents);
