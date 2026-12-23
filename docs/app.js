/*
 * 합창 악보 추출기 - 정적 웹앱 (GitHub Pages)
 * 서버 없이 브라우저 안에서 동작합니다.
 * 영상 업로드 → 프레임 추출 → 악보 감지 → 중복 제거 → 크롭 → PDF/PNG 내보내기
 *
 * 악보 판별과 같은 페이지 비교는 detect.js, 진행 표시 지우기는 clean.js 에 있습니다.
 * YouTube 링크는 브라우저가 직접 받을 수 없으므로, 내 PC에서 실행되는
 * 로컬 도우미(local_server.py, yt-dlp)가 받아서 넘겨줍니다.
 * 도우미가 없으면 외부 다운로더 안내 + 파일 업로드로 대체합니다.
 */

const { toGray, analyze, similarity, coveredBy, inkLevel } = ScoreDetect; // detect.js
const { compose } = ScoreClean; // clean.js

// 저장 프레임 최대 가로 폭. 1080p 영상은 그대로 두고, 메모리가 적은 기기만 줄인다
const MAX_STORE_W = (navigator.deviceMemory || 8) >= 4 ? 1920 : 1280;
const DETECT_W = 960;     // 악보 감지·비교용 폭 (이보다 작으면 오선 다섯 줄이 뭉개진다)
const IS_MOBILE = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);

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
  source: null,        // 추출에 쓴 영상 File/Blob (구간 다시 추출용)
  duration: 0,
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
  setTimeout(() => URL.revokeObjectURL(url), 60000); // 폰은 저장이 늦게 시작될 수 있다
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

const SEEK_TIMEOUT_MS = 15000; // 응답 없는 영상에서 끝없이 기다리지 않도록

function seek(video, time) {
  return new Promise((resolve, reject) => {
    const finish = (fn, arg) => {
      clearTimeout(timer);
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("error", onErr);
      fn(arg);
    };
    const onSeeked = () => finish(resolve);
    const onErr = () => finish(reject, new Error("프레임 seek 실패"));
    const timer = setTimeout(onErr, SEEK_TIMEOUT_MS);
    video.addEventListener("seeked", onSeeked);
    video.addEventListener("error", onErr);
    video.currentTime = Math.min(time, Math.max(0, video.duration - 0.05));
  });
}

// ──────────────────────────────────────────────
// 겹침 점수: 잉크(배경보다 어두운 픽셀) 중 진한 검정이 아닌 회색 픽셀 비율.
// 반투명하게 겹친 이전/다음 페이지가 회색으로 남아 점수가 올라간다.
// ──────────────────────────────────────────────
const REPLACE_MARGIN = 0.01; // 이만큼 이상 더 깨끗해야 대표 프레임 교체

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

// ──────────────────────────────────────────────
// 페이지가 넘어가는 중에 찍힌 화면 골라내기
// 한 번만 보인 화면을 두 가지로 확인한다.
//  1) 앞뒤 페이지가 겹쳐 보이는 화면: 잉크 대부분이 앞 페이지나 뒤 페이지에도 있다
//  2) 밀려나는 중인 화면: 0.25초 앞뒤가 모두 다른 화면이다
// 바로 옆 화면이 이미 찾은 페이지와 같으면 압축 잡음 때문에 따로 남은 중복이므로 함께 뺀다.
// 계속 움직이는(스크롤) 영상은 거의 모든 화면이 2)에 걸리므로 그때는 2)를 쓰지 않는다.
// ──────────────────────────────────────────────
const SETTLE_SEC = 0.25;

// 앞뒤 페이지와 많이 겹치고 잉크가 흐린가. 많이 흐리면 덜 겹쳐도 전환 화면으로 본다
function isBlend(e, prev, next) {
  const covered = coveredBy(e.sig, prev && prev.sig, next && next.sig);
  const faded = e.ghost / Math.max(prev ? prev.ghost : 0, next ? next.ghost : 0, 0.01);
  // 검은 화면으로 사라지거나 검은 화면에서 나타나는 중이면 종이 밝기가 이웃과 다르다
  const dimmed = [prev, next].some((n) => n && Math.abs(e.paper - n.paper) > 30);
  return (covered >= 0.9 && faded >= 1.03) || (covered >= 0.65 && (faded >= 1.15 || dimmed));
}

async function dropTransitionEntries(entries, sameThresh, sigAt) {
  const once = entries.filter((e) => e.count === 1);
  if (!once.length || entries.length < 2) return { kept: entries, moving: false };
  const drop = new Set();
  const moving = new Set();
  for (const e of once) {
    const i = entries.indexOf(e);
    const prev = entries.slice(0, i).reverse().find((x) => x.count > 1);
    const next = entries.slice(i + 1).find((x) => x.count > 1);
    if ((prev || next) && isBlend(e, prev, next)) {
      drop.add(e);
      continue;
    }
    let settled = false;
    for (const d of [SETTLE_SEC, -SETTLE_SEC]) {
      const sig = await sigAt(e.timestamp + d);
      if (!sig || similarity(e.sig, sig, DETECT_W) < sameThresh) continue;
      settled = true;
      // 압축이 거칠어 따로 남은 화면: 바로 옆 화면이 이미 찾은 페이지와 같으면 중복이다
      if (entries.some((x) => x !== e && !drop.has(x) && similarity(x.sig, sig, DETECT_W) >= sameThresh)) drop.add(e);
      break;
    }
    if (!settled) moving.add(e);
  }
  const isScroll = moving.size > entries.length / 2;
  if (!isScroll) for (const e of moving) drop.add(e);
  return { kept: entries.filter((e) => !drop.has(e)), moving: isScroll };
}

// ──────────────────────────────────────────────
// 진행 표시 지우기: 페이지가 보인 동안 화면을 여러 번 더 찍어 표시가 없는 부분끼리 합친다
// ──────────────────────────────────────────────
const CLEAN_STEP = 0.5;       // 찍는 간격 (초)
const CLEAN_SEEKS = 12;       // 페이지마다 최대로 찍는 횟수
const CLEAN_FRAMES = 9;       // 합치는 화면 수
const CLEAN_SAME = 4;         // 가장 많이 바뀐 칸의 평균 차이가 이보다 작으면 같은 화면
const CLEAN_COVER = 0.93;     // 대표 화면에 없는 잉크가 이보다 많이 섞이면 전환 중인 화면
const CLEAN_FADE = 12;        // 잉크 밝기가 이만큼 다르면 나타나거나 사라지는 중인 화면
const CLEAN_MIN = 0.0002;     // 이보다 적게 달라지면 표시가 없던 것으로 보고 원래 화면을 둔다

// 24px 칸별 평균 차이 가운데 가장 큰 값. 작은 썸네일로는 놓치는 가는 막대도 잡힌다
function blockDiff(a, b, w) {
  const B = 24;
  const cols = Math.ceil(w / B);
  const sum = new Uint32Array(cols * Math.ceil(a.length / w / B));
  for (let y = 0, i = 0; i < a.length; y++) {
    const row = ((y / B) | 0) * cols;
    for (let x = 0; x < w; x++, i++) sum[row + ((x / B) | 0)] += Math.abs(a[i] - b[i]);
  }
  return Math.max(...sum) / (B * B);
}

async function cleanEntry(video, reader, entry, { sameThresh, brightness, interval }) {
  // 다시 나온 페이지는 가사 절이 다를 수 있으므로 가장 오래 이어진 구간만 쓴다
  const run = entry.runs.reduce((a, b) => (b.t1 - b.t0 > a.t1 - a.t0 ? b : a));
  // 페이지는 처음 찍힌 때보다 조금 먼저 나타나고 조금 늦게 사라진다. 그 사이도 본다
  const from = Math.max(0, run.t0 - interval + 0.05);
  const len = Math.min(video.duration, run.t1 + interval - 0.05) - from;
  const { storeW: w, storeH: h, detW, detH } = reader;
  const shots = [entry.canvas.getContext("2d").getImageData(0, 0, w, h).data];
  const grays = [reader.grayOf(entry.canvas)];
  const level = inkLevel(grays[0], entry.sig);
  const steps = Math.min(CLEAN_SEEKS - 1, Math.max(2, Math.ceil(len / CLEAN_STEP)));
  for (let k = 0; k <= steps && shots.length < CLEAN_FRAMES && !extraction.stop; k++) {
    await seek(video, from + (len * k) / steps);
    const gray = reader.capture();
    // 멈춰 있는 표시는 한 번만 센다. 한 곳에 오래 머문 표시가 중앙값을 차지하지 않게 한다
    if (grays.some((x) => blockDiff(gray, x, detW) < CLEAN_SAME)) continue;
    const info = analyze(gray, detW, detH, brightness);
    if (!info.isScore || similarity(info.sig, entry.sig, detW) < sameThresh) continue;
    // 옆 페이지가 비쳐 보이거나 옅어지는 중인 화면은 빼고
    if (coveredBy(info.sig, entry.sig) < CLEAN_COVER || Math.abs(inkLevel(gray, entry.sig) - level) > CLEAN_FADE) continue;
    grays.push(gray);
    shots.push(reader.pixels());
  }
  const { data, changed } = compose(shots, w, h, entry.dark);
  if (changed < CLEAN_MIN) return false;
  const c = el("canvas", {});
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(w, h);
  img.data.set(data);
  ctx.putImageData(img, 0, 0);
  // 지운 결과가 여전히 같은 악보일 때만 쓴다
  const info = analyze(reader.grayOf(c), detW, detH, brightness);
  if (!info.isScore || similarity(info.sig, entry.sig, detW) < sameThresh) return false;
  entry.other = await canvasBlob(entry.canvas); // 되돌리기용 원래 화면
  entry.canvas = c;
  entry.content = info.content;
  entry.sig = info.sig;
  return true;
}

function canvasBlob(canvas) {
  return new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
}

// 표시를 지운 화면과 원래 화면 맞바꾸기 (보이지 않는 쪽은 메모리를 아끼려 PNG 로 둔다)
async function swapCleaned() {
  for (const f of state.frames) {
    if (!f.other) continue;
    const bmp = await createImageBitmap(f.other);
    f.other = await canvasBlob(f.canvas);
    f.canvas.getContext("2d").drawImage(bmp, 0, 0);
    bmp.close();
  }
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

// 어두운 배경에 흰 악보는 흰 종이에 검은 악보로 뒤집는다 (인쇄용)
function invertCanvas(src) {
  const c = el("canvas", {});
  c.width = src.width;
  c.height = src.height;
  const ctx = c.getContext("2d");
  ctx.drawImage(src, 0, 0);
  const img = ctx.getImageData(0, 0, c.width, c.height);
  const d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    d[i] = 255 - d[i];
    d[i + 1] = 255 - d[i + 1];
    d[i + 2] = 255 - d[i + 2];
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

function getCroppedImages() {
  const out = [];
  const invert = $("#invertDark").checked;
  state.frames.forEach((f, i) => {
    if (!f.selected) return;
    const c = applyCrop(f.canvas, effectiveCrop(i));
    out.push(f.dark && invert ? invertCanvas(c) : c);
  });
  return out;
}

// 선택한 페이지들의 악보 영역을 모두 담는 가장 작은 크롭. 페이지마다 다르게 자르면
// 오선 크기가 들쭉날쭉해지므로 한 값으로 맞춘다.
function autoCropFor(frames) {
  const boxes = frames.map((f) => f.content).filter(Boolean);
  if (!boxes.length) return null;
  const pad = 0.012;
  const pct = (v) => Math.max(0, Math.round((v - pad) * 1000) / 10);
  return {
    top: pct(Math.min(...boxes.map((b) => b.top))),
    left: pct(Math.min(...boxes.map((b) => b.left))),
    bottom: pct(1 - Math.max(...boxes.map((b) => b.bottom))),
    right: pct(1 - Math.max(...boxes.map((b) => b.right))),
  };
}

// ──────────────────────────────────────────────
// 내보내기 (PNG ZIP, A4 PDF)
// ──────────────────────────────────────────────
// 화질/용량 설정 (exporter.py 의 QUALITY_PRESETS 와 동일)
// 악보는 대부분 흑백이라 흑백 JPEG 로 저장하면 글자 선명도는 유지하면서 용량이 크게 준다.
const EXPORT_QUALITY = {
  original: { maxW: null, gray: false, jpeg: null },
  high: { maxW: 2000, gray: false, jpeg: 0.92 },
  standard: { maxW: 1600, gray: true, jpeg: 0.85 },
  small: { maxW: 1200, gray: true, jpeg: 0.75 },
};

function exportQuality() {
  return EXPORT_QUALITY[$("#exportQuality").value] || EXPORT_QUALITY.standard;
}

// 캔버스 → { dataURL, format, ext } (화질 설정 적용)
function encodeForExport(canvas, q) {
  let c = canvas;
  if ((q.maxW && canvas.width > q.maxW) || q.gray) {
    const w = q.maxW && canvas.width > q.maxW ? q.maxW : canvas.width;
    const h = Math.round((canvas.height * w) / canvas.width);
    c = el("canvas", {});
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d");
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(canvas, 0, 0, w, h);
    if (q.gray) {
      const img = ctx.getImageData(0, 0, w, h);
      const d = img.data;
      for (let i = 0; i < d.length; i += 4) {
        const g = (d[i] * 0.299 + d[i + 1] * 0.587 + d[i + 2] * 0.114) | 0;
        d[i] = d[i + 1] = d[i + 2] = g;
      }
      ctx.putImageData(img, 0, 0);
    }
  }
  if (q.jpeg == null) return { dataURL: c.toDataURL("image/png"), format: "PNG", ext: "png" };
  return { dataURL: c.toDataURL("image/jpeg", q.jpeg), format: "JPEG", ext: "jpg" };
}

function formatSize(bytes) {
  return bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

function showExportInfo(filename, bytes) {
  const box = $("#exportInfo");
  box.textContent = `💾 ${filename} 저장 (${formatSize(bytes)})`;
  box.classList.remove("hidden");
}

async function exportPngZip() {
  const imgs = getCroppedImages();
  const base = exportBaseName();
  const q = exportQuality();
  const zip = new JSZip();
  imgs.forEach((c, i) => {
    const enc = encodeForExport(c, q);
    const name = `${base}_${String(i + 1).padStart(3, "0")}.${enc.ext}`;
    zip.file(name, dataURLToBase64(enc.dataURL), { base64: true });
  });
  const blob = await zip.generateAsync({ type: "blob" });
  downloadBlob(blob, `${base}.zip`);
  showExportInfo(`${base}.zip`, blob.size);
}

// PNG 는 jsPDF 기본값이 무압축이라 매우 커지므로 압축 지정
const PDF_PNG_COMPRESSION = "MEDIUM";

function savePdf(pdf, filename) {
  const blob = pdf.output("blob");
  downloadBlob(blob, filename);
  showExportInfo(filename, blob.size);
}

function exportAutoPdf(marginMm, spacingMm) {
  const { jsPDF } = window.jspdf;
  const pdf = new jsPDF({ unit: "mm", format: "a4", compress: true });
  const pageW = 210;
  const pageH = 297;
  const contentW = pageW - 2 * marginMm;
  let y = marginMm;
  const q = exportQuality();
  const imgs = getCroppedImages();
  imgs.forEach((c) => {
    const dispW = contentW;
    const dispH = contentW * (c.height / c.width);
    if (y + dispH > pageH - marginMm && y > marginMm) {
      pdf.addPage();
      y = marginMm;
    }
    const enc = encodeForExport(c, q);
    pdf.addImage(enc.dataURL, enc.format, marginMm, y, dispW, dispH, undefined, PDF_PNG_COMPRESSION);
    y += dispH + spacingMm;
  });
  savePdf(pdf, `${exportBaseName()}.pdf`);
}

function exportIndividualPdf() {
  const { jsPDF } = window.jspdf;
  const pdf = new jsPDF({ unit: "mm", format: "a4", compress: true });
  const pageW = 210;
  const pageH = 297;
  const margin = 10;
  const contentW = pageW - 2 * margin;
  const contentH = pageH - 2 * margin;
  const q = exportQuality();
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
    const enc = encodeForExport(c, q);
    pdf.addImage(enc.dataURL, enc.format, x, y, dispW, dispH, undefined, PDF_PNG_COMPRESSION);
  });
  savePdf(pdf, `${exportBaseName()}_개별.pdf`);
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
  let before = null;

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
    before = { ...state.pendingCrop };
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
    if (!dragging) return;
    dragging = false;
    // 살짝 건드리기만 한 것은 크롭으로 보지 않는다 (폰에서 스크롤하다 닿는 경우)
    const p = state.pendingCrop;
    if (100 - p.left - p.right < 5 || 100 - p.top - p.bottom < 5) {
      state.pendingCrop = before;
      syncCropInputs();
      drawCropPreview();
    }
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

// 그리드용 썸네일: 원본 PNG 대신 가로 최대 1000px JPEG (생성·표시가 훨씬 빠름)
const GRID_THUMB_W = 1000;
function gridThumbURL(canvas) {
  if (canvas.width <= GRID_THUMB_W) return canvas.toDataURL("image/jpeg", 0.9);
  const c = el("canvas", {});
  c.width = GRID_THUMB_W;
  c.height = Math.round((canvas.height * GRID_THUMB_W) / canvas.width);
  const ctx = c.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(canvas, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.9);
}

function renderGrid() {
  const grid = $("#frameGrid");
  grid.innerHTML = "";
  state.frames.forEach((f, i) => {
    const cropped = applyCrop(f.canvas, effectiveCrop(i));
    const img = el("img", { src: gridThumbURL(cropped), title: "클릭하여 크게 보기" });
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
        el("span", { class: "rescan-btns" }, [
          el("button", { class: "link-btn", title: "이 프레임 앞 구간에서 빠진 화면 찾기", text: "◀ 앞 구간",
                         onclick: () => openRescan(i, "before") }),
          el("button", { class: "link-btn", title: "이 프레임 뒤 구간에서 빠진 화면 찾기", text: "뒤 구간 ▶",
                         onclick: () => openRescan(i, "after") }),
        ]),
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

  const cur = state.individualCrops[i] || state.appliedCrop || { top: 0, bottom: 0, left: 0, right: 0 };
  const mk = (label, key) => {
    const inp = el("input", {
      type: "number",
      min: "0",
      max: "95",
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
  return Math.max(0, Math.min(95, v));
}

// 개별 카드 미리보기만 갱신 (전체 재렌더 없이)
// ──────────────────────────────────────────────
// 누락된 구간 다시 추출 (특정 프레임 앞/뒤 구간을 촘촘히 다시 보기)
// ──────────────────────────────────────────────
const rescan = { candidates: [], running: false };

function openRescan(i, dir) {
  if (!state.source) {
    alert("원본 영상이 없어 다시 추출할 수 없습니다. 영상을 다시 추출해주세요.");
    return;
  }
  const sorted = state.frames;
  const cur = sorted[i].first;
  let start;
  let end;
  if (dir === "before") {
    start = i > 0 ? sorted[i - 1].first : 0;
    end = cur;
  } else {
    start = cur;
    end = i < sorted.length - 1 ? sorted[i + 1].first : state.duration;
  }
  $("#rsTitle").textContent = `#${i + 1} ${dir === "before" ? "앞" : "뒤"} 구간 다시 추출`;
  $("#rsStart").value = start.toFixed(1);
  $("#rsEnd").value = end.toFixed(1);
  $("#rsStart").max = $("#rsEnd").max = state.duration.toFixed(1);
  $("#rsList").innerHTML = "";
  $("#rsStatus").textContent = "구간과 간격을 확인하고 '후보 찾기'를 눌러주세요.";
  $("#rsAdd").disabled = true;
  rescan.candidates = [];
  $("#rescanDlg").classList.remove("hidden");
  document.body.style.overflow = "hidden";
}

function closeRescan() {
  rescan.running = false;
  $("#rescanDlg").classList.add("hidden");
  document.body.style.overflow = "";
}

async function findCandidates() {
  const start = Math.max(0, parseFloat($("#rsStart").value) || 0);
  const end = Math.min(state.duration, parseFloat($("#rsEnd").value) || 0);
  const step = parseFloat($("#rsInterval").value);
  const onlyScore = $("#rsOnlyScore").checked;
  const brightness = parseInt($("#brightness").value, 10) / 100;
  const sameThresh = sameThreshold();
  if (!(end > start)) {
    $("#rsStatus").textContent = "끝 시간이 시작 시간보다 커야 합니다.";
    return;
  }
  const btn = $("#rsFind");
  btn.disabled = true;
  rescan.running = true;
  rescan.candidates = [];
  $("#rsList").innerHTML = "";
  $("#rsAdd").disabled = true;

  let video;
  try {
    video = await loadVideo(state.source);
  } catch (e) {
    $("#rsStatus").textContent = "❌ " + e.message;
    btn.disabled = false;
    return;
  }
  const reader = makeFrameReader(video);
  const MAX = 60;
  // 이미 추출된 프레임들의 겹침 점수 기준 → 이보다 높으면 '겹침' 표시
  const ghosts = state.frames.map((f) => f.ghost).filter((g) => g != null);
  const gBase = ghosts.length ? median(ghosts) : null;
  // 서로 다른 페이지끼리 비교하므로 중복 제거(8%)보다 넉넉한 기준 (frame_extract.py 와 동일)
  const ghostLimit = gBase === null ? null : Math.max(gBase * 1.25, gBase + 0.06);
  let prevThumb = null;
  let prevSig = null;
  const total = Math.floor((end - start) / step) + 1;
  for (let k = 0; k < total && rescan.running; k++) {
    const t = Math.min(end, start + k * step);
    try {
      await seek(video, t);
    } catch (e) {
      break;
    }
    $("#rsStatus").textContent = `확인 중... ${t.toFixed(1)}초 (${k + 1}/${total}) · 후보 ${rescan.candidates.length}개`;
    const thumb = reader.thumb();
    if (prevThumb && thumbDiff(thumb, prevThumb) < SAME_DIFF) continue;
    prevThumb = thumb;
    const gray = reader.capture();
    const info = analyze(gray, reader.detW, reader.detH, brightness);
    if (onlyScore && !info.isScore) continue;
    if (prevSig && info.sig && similarity(info.sig, prevSig, reader.detW) >= 0.97) continue;
    prevSig = info.sig;
    const similar = state.frames.some((f) => similarity(info.sig, f.sig, reader.detW) >= sameThresh);
    const ghost = ghostScore(gray);
    const cand = { canvas: reader.copy(), timestamp: t, sig: info.sig, content: info.content, dark: !!info.dark,
                   ghost, similar, checked: false,
                   overlap: ghostLimit !== null && ghost > ghostLimit };
    rescan.candidates.push(cand);
    renderCandidate(cand);
    if (rescan.candidates.length >= MAX) break;
    if (k % 5 === 0) await new Promise((r) => setTimeout(r, 0));
  }
  URL.revokeObjectURL(video.src);
  btn.disabled = false;
  if (!rescan.running) return;
  rescan.running = false;
  $("#rsStatus").textContent = rescan.candidates.length
    ? `후보 ${rescan.candidates.length}개 · 추가할 화면을 선택해주세요.` +
      (rescan.candidates.length >= MAX ? ` (최대 ${MAX}개까지만 표시)` : "")
    : "이 구간에서 새 화면을 찾지 못했습니다. 간격을 줄이거나 '악보로 보이는 화면만'을 끄고 다시 시도해보세요.";
}

function renderCandidate(cand) {
  const cb = el("input", { type: "checkbox" });
  cb.addEventListener("change", () => {
    cand.checked = cb.checked;
    card.classList.toggle("deselected", !cb.checked);
    $("#rsAdd").disabled = !rescan.candidates.some((c) => c.checked);
  });
  const img = el("img", { src: gridThumbURL(cand.canvas) });
  img.addEventListener("click", () => cb.click());
  const card = el("div", { class: "frame-card deselected" }, [
    img,
    el("div", { class: "meta" }, [
      el("label", { class: "sel" }, [cb, `${cand.timestamp.toFixed(1)}초`]),
      cand.overlap
        ? el("span", { class: "badge", text: "겹침", title: "페이지 전환 중이라 앞뒤 페이지가 겹쳐 보이는 화면" })
        : cand.similar
          ? el("span", { class: "badge", text: "기존과 비슷", title: "이미 추출된 프레임과 비슷한 화면" })
          : null,
    ]),
  ]);
  $("#rsList").appendChild(card);
}

function addCandidates() {
  const picked = rescan.candidates.filter((c) => c.checked);
  if (!picked.length) return;
  // 개별 크롭은 index 기준이므로 프레임 객체 기준으로 옮겼다가 다시 매긴다
  const crops = new Map();
  state.frames.forEach((f, i) => {
    if (state.individualCrops[i]) crops.set(f, state.individualCrops[i]);
  });
  for (const c of picked) {
    state.frames.push({ canvas: c.canvas, timestamp: c.timestamp, first: c.timestamp, selected: true, sig: c.sig, content: c.content, dark: c.dark, ghost: c.ghost });
  }
  state.frames.sort((a, b) => a.first - b.first); // 도돌이표로 다시 나온 페이지도 처음 나온 자리에 둔다
  state.individualCrops = {};
  state.frames.forEach((f, i) => {
    if (crops.has(f)) state.individualCrops[i] = crops.get(f);
  });
  closeRescan();
  renderGrid();
  updateExportSummary();
  $("#resultCount").textContent = `찾은 악보 (${state.frames.length}페이지)`;
  const log = $("#statusLog");
  log.textContent += `➕ 구간 다시 추출로 ${picked.length}개 프레임 추가\n`;
}

function setupRescan() {
  $("#rsClose").addEventListener("click", closeRescan);
  $("#rsFind").addEventListener("click", findCandidates);
  $("#rsAdd").addEventListener("click", addCandidates);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("#rescanDlg").classList.contains("hidden")) closeRescan();
  });
}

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
  card.querySelector("img").src = gridThumbURL(cropped);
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
  const cleaned = state.frames.filter((f) => f.other).length;
  $("#cleanRow").classList.toggle("hidden", !cleaned);
  $("#cleanCount").textContent = `${cleaned}페이지`;
  $("#cleanMarks").checked = true;
  $("#invertRow").classList.toggle("hidden", !state.frames.some((f) => f.dark));
  // 크롭 기준 이미지 = 첫 프레임
  state.refImage = state.frames[0].canvas;
  state.pendingCrop = { top: 0, bottom: 0, left: 0, right: 0 };
  syncCropInputs();
  drawCropPreview();
  renderCropStatus();
  renderGrid();
  updateExportSummary();
  $("#resultCount").textContent = `찾은 악보 (${state.frames.length}페이지)`;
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
  const eta = $("#statusEta");
  eta.textContent = "";
  return {
    setEta: (ms) => {
      const sec = Math.round(ms / 1000);
      eta.textContent = sec < 1 ? "" : sec < 60 ? `${sec}초쯤 남음` : `${Math.round(sec / 60)}분쯤 남음`;
    },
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

const helper = { base: null, version: "", js: true };

function isYoutubeUrl(u) {
  return YT_RE.test(u.trim());
}

// 공유하거나 붙여넣은 글에서 YouTube 링크만 골라낸다 ("제목 https://youtu.be/..." 같은 글)
function findYoutubeUrl(text) {
  return (String(text || "").match(/https?:\/\/[^\s<>"']+/g) || []).find(isYoutubeUrl) || "";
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

// 도우미가 이 페이지를 직접 서빙 중이면 같은 origin, 아니면(Cloudflare, GitHub Pages) 기본 포트 확인.
// 폰에는 도우미가 없으므로 기본 포트를 찾지 않는다 (권한 창만 뜬다)
async function detectHelper() {
  const candidates = [];
  if (/^https?:$/.test(location.protocol) && !/\.(workers\.dev|github\.io)$/.test(location.hostname)) candidates.push(location.origin);
  if (!IS_MOBILE && !candidates.includes(HELPER_DEFAULT)) candidates.push(HELPER_DEFAULT);

  helper.base = null;
  for (const base of candidates) {
    const info = await probeHelper(base);
    if (info) {
      helper.base = base;
      helper.version = info.ytdlp || "";
      helper.js = info.js !== false; // 예전 도우미는 이 값을 보내지 않는다
      break;
    }
  }
  renderHelperStatus();
  return helper.base !== null;
}

function renderHelperStatus() {
  const ok = $("#helperOk");
  ok.classList.toggle("hidden", !helper.base);
  $("#helperMissing").classList.toggle("hidden", !!helper.base || IS_MOBILE);
  $("#helperMobile").classList.toggle("hidden", !!helper.base || !IS_MOBILE);
  if (helper.base) {
    ok.textContent =
      "✅ 도우미 연결됨 — 링크만 넣고 추출을 시작하세요." +
      (helper.version ? ` (yt-dlp ${helper.version})` : "") +
      (helper.js ? "" : " 도우미 컴퓨터에 deno 가 없어 받지 못하는 영상이 있을 수 있습니다.");
  }
}

// 폰에서 공개 웹앱 주소로 들어왔을 때, 적어 둔 내 도우미 주소로 넘어간다
const MY_HELPER_KEY = "myHelper";
function helperAddress(text) {
  try {
    const u = new URL(/^https?:\/\//i.test(text.trim()) ? text.trim() : `https://${text.trim()}`);
    return u.protocol === "https:" && u.hostname.includes(".") ? u.origin : "";
  } catch (e) {
    return "";
  }
}

function setupMyHelper() {
  const input = $("#myHelper");
  try {
    input.value = localStorage.getItem(MY_HELPER_KEY) || "";
  } catch (e) {
    // 저장소를 막아 둔 브라우저에서는 매번 적는다
  }
  $("#openMyHelper").addEventListener("click", () => {
    const base = helperAddress(input.value);
    if (!base) {
      alert("도우미 주소를 확인해주세요. 예: https://내컴퓨터.xxxx.ts.net:8444");
      return;
    }
    try {
      localStorage.setItem(MY_HELPER_KEY, base);
    } catch (e) {
      // 저장하지 못해도 여는 데는 문제없다
    }
    const link = findYoutubeUrl($("#ytUrl").value);
    location.href = `${base}/${link ? `?url=${encodeURIComponent(link)}` : ""}`;
  });
}

// 유튜브 앱에서 공유하면 링크가 주소에 붙어 온다. 안드로이드는 url 대신 text 에 넣는 일이 많다
function takeSharedLink() {
  const q = new URLSearchParams(location.search);
  const link = ["url", "text", "title"].map((k) => findYoutubeUrl(q.get(k))).find(Boolean) || "";
  if (["url", "text", "title"].some((k) => q.has(k))) history.replaceState(null, "", location.pathname);
  return link;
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

// 폰은 화면이 꺼지거나 다른 앱으로 가면 연결이 잠깐 끊긴다. 곧바로 포기하지 않고 다시 시도한다
const RETRY_WAIT_MS = 2000;
async function retry(times, fn) {
  for (let k = 1; ; k++) {
    try {
      return await fn();
    } catch (e) {
      if (k >= times || e.final) throw e;
      await new Promise((r) => setTimeout(r, RETRY_WAIT_MS));
    }
  }
}

// 되풀이해도 소용없는 오류
function finalError(message) {
  return Object.assign(new Error(message), { final: true });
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
    job = await retry(30, async () => {
      const poll = await fetch(`${api}/jobs/${job.id}`, { cache: "no-store" });
      const state = await poll.json();
      if (!poll.ok) throw finalError(state.error || "다운로드 상태를 확인할 수 없습니다.");
      return state;
    });
  }
  if (job.status === "error") throw new Error(describeDownloadError(job));

  ui.setProgress(1);
  ui.addLog(`다운로드 완료 (${(job.size / 1024 / 1024).toFixed(1)} MB)`);
  state.sourceName = job.title || "";
  const blob = await retry(3, async () => {
    const res = await fetch(`${api}/jobs/${job.id}/file`);
    if (!res.ok) throw finalError("다운로드된 영상을 가져오지 못했습니다.");
    const body = await res.blob();
    if (body.size !== job.size) throw new Error("영상을 끝까지 받지 못했습니다. 다시 시도해주세요.");
    return body;
  });
  fetch(`${api}/jobs/${job.id}`, { method: "DELETE" }).catch(() => {}); // 도우미의 임시 파일 지우기
  return blob;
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
  const screenOff = await keepScreenOn();
  try {
    blob = await downloadViaHelper(url, parseInt($("#maxRes").value, 10), ui);
  } catch (e) {
    ui.addLog("❌ " + e.message);
    return;
  } finally {
    screenOff();
  }
  await runExtraction(blob, { append: true });
}

// ──────────────────────────────────────────────
// 프레임 리더: 같은 화면이면 무거운 그리기·분석을 건너뛴다
// (악보 영상은 같은 페이지가 몇 초씩 멈춰 있어 대부분이 여기에 해당)
// ──────────────────────────────────────────────
const THUMB_W = 64;
const THUMB_H = 36;
const SAME_DIFF = 0.5; // 썸네일 평균 차이가 이보다 작으면 같은 화면

let thumbCtx = null;
function thumbOf(source) {
  if (!thumbCtx) {
    const c = el("canvas", {});
    c.width = THUMB_W;
    c.height = THUMB_H;
    thumbCtx = c.getContext("2d", { willReadFrequently: true });
  }
  thumbCtx.drawImage(source, 0, 0, THUMB_W, THUMB_H);
  return thumbCtx.getImageData(0, 0, THUMB_W, THUMB_H).data;
}

function makeFrameReader(video) {
  const vidW = video.videoWidth;
  const vidH = video.videoHeight;
  const storeScale = Math.min(1, MAX_STORE_W / vidW);
  const storeW = Math.round(vidW * storeScale);
  const storeH = Math.round(vidH * storeScale);
  const detW = DETECT_W;
  const detH = Math.max(1, Math.round(storeH * (DETECT_W / storeW)));

  const big = el("canvas", {});
  big.width = storeW;
  big.height = storeH;
  const bigCtx = big.getContext("2d");
  const det = el("canvas", {});
  det.width = detW;
  det.height = detH;
  const detCtx = det.getContext("2d", { willReadFrequently: true });

  return {
    storeW,
    storeH,
    detW,
    detH,
    big,
    // 현재 화면의 작은 썸네일 (RGB)
    thumb() {
      return thumbOf(video);
    },
    // 저장용 캔버스와 감지용 grayscale
    capture() {
      bigCtx.drawImage(video, 0, 0, storeW, storeH);
      return this.grayOf(big);
    },
    grayOf(canvas) {
      detCtx.drawImage(canvas, 0, 0, detW, detH);
      return toGray(detCtx.getImageData(0, 0, detW, detH));
    },
    // 마지막으로 capture 한 화면의 픽셀 (RGBA)
    pixels() {
      return bigCtx.getImageData(0, 0, storeW, storeH).data;
    },
    copy() {
      const c = el("canvas", {});
      c.width = storeW;
      c.height = storeH;
      c.getContext("2d").drawImage(big, 0, 0);
      return c;
    },
  };
}

function thumbDiff(a, b) {
  let sum = 0;
  let n = 0;
  for (let i = 0; i < a.length; i += 4) {
    sum += Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]);
    n += 3;
  }
  return sum / n;
}

// 가사 몇 글자만 바뀐 화면은 평균 차이가 작으므로 가장 크게 바뀐 점도 함께 본다
const SAME_MAX = 12;
const STILL_MAX = 6; // 가장 크게 바뀐 점이 이보다 작으면 진행 표시도 움직이지 않은 화면
function thumbMax(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i += 4) m = Math.max(m, Math.abs(a[i + 1] - b[i + 1]));
  return m;
}

// 노란 형광처럼 파랑만 크게 바뀌는 표시도 보도록 세 색을 모두 본다
function thumbMaxRGB(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

// '비슷한 화면 합치기' 값(1~25) → 같은 페이지로 볼 최소 유사도 (10 → 0.90)
function sameThreshold() {
  return 1 - parseInt($("#hashThreshold").value, 10) / 100;
}

// 추출 중 화면이 꺼지면 폰에서 영상 읽기가 멈추므로 켜 둔다 (지원하지 않으면 무시)
async function keepScreenOn() {
  try {
    const lock = await navigator.wakeLock.request("screen");
    return () => lock.release().catch(() => {});
  } catch (e) {
    return () => {};
  }
}

const extraction = { running: false, stop: false };

async function runExtraction(file, { append = false } = {}) {
  const interval = parseFloat($("#frameInterval").value);
  const brightness = parseInt($("#brightness").value, 10) / 100;
  const sameThresh = sameThreshold();

  const { addLog, setProgress, setEta } = statusUI(!append);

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

  const reader = makeFrameReader(video);
  const { detW, detH } = reader;

  const timestamps = [];
  for (let t = 0; t < duration; t += interval) timestamps.push(t);

  addLog(`총 ${timestamps.length}개 지점에서 화면을 확인합니다...`);

  // 같은 페이지 묶음: { canvas, timestamp, sig, ghost, content, dark, count }
  const entries = [];
  let scoreCount = 0;
  let refThumb = null;     // 마지막으로 분석한 화면의 썸네일
  let lastEntry = null;    // 마지막으로 분석한 화면이 들어간 묶음 (악보가 아니면 null)
  let lastShot = null;     // 그 화면의 분석 결과 (reader.big 에 그림이 남아 있다)
  // 페이지가 이어서 보인 구간과, 그동안 화면 일부가 바뀌었는지(진행 표시) 기록
  const seen = (entry, ts, thumb, continued) => {
    const run = entry.runs[entry.runs.length - 1];
    if (continued && run) run.t1 = ts;
    else entry.runs.push({ t0: ts, t1: ts });
    if (continued && !entry.varied && thumbMaxRGB(thumb, entry.lastThumb) >= STILL_MAX) entry.varied = true;
    entry.lastThumb = thumb;
  };
  const useShot = (entry, shot) => {
    entry.canvas.getContext("2d").drawImage(reader.big, 0, 0);
    Object.assign(entry, shot);
  };
  const started = Date.now();
  extraction.stop = false;
  extraction.running = true;
  const screenOff = await keepScreenOn();

  try {
    for (let idx = 0; idx < timestamps.length && !extraction.stop; idx++) {
      const ts = timestamps[idx];
      try {
        await seek(video, ts);
      } catch (e) {
        addLog(`⚠️ ${ts.toFixed(0)}초 이후는 영상을 읽지 못했습니다. 그 앞까지의 결과만 보여드립니다.`);
        break;
      }
      setProgress((idx + 1) / timestamps.length);
      if (idx >= 5) setEta(((Date.now() - started) / (idx + 1)) * (timestamps.length - idx - 1));
      if (idx % 5 === 0) await new Promise((r) => setTimeout(r, 0)); // UI 양보

      const thumb = reader.thumb();
      if (refThumb && thumbDiff(thumb, refThumb) < SAME_DIFF && thumbMax(thumb, refThumb) < SAME_MAX) {
        // 직전에 분석한 화면과 같음 → 분석 생략, 묶음 횟수만 갱신
        if (lastEntry) {
          scoreCount++;
          lastEntry.count++;
          seen(lastEntry, ts, thumb, true);
          // 멈춰 있는 화면이 가장 믿을 만하므로 그 화면을 대표로 삼는다
          if (!lastEntry.steady) {
            if (lastEntry.timestamp !== lastShot.timestamp) useShot(lastEntry, lastShot);
            lastEntry.steady = true;
          }
        }
        continue;
      }
      refThumb = thumb;
      const gray = reader.capture();
      const info = analyze(gray, detW, detH, brightness);
      const before = lastEntry;
      lastEntry = null;
      if (!info.isScore) continue;

      scoreCount++;
      const g = ghostScore(gray);
      let best = null;
      let bestS = sameThresh;
      for (const e of entries) {
        const s = similarity(info.sig, e.sig, detW);
        if (s >= bestS) {
          best = e;
          bestS = s;
        }
      }
      const shot = { timestamp: ts, sig: info.sig, ghost: g, paper: info.paper, content: info.content, dark: info.dark };
      if (!best) {
        best = { canvas: reader.copy(), count: 1, first: ts, runs: [], ...shot };
        entries.push(best);
      } else {
        best.count++;
        // 같은 페이지라면 더 깨끗한(덜 겹친) 프레임으로 교체
        if (!best.steady && g < best.ghost - REPLACE_MARGIN) useShot(best, shot);
      }
      seen(best, ts, thumb, best === before);
      lastEntry = best;
      lastShot = shot;
    }

    setEta(0);
    const { kept, moving } = await dropTransitionEntries(entries, sameThresh, async (t) => {
      if (extraction.stop || t < 0 || t >= duration) return null;
      try {
        await seek(video, t);
      } catch (e) {
        return null;
      }
      return analyze(reader.capture(), detW, detH, brightness).sig;
    });
    const dropped = entries.length - kept.length;

    addLog(`악보 화면 ${scoreCount}개 감지됨`);
    addLog(
      `서로 다른 페이지 ${kept.length}개 (중복 ${scoreCount - entries.length}개 제거` +
        (dropped ? `, 넘어가는 중에 찍힌 화면 ${dropped}개 제외)` : ")")
    );

    // 지나가는 진행 표시 지우기 (움직이는 표시가 한 번이라도 보인 영상만)
    const marked = !moving && kept.some((e) => e.varied) ? kept : [];
    let cleaned = 0;
    for (let k = 0; k < marked.length && !extraction.stop; k++) {
      if (!k) addLog("진행 표시를 지우는 중...");
      setProgress((k + 1) / marked.length);
      await new Promise((r) => setTimeout(r, 0));
      try {
        if (await cleanEntry(video, reader, marked[k], { sameThresh, brightness, interval })) cleaned++;
      } catch (e) {
        console.error(e); // 못 지운 페이지는 원래 화면 그대로 둔다
      }
    }
    if (cleaned) addLog(`진행 표시를 지운 페이지 ${cleaned}개`);

    if (kept.length === 0) {
      addLog("⚠️ 악보 화면을 찾지 못했습니다. '세부 설정'에서 악보 종이 비율을 낮춰 다시 시도해보세요.");
      return;
    }
    if (moving)
      addLog("⚠️ 악보가 계속 움직이는 영상이라 겹치는 화면이 많을 수 있습니다. 필요한 것만 골라주세요.");

    addLog(
      extraction.stop
        ? `⏹ 중지했습니다. 지금까지 찾은 ${kept.length}페이지를 보여드립니다.`
        : `✅ 추출 완료! (${kept.length}페이지)`
    );
    state.source = file;
    state.duration = duration;
    state.frames = kept.map(({ count, steady, runs, varied, lastThumb, ...f }) => ({ ...f, selected: true }));
    state.appliedCrop = null;
    state.individualCrops = {};
    showResults();
  } finally {
    extraction.running = false;
    setEta(0);
    screenOff();
    URL.revokeObjectURL(video.src);
  }
}

// ──────────────────────────────────────────────
// 이벤트 바인딩
// ──────────────────────────────────────────────
function bindEvents() {
  setupLightbox();
  setupRescan();

  // 입력 방식 전환 (YouTube 링크 / 파일 업로드)
  let inputMode = "url";
  const setMode = (mode) => {
    inputMode = mode;
    $$(".seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.mode === mode));
    $("#urlPane").classList.toggle("hidden", mode !== "url");
    $("#filePane").classList.toggle("hidden", mode !== "file");
  };
  $$(".seg-btn").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));

  // 폰에서는 도우미가 보여 주는 페이지일 때만 링크 입력부터, 아니면 파일 업로드부터 보여준다
  setupMyHelper();
  const shared = takeSharedLink();
  $("#ytUrl").value = shared;
  if (IS_MOBILE && !shared) setMode("file");
  detectHelper().then((found) => {
    if (IS_MOBILE && found && !extraction.running && !$("#videoFile").files.length) setMode("url");
  });
  $("#helperRetry").addEventListener("click", async (e) => {
    e.target.disabled = true;
    await detectHelper();
    e.target.disabled = false;
  });
  // 도우미를 나중에 켜고 돌아왔을 때 자동으로 다시 확인
  window.addEventListener("focus", () => {
    if (!helper.base && !extraction.running) detectHelper();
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
  $("#resetSettings").addEventListener("click", () => {
    ["#frameInterval", "#brightness", "#hashThreshold"].forEach((id) => {
      $(id).value = $(id).defaultValue;
      $(id).dispatchEvent(new Event("input"));
    });
  });

  // 추출 시작
  $("#extractBtn").addEventListener("click", async () => {
    const useUrl = inputMode === "url";
    const url = findYoutubeUrl($("#ytUrl").value) || $("#ytUrl").value.trim();
    const file = $("#videoFile").files[0];
    if (useUrl && IS_MOBILE && !helper.base) {
      alert("이 주소에서는 폰으로 링크를 바로 추출할 수 없습니다. 내 도우미 주소로 열거나 영상 파일을 올려주세요.");
      return;
    }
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
    $("#stopBtn").classList.remove("hidden");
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
      $("#stopBtn").classList.add("hidden");
    }
  });

  $("#stopBtn").addEventListener("click", () => {
    extraction.stop = true;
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

  // 여백 자동 맞춤: 바로 전체에 적용한다 (되돌리기는 크롭 초기화)
  $("#autoCrop").addEventListener("click", () => {
    const crop = autoCropFor(state.frames.filter((f) => f.selected));
    if (!crop) return;
    state.pendingCrop = crop;
    state.appliedCrop = Object.values(crop).some((v) => v > 0) ? { ...crop } : null;
    syncCropInputs();
    drawCropPreview();
    renderCropStatus();
    renderGrid();
  });

  // 진행 표시를 지운 악보 ↔ 원래 화면
  $("#cleanMarks").addEventListener("change", async (e) => {
    e.target.disabled = true;
    try {
      await swapCleaned();
      drawCropPreview();
      renderGrid();
    } finally {
      e.target.disabled = false;
    }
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
    const num = (id, fallback) => {
      const v = parseFloat($(id).value);
      return Number.isFinite(v) ? Math.max(0, v) : fallback; // 0 도 고른 값으로 인정
    };
    exportAutoPdf(num("#pdfMargin", 10), num("#pdfSpacing", 5));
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
