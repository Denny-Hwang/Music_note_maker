// 실행: node --test
const test = require("node:test");
const assert = require("node:assert");
const { analyze, similarity, coveredBy } = require("../docs/detect.js");

const W = 960;
const H = 540;

function page({ bg = 255, ink = 0, border = null } = {}) {
  const px = new Uint8ClampedArray(W * H).fill(border ? 80 : bg);
  const box = border || [0, 0, W, H];
  const rect = (x, y, w, h, v) => {
    for (let j = y; j < y + h; j++) for (let i = x; i < x + w; i++) px[j * W + i] = v;
  };
  if (border) rect(box[0], box[1], box[2] - box[0], box[3] - box[1], bg);
  return {
    px,
    rect,
    staff(x, y, w, gap = 7) {
      for (let k = 0; k < 5; k++) rect(x, y + k * gap, w, 1, ink);
    },
    // 음표 대신 작은 네모. seed 가 다르면 자리도 다르다
    notes(x, y, w, seed) {
      let s = seed;
      for (let i = 0; i < 12; i++) {
        s = (s * 7919 + 13) % 104729;
        rect(x + 20 + Math.floor((i * (w - 40)) / 12) + (s % 12), y + (s % 28), 8, 6, ink);
      }
    },
  };
}

function song(seed, opt) {
  const p = page(opt);
  for (let k = 0; k < 4; k++) {
    p.staff(60, 60 + k * 110, 840);
    p.notes(60, 60 + k * 110, 840, seed + k);
  }
  return p;
}

test("흰 악보, 어두운 악보, 회색 종이를 모두 악보로 본다", () => {
  assert.ok(analyze(song(1).px, W, H, 0.2).isScore);
  const dark = analyze(song(1, { bg: 0, ink: 255 }).px, W, H, 0.2);
  assert.ok(dark.isScore && dark.dark);
  assert.ok(analyze(song(1, { bg: 190 }).px, W, H, 0.2).isScore);
});

test("한 마디만 남은 마지막 페이지도 악보로 본다", () => {
  const p = page();
  for (let k = 0; k < 4; k++) p.staff(60, 60 + k * 110, 120);
  assert.ok(analyze(p.px, W, H, 0.2).isScore);
});

test("글자만 있는 화면, 줄이 있어도 다섯 줄이 아닌 화면은 악보가 아니다", () => {
  const title = page();
  for (let i = 0; i < 6; i++) title.rect(200 + i * 80, 240, 50, 50, 0);
  assert.ok(!analyze(title.px, W, H, 0.2).isScore);
  const table = page();
  for (const y of [50, 130, 210, 290, 370, 450]) table.rect(60, y, 840, 2, 0);
  assert.ok(!analyze(table.px, W, H, 0.2).isScore);
});

test("종이가 작게 나오는 화면은 설정한 비율로 거른다", () => {
  const p = page({ border: [300, 100, 700, 300] });
  p.staff(320, 150, 360);
  assert.ok(analyze(p.px, W, H, 0.1).isScore);
  assert.ok(!analyze(p.px, W, H, 0.4).isScore);
});

test("다른 페이지는 다르게, 진행 표시만 움직인 페이지는 같게 본다", () => {
  const a = analyze(song(1).px, W, H, 0.2);
  const b = analyze(song(50).px, W, H, 0.2);
  assert.ok(similarity(a.sig, b.sig, W) < 0.5);
  const bar = song(1);
  bar.rect(400, 30, 4, 440, 90);
  assert.ok(similarity(a.sig, analyze(bar.px, W, H, 0.2).sig, W) > 0.9);
});

test("음표는 같고 가사만 다른 절은 다른 페이지로 본다", () => {
  const verse = (seed) => {
    const p = song(1);
    for (let k = 0; k < 4; k++) p.notes(60, 105 + k * 110, 840, seed + k);
    return analyze(p.px, W, H, 0.2).sig;
  };
  assert.ok(similarity(verse(300), verse(700), W) < 0.9);
});

test("앞뒤 페이지가 겹친 화면은 잉크가 앞뒤 페이지에 모두 들어 있다", () => {
  const a = song(1);
  const b = song(50);
  const mix = page();
  for (let i = 0; i < mix.px.length; i++) mix.px[i] = (a.px[i] + b.px[i]) / 2;
  const [sa, sb, sm] = [a, b, mix].map((p) => analyze(p.px, W, H, 0.2).sig);
  assert.ok(coveredBy(sm, sa, sb) > 0.9);
  assert.ok(coveredBy(sa, sb, null) < 0.5);
});

test("여백 자동 맞춤 영역은 악보를 모두 담고 여백은 뺀다", () => {
  const c = analyze(song(1).px, W, H, 0.2).content;
  assert.ok(c.left > 0.05 && c.left < 0.07);
  assert.ok(c.right > 0.92 && c.right < 0.95);
  assert.ok(c.top > 0.08 && c.top < 0.12);
});

test("세로 악보 한 쪽이 작게 나와 오선이 붙어 보여도 악보로 본다", () => {
  const p = page();
  for (let k = 0; k < 24; k++) for (let l = 0; l < 5; l++) p.rect(300, 12 + k * 22 + Math.floor(l * 2), 360, 1, 110);
  assert.ok(analyze(p.px, W, H, 0.2).isScore);
});
