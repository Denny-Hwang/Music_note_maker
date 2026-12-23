// 실행: node --test
const test = require("node:test");
const assert = require("node:assert");
const { compose } = require("../docs/clean.js");

const W = 640;
const H = 360;
const WHITE = [255, 255, 255];
const BLACK = [0, 0, 0];

// 흰 종이에 오선 네 줄과 음표가 있는 화면. mark(set) 로 진행 표시를 얹는다
function frame(mark, { dark = false } = {}) {
  const px = new Uint8ClampedArray(W * H * 4).fill(255);
  const set = (x, y, f) => {
    const i = (y * W + x) * 4;
    const v = f([px[i], px[i + 1], px[i + 2]]);
    for (let c = 0; c < 3; c++) px[i + c] = v[c];
  };
  const rect = (x, y, w, h, f) => {
    for (let j = y; j < y + h; j++) for (let i = x; i < x + w; i++) set(i, j, f);
  };
  for (let s = 0; s < 4; s++) {
    for (let k = 0; k < 5; k++) rect(20, 30 + s * 80 + k * 7, 600, 1, () => BLACK);
    for (let n = 0; n < 14; n++) rect(40 + n * 42, 30 + s * 80 + ((n * 5) % 24), 8, 6, () => BLACK);
  }
  if (mark) mark(rect);
  if (dark) for (let i = 0; i < px.length; i += 4) for (let c = 0; c < 3; c++) px[i + c] = 255 - px[i + c];
  return px;
}

const over = (color, a) => (v) => v.map((q, c) => Math.round(q * (1 - a) + color[c] * a));
const box = (n, paint) => (rect) => rect(20 + n * 85, 20, 85, 320, paint);
const worst = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);

test("지나가는 형광 칸을 지우고 음표는 그대로 둔다", () => {
  const paint = over([255, 220, 0], 0.4);
  const { data, changed } = compose([0, 2, 4, 6].map((n) => frame(box(n, paint))), W, H, false);
  assert.ok(changed > 0.05);
  assert.ok(worst(data, frame()) <= 4);
});

test("회색 칸과 파란 칸도 지운다", () => {
  for (const color of [[120, 120, 120], [60, 130, 255]]) {
    const { data } = compose([0, 2, 4, 6].map((n) => frame(box(n, over(color, 0.35)))), W, H, false);
    assert.ok(worst(data, frame()) <= 4, String(color));
  }
});

test("한 곳에 오래 머문 표시도 비어 있던 화면이 한 번 있으면 지운다", () => {
  const paint = over([255, 220, 0], 0.4);
  const { data } = compose([3, 3, 3, 3, 3, 0].map((n) => frame(box(n, paint))), W, H, false);
  assert.ok(worst(data, frame()) <= 4);
});

test("가는 검은 막대를 지운다", () => {
  const { data } = compose([50, 210, 370, 530].map((x) => frame((rect) => rect(x, 20, 3, 320, () => BLACK))), W, H, false);
  assert.ok(worst(data, frame()) === 0);
});

test("어두운 배경의 악보에서도 지운다", () => {
  const paint = over([255, 220, 0], 0.4);
  const { data } = compose([0, 2, 4, 6].map((n) => frame(box(n, paint), { dark: true })), W, H, true);
  assert.ok(worst(data, frame(null, { dark: true })) <= 4);
});

test("표시가 없으면 대표 화면을 그대로 돌려준다", () => {
  const { data, changed } = compose([frame(), frame(), frame()], W, H, false);
  assert.equal(changed, 0);
  assert.equal(worst(data, frame()), 0);
});

test("원래 색이 있는 부분은 건드리지 않는다", () => {
  const logo = (rect) => rect(560, 4, 60, 14, () => [200, 40, 40]);
  const paint = over([255, 220, 0], 0.4);
  const shots = [0, 2, 4, 6].map((n) => frame((rect) => { logo(rect); box(n, paint)(rect); }));
  assert.ok(worst(compose(shots, W, H, false).data, frame(logo)) <= 4);
});
