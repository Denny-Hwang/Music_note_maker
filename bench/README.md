# 추출 정확도 측정

저작권 없는 무작위 합창 악보로 영상을 만들고, 실제 `docs/app.js` 를 그대로 돌려 빠진 페이지와 중복을 센다.
브라우저의 영상 탐색만 ffmpeg 로 바꾼 것이라, 브라우저별 차이는 실제 페이지에서 따로 확인해야 한다.

```bash
pip install verovio pillow numpy
npm install --no-save @napi-rs/canvas @resvg/resvg-js
./make.sh            # 시험 영상 만들기 (ffmpeg, 한글 글꼴 WenQuanYi Zen Hei 필요)
./run.sh ../docs     # 측정
```

- `missing` 빠진 페이지, `dup` 같은 페이지가 더 나온 수, `blend` 넘어가는 중에 찍힌 화면, `junk` 악보가 아닌 화면
- `scroll` 은 페이지 경계가 없어 `out` 만 본다
