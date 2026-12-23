#!/bin/bash
# 사용법: ./run.sh <docs 폴더> [영상 glob]   예) ./run.sh ../docs "vids/cut-*"
cd "$(dirname "$0")"
ls ${2:-vids/*.mp4} | grep mp4$ | xargs -P4 -n5 node run.js "$1" '{}' > result.jsonl
python3 - <<'P'
import json,collections
d=collections.defaultdict(list)
for l in open("result.jsonl"): r=json.loads(l); d[r["kind"]].append(r)
F=("pages","missing","dup","blend","junk","out")
print(f"{'kind':10}",*(f"{f:>7}" for f in F))
for k,v in sorted(d.items()): print(f"{k:10}",*(f"{sum(x.get(f,0) for x in v):7}" for f in F))
P
