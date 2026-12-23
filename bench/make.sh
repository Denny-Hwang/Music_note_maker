#!/bin/bash
# 저작권 없는 무작위 악보로 시험 영상을 만든다 (pages/, vids/)
set -e
cd "$(dirname "$0")"; mkdir -p pages vids
for a in "1 piano 56" "2 piano 56" "4 satb 56" "6 satb 56"; do python3 gen_pages.py $a & done; wait
n=0
for k in cut fade fadewhite slide highlight playhead short dark cream dim border repeat scroll low hd; do
  for s in piano1 piano2 satb4 satb6; do n=$((n+1)); echo $k $s $n; done
done | xargs -P4 -L1 python3 gen_vid.py
