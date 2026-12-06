#!/usr/bin/env bash
# 합창 악보 추출기 - 로컬 도우미 실행 (macOS / Linux)
# 최초 1회 가상환경을 만들고, 실행할 때마다 yt-dlp 를 최신으로 유지합니다.
set -e
cd "$(dirname "$0")"

PY=python3
command -v "$PY" >/dev/null 2>&1 || PY=python
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "Python 3.10 이상이 필요합니다: https://www.python.org/downloads/"
  exit 1
fi

if [ ! -d .venv-local ]; then
  echo "처음 실행: 가상환경을 준비합니다..."
  "$PY" -m venv .venv-local
fi

echo "yt-dlp 최신 버전을 확인합니다..."
.venv-local/bin/python -m pip install --quiet --upgrade -r requirements-local.txt \
  || echo "(업데이트 확인 실패 - 설치된 버전으로 계속합니다)"

exec .venv-local/bin/python local_server.py "$@"
