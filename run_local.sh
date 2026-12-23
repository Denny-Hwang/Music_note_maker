#!/usr/bin/env bash
# 합창 악보 추출기 - 로컬 도우미 실행 (macOS / Linux)
# 최초 1회 가상환경을 만들고, 실행할 때마다 yt-dlp 를 최신으로 유지합니다.
set -e
cd "$(dirname "$0")"

# yt-dlp 는 Python 3.10 이상이 필요한데 macOS 기본 python3 는 3.9 일 수 있다
PY=""
for c in "${PYTHON:-}" python3 python3.14 python3.13 python3.12 python3.11 python3.10 python; do
  [ -n "$c" ] && command -v "$c" >/dev/null 2>&1 || continue
  if "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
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
