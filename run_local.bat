@echo off
rem 합창 악보 추출기 - 로컬 도우미 실행 (Windows)
rem 최초 1회 가상환경을 만들고, 실행할 때마다 yt-dlp 를 최신으로 유지합니다.
chcp 65001 >nul
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo Python 3.10 이상이 필요합니다: https://www.python.org/downloads/
  pause
  exit /b 1
)

if not exist .venv-local (
  echo 처음 실행: 가상환경을 준비합니다...
  python -m venv .venv-local
)

echo yt-dlp 최신 버전을 확인합니다...
.venv-local\Scripts\python -m pip install --quiet --upgrade -r requirements-local.txt
if errorlevel 1 echo (업데이트 확인 실패 - 설치된 버전으로 계속합니다)

.venv-local\Scripts\python local_server.py %*
pause
