#!/usr/bin/env python3
"""
폰에서 링크로 추출하기 - 맥에 도우미를 늘 켜 두기

    python3 mac_setup.py install      # 설치하고 폰에서 열 주소를 알려준다
    python3 mac_setup.py status       # 지금 상태
    python3 mac_setup.py uninstall    # 되돌리기 (받은 프로그램과 이 폴더는 남는다)

하는 일
  1. 로그인하면 도우미(local_server.py)가 켜지게 launchd 에 등록한다. 관리자 권한은 쓰지 않는다.
  2. Tailscale Serve 로 내 기기에서만 열리는 https 주소를 도우미에 잇는다. 인터넷에는 공개하지 않는다
     (Funnel 을 쓰지 않으며, 도우미도 내 Tailscale 로그인이 아닌 요청은 거절한다).

macOS 기본 python3(3.9)로도 돌아가도록 표준 라이브러리만 쓴다.
"""

import argparse
import json
import os
import plistlib
import shutil
import subprocess
import sys
import time
import urllib.request

LABEL = "com.music-note-maker.helper"
ROOT = os.path.dirname(os.path.abspath(__file__))
PLIST = os.path.expanduser(f"~/Library/LaunchAgents/{LABEL}.plist")
LOG = os.path.expanduser("~/Library/Logs/music-note-helper.log")
BIN_DIRS = ["/opt/homebrew/bin", "/usr/local/bin", os.path.expanduser("~/.deno/bin"), "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
SEARCH = os.pathsep.join([os.environ.get("PATH", ""), *BIN_DIRS])
TAILSCALE_APP = "/Applications/Tailscale.app/Contents/MacOS/Tailscale"


class Stop(Exception):
    pass


def run(cmd, check=True):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if check and p.returncode:
        raise Stop(f"실패: {' '.join(cmd)}\n{(p.stderr or p.stdout).strip()}")
    return p


def find_python():
    for name in ["python3", "python3.14", "python3.13", "python3.12", "python3.11", "python3.10"]:
        for d in SEARCH.split(os.pathsep):
            path = os.path.join(d, name)
            if not os.access(path, os.X_OK):
                continue
            if run([path, "-c", "import sys; sys.exit(sys.version_info < (3, 10))"], check=False).returncode == 0:
                return path
    raise Stop("Python 3.10 이상이 없습니다. `brew install python` 뒤에 다시 실행해주세요.")


def find_js():
    """yt-dlp 가 YouTube 를 풀 때 쓰는 실행기. deno 2.3 이상 또는 node 22 이상."""
    for name, need in (("deno", (2, 3)), ("node", (22, 0))):
        path = shutil.which(name, path=SEARCH)
        if not path:
            continue
        out = run([path, "--version"], check=False).stdout.strip().split("\n")[0]
        digits = out.replace("deno", "").strip().lstrip("v").split(" ")[0].split(".")
        try:
            if tuple(int(x) for x in digits[:2]) >= need:
                return path
        except ValueError:
            continue
    raise Stop("deno 2.3 이상이나 node 22 이상이 없습니다. `brew install deno` 뒤에 다시 실행해주세요.")


def find_tailscale():
    path = shutil.which("tailscale", path=SEARCH)
    if path:
        return path
    if os.access(TAILSCALE_APP, os.X_OK):
        return TAILSCALE_APP
    raise Stop("Tailscale 이 없습니다. 맥과 폰에 설치하고 같은 계정으로 로그인한 뒤 다시 실행해주세요.")


def tailscale_self(ts, user=None):
    """이 맥의 Tailscale 주소와 쓸 수 있는 로그인."""
    st = json.loads(run([ts, "status", "--json"]).stdout)
    if st.get("BackendState") != "Running":
        raise Stop("Tailscale 이 꺼져 있거나 로그인되어 있지 않습니다. 켜고 다시 실행해주세요.")
    me = st["Self"]
    login = user or (st.get("User") or {}).get(str(me.get("UserID")), {}).get("LoginName", "")
    if "@" not in login:  # 태그가 붙은 기기는 주인 로그인이 없다
        raise Stop("이 맥의 Tailscale 로그인 이름을 알 수 없습니다. --user 로 알려주세요.")
    return me["DNSName"].rstrip("."), login


def serve_target(ts, https_port):
    """https_port 에 이미 이어진 곳. 없으면 None, 여러 경로로 나뉘어 있으면 그 목록."""
    conf = json.loads(run([ts, "serve", "status", "--json"]).stdout or "{}") or {}
    for host, web in (conf.get("Web") or {}).items():
        if host.rsplit(":", 1)[-1] == str(https_port):
            targets = [h.get("Proxy", "?") for h in (web.get("Handlers") or {}).values()]
            return targets[0] if len(targets) == 1 else targets
    return "다른 용도" if str(https_port) in (conf.get("TCP") or {}) else None


def health(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=3) as r:
            info = json.load(r)
            return info if info.get("app") == "music-note-maker" else None
    except (OSError, ValueError):
        return None


def port_busy(port):
    import socket

    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def loaded():
    return run(["launchctl", "print", f"gui/{os.getuid()}/{LABEL}"], check=False).returncode == 0


def unload():
    if loaded():
        run(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], check=False)
        for _ in range(20):
            if not loaded():
                return
            time.sleep(0.5)


def plist_for(python, js, host, login, a):
    return {
        "Label": LABEL,
        "ProgramArguments": [
            "/bin/bash", os.path.join(ROOT, "run_local.sh"), "--no-browser",
            "--port", str(a.port),
            "--allow-host", f"{host}:{a.https_port}",
            "--allow-user", login,
            "--restart-hours", "24",
        ],
        "WorkingDirectory": ROOT,
        "EnvironmentVariables": {
            "PATH": os.pathsep.join(dict.fromkeys([os.path.dirname(js), *BIN_DIRS])),
            "PYTHON": python,
            "PYTHONUNBUFFERED": "1",
        },
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 30,
        "StandardOutPath": LOG,
        "StandardErrorPath": LOG,
    }


def install(a):
    protected = [os.path.expanduser(f"~/{d}") for d in ("Desktop", "Documents", "Downloads")]
    if any(ROOT.startswith(p + os.sep) for p in protected):
        raise Stop("데스크탑·문서·다운로드 폴더에서는 macOS 가 자동 실행을 막습니다. 홈 폴더 바로 아래로 옮겨주세요.")
    python, js, ts = find_python(), find_js(), find_tailscale()
    host, login = tailscale_self(ts, a.user)
    address = f"https://{host}:{a.https_port}/".replace(":443/", "/")
    local = f"http://127.0.0.1:{a.port}"

    used = serve_target(ts, a.https_port)
    if used and used != local:
        raise Stop(f"{a.https_port} 번 주소는 이미 쓰고 있습니다 ({used}). --https-port 로 다른 번호를 골라주세요.")
    if port_busy(a.port) and not loaded():
        raise Stop(f"이 맥의 {a.port} 포트를 다른 프로그램이 쓰고 있습니다. --port 로 다른 번호를 골라주세요.")

    data = plist_for(python, js, host, login, a)
    print(f"python: {python}\njs: {js}\ntailscale: {ts}\n로그인: {login}\n주소: {address}")
    if a.dry_run:
        print(f"\n[시험] {PLIST}\n{plistlib.dumps(data).decode()}\n[시험] tailscale serve --bg --https={a.https_port} {local}")
        return

    unload()
    for p in (PLIST, LOG):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(PLIST, "wb") as f:
        plistlib.dump(data, f)
    run(["launchctl", "bootstrap", f"gui/{os.getuid()}", PLIST])
    print("도우미를 켜는 중입니다. 처음에는 yt-dlp 를 받느라 1~2분 걸릴 수 있습니다...")
    for _ in range(a.wait):
        info = health(a.port)
        if info:
            break
        time.sleep(1)
    else:
        raise Stop(f"도우미가 켜지지 않았습니다. 기록을 확인해주세요: {LOG}")
    if not info.get("js"):
        raise Stop(f"도우미가 deno·node 를 찾지 못했습니다. 기록을 확인해주세요: {LOG}")

    # HTTPS 를 처음 쓰는 tailnet 이면 여기서 켜는 링크가 나온다. 그 링크는 계정 주인이 직접 눌러야 한다
    if subprocess.call([ts, "serve", "--bg", f"--https={a.https_port}", local]):
        raise Stop("Tailscale 주소를 잇지 못했습니다. 위 안내를 따른 뒤 다시 실행해주세요.")
    print(f"\n✅ 다 됐습니다. 폰에서 Tailscale 을 켜고 여세요: {address}")
    sleep_warning()


def sleep_warning():
    if not shutil.which("pmset", path=SEARCH):
        return
    for line in run(["pmset", "-g"], check=False).stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "sleep" and parts[1] != "0":
            print(f"⚠️ 이 맥은 {parts[1]}분 뒤 잠자기로 설정되어 있습니다. 잠들면 폰에서 열리지 않습니다.")


def status(a):
    info = health(a.port)
    print("도우미:", f"켜짐 (yt-dlp {info.get('ytdlp')}, js {'있음' if info.get('js') else '없음'})" if info else "꺼짐")
    print("로그인할 때 자동 실행:", "등록됨" if os.path.exists(PLIST) and loaded() else "등록 안 됨")
    ts = find_tailscale()
    used = serve_target(ts, a.https_port)
    host = json.loads(run([ts, "status", "--json"]).stdout)["Self"]["DNSName"].rstrip(".")
    print("폰 주소:", f"https://{host}:{a.https_port}/ → {used}" if used else "연결 안 됨")
    sleep_warning()


def uninstall(a):
    if os.path.exists(PLIST):
        with open(PLIST, "rb") as f:
            args = plistlib.load(f)["ProgramArguments"]
        a.port = int(args[args.index("--port") + 1])
        a.https_port = int(args[args.index("--allow-host") + 1].rsplit(":", 1)[-1])
    unload()
    if os.path.exists(PLIST):
        os.remove(PLIST)
    ts = find_tailscale()
    # 다른 용도로 쓰는 주소는 건드리지 않는다
    if serve_target(ts, a.https_port) == f"http://127.0.0.1:{a.port}":
        run([ts, "serve", f"--https={a.https_port}", "off"])
    print("도우미 자동 실행과 폰 주소를 껐습니다.")


def main():
    ap = argparse.ArgumentParser(description="폰에서 링크로 추출하기 - 맥 도우미 설치")
    ap.add_argument("command", choices=["install", "status", "uninstall"])
    ap.add_argument("--port", type=int, default=8765, help="맥 안에서만 쓰는 포트")
    ap.add_argument("--https-port", type=int, default=8444, help="폰에서 여는 주소의 포트")
    ap.add_argument("--user", help="쓸 수 있는 Tailscale 로그인 (기본: 이 맥에 로그인한 사람)")
    ap.add_argument("--dry-run", action="store_true", help="바꾸지 않고 할 일만 보여주기")
    ap.add_argument("--wait", type=int, default=240, help=argparse.SUPPRESS)
    a = ap.parse_args()
    try:
        {"install": install, "status": status, "uninstall": uninstall}[a.command](a)
    except Stop as e:
        print(f"❌ {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
