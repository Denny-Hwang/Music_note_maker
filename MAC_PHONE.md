# 폰에서 링크로 추출하기: 맥 설치 순서

맥에서 도우미가 늘 돌면서 영상을 받고, 폰은 Tailscale 로만 열리는 주소에서 추출합니다. 추출은 폰 브라우저가 합니다.

사람이 읽어도, 맥에서 도는 Claude Code 가 따라 해도 되게 적었습니다. **(직접)** 은 계정 주인이 직접 해야 하는 단계입니다.

## 준비물

| 무엇 | 확인 | 없으면 |
|------|------|--------|
| Python 3.10 이상 | `python3 --version` (macOS 기본은 3.9 일 수 있음) | `brew install python` |
| deno 2.3 이상 또는 node 22 이상 | `deno --version` / `node --version` | `brew install deno` |
| 맥과 폰의 Tailscale, 같은 계정 | `tailscale status` | **(직접)** 설치하고 로그인 |

## 설치

1. 홈 폴더 바로 아래에 받습니다. 데스크탑·문서·다운로드 폴더는 macOS 가 자동 실행을 막습니다.

   ```bash
   git clone https://github.com/Denny-Hwang/Music_note_maker.git ~/music_note_maker
   cd ~/music_note_maker
   ```

2. 무엇이 바뀌는지 먼저 봅니다. 아무것도 바꾸지 않습니다.

   ```bash
   python3 mac_setup.py install --dry-run
   ```

   로그인 이름이 본인인지, 주소의 포트(기본 8444)가 다른 용도와 겹치지 않는지 확인합니다. 겹치면 `--https-port` 나 `--port` 로 바꿉니다.

3. 설치합니다.

   ```bash
   python3 mac_setup.py install
   ```

   - `~/Library/LaunchAgents/com.music-note-maker.helper.plist` 를 만들어 로그인할 때마다 도우미를 켭니다. 관리자 권한은 쓰지 않습니다.
   - `tailscale serve` 로 `https://<맥 이름>.ts.net:8444` 를 도우미에 잇습니다. 인터넷에 공개하는 `funnel` 은 쓰지 않습니다.
   - **(직접)** 이 tailnet 에서 HTTPS 를 처음 쓰면 켜라는 링크가 나옵니다. 계정 주인이 열어서 켜야 합니다. 켜면 맥 이름이 공개 인증서 기록에 남습니다.

4. 확인합니다.

   ```bash
   python3 mac_setup.py status
   ```

## 폰에서

1. **(직접)** Tailscale 을 켭니다.
2. **(직접)** 설치가 알려 준 주소를 크롬에서 열고, 메뉴에서 **홈 화면에 추가 → 설치**를 누릅니다.
3. 유튜브 앱에서 **공유 → 악보추출기**를 고르거나, 링크를 붙여 넣고 **악보 추출 시작**을 누릅니다.

[웹앱](https://score-extractor.sungjoo420.workers.dev/)에서도 **내 도우미 주소**에 한 번 적어 두면 단추 하나로 넘어갑니다.

## 알아 둘 것

- 맥이 꺼지거나 잠들거나 로그아웃되어 있으면 폰에서 열리지 않습니다. `status` 가 잠자기 설정을 알려 줍니다. **(직접)** 시스템 설정에서 자동 잠자기를 끄면 됩니다.
- 하루에 한 번 쉬는 틈에 다시 켜지면서 yt-dlp 를 갱신합니다.
- 앱을 새 버전으로 바꾸기: `git pull && python3 mac_setup.py install` (저장소가 비공개면 맥에 GitHub 로그인이 필요합니다)
- 되돌리기: `python3 mac_setup.py uninstall`. 다른 용도의 Tailscale 주소는 건드리지 않습니다.
- 기록: `~/Library/Logs/music-note-helper.log`
- YouTube 약관은 YouTube 와 권리자의 허락, 또는 법이 허용하는 경우가 아니면 내려받기를 금합니다.
