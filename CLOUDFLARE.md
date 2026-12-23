# 웹앱을 Cloudflare에서 열기

웹앱(`docs/`)의 주소는 https://score-extractor.sungjoo420.workers.dev/ 입니다. `main`에 푸시하면 테스트를 돌리고, 통과하면 이 주소에 올라갑니다.

GitHub Pages의 옛 주소(https://denny-hwang.github.io/Music_note_maker/)도 저장소가 공개인 동안 같은 내용으로 열립니다.

## Cloudflare 연결 (한 번만)

1. Cloudflare 대시보드 > **Workers & Pages** > **Create application** > **GitHub**에서 이 저장소를 고릅니다. 목록에 없으면 GitHub의 Cloudflare 앱 설정에서 이 저장소를 추가합니다.
2. 이렇게 적고 배포합니다.

   | 칸 | 값 |
   |---|---|
   | 이름 | `score-extractor` (`wrangler.jsonc`의 `name`과 같아야 함) |
   | 브랜치 | `main` |
   | Build command | `node --test` |
   | Deploy command | `npx --yes wrangler@4 deploy` |

비밀값은 필요 없습니다. 손으로 올릴 때는 Cloudflare에 로그인된 컴퓨터에서 `npx wrangler@4 deploy`를 실행합니다.

## 저장소를 비공개로 바꾸면

- 새 주소는 그대로 열립니다. **무료 플랜에서는 옛 github.io 주소가 바로 닫힙니다.** 단원들에게 새 주소를 먼저 알립니다.
- 도우미를 내려받는 저장소 링크(웹앱 안내, README)는 저장소 권한이 있는 사람만 열 수 있습니다.
- 맥에 설치한 도우미는 계속 돌지만, 새 버전을 받는 `git pull`에는 GitHub 로그인이 필요합니다. 비공개로 바꾼 뒤 맥에서 아래를 실행해 이름과 비밀번호를 묻지 않고 한 줄이 나오면 됩니다. 공개인 동안에는 로그인이 없어도 되므로 미리 확인할 수 없습니다.

  ```bash
  cd ~/music_note_maker && git ls-remote origin main
  ```

- 비공개 저장소의 GitHub Actions(`test.yml`)는 계정의 사용량과 결제 상태에 걸립니다. 배포는 Cloudflare가 따로 하므로 멈추지 않습니다.
