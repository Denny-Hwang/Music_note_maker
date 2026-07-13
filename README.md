# 🎵 YouTube 합창 악보 추출기

YouTube 합창 악보 영상에서 악보 프레임만 자동 추출하고, 중복 제거 후 인터랙티브 크롭과 A4 PDF/PNG 내보내기를 지원하는 Streamlit 웹앱입니다.

## 주요 기능

- **자동 프레임 추출**: YouTube URL 입력만으로 영상에서 악보 프레임을 자동 감지
- **중복 제거**: Perceptual Hash 기반으로 유사한 프레임 자동 제거
- **인터랙티브 크롭**: 전체/개별 크롭 설정으로 원하는 영역만 추출
- **다양한 내보내기**: PNG ZIP, A4 자동 배치 PDF, 개별 PDF

## 설치 및 실행

```bash
# 의존성 설치
pip install -r requirements.txt

# 실행
streamlit run app.py
```

## 기술 스택

| 기술 | 용도 |
|------|------|
| Python 3.10+ | 런타임 |
| Streamlit | 웹 UI |
| yt-dlp | YouTube 영상 다운로드 |
| OpenCV | 프레임 추출 및 악보 감지 |
| imagehash | 중복 프레임 제거 (Perceptual Hash) |
| Pillow | 이미지 크롭 및 프리뷰 |
| fpdf2 | PDF 생성 |

## 사용법

1. 입력 방식을 선택합니다
   - **YouTube 링크**: URL을 붙여넣으면 영상을 자동 다운로드 후 추출합니다 (다운로드 최대 해상도 선택 가능)
   - **파일 업로드**: 영상 파일을 직접 업로드합니다
2. 프레임 추출 간격, 밝기 임계값, 중복 제거 임계값을 조절합니다
3. **악보 추출 시작** 버튼을 클릭합니다
4. 추출된 프레임에서 원하는 프레임을 선택합니다
5. 크롭 설정으로 불필요한 영역을 제거합니다
6. PNG ZIP 또는 PDF로 내보냅니다

### YouTube "봇 확인(Sign in to confirm you're not a bot)" 차단 해결

클라우드 서버(예: Streamlit Cloud)나 일부 IP에서는 YouTube가 봇 확인으로 다운로드를 차단합니다. 앱은 자동으로 여러 `player_client`(tv/ios/android 등)로 재시도하며, 그래도 막히면 아래 방법으로 해결합니다.

1. **cookies.txt 업로드 (가장 확실)**
   - 브라우저 확장앱 *Get cookies.txt LOCALLY* 등으로 로그인된 상태의 유튜브 쿠키를 내보냅니다.
   - 사이드바 **🔑 봇 확인 차단 해결 → cookies.txt 업로드** 에 넣습니다.
2. **브라우저 쿠키 자동 사용 (로컬 실행 시)**
   - 앱을 내 PC에서 실행할 때 `chrome`/`firefox` 등을 선택하면 로그인 쿠키를 자동으로 사용합니다.
3. **외부 다운로더 + 파일 업로드**
   - 차단 안내에 표시되는 링크로 영상을 직접 받은 뒤, **파일 업로드** 방식으로 올립니다.

> 쿠키는 본인 계정 인증용으로만 쓰이며 로컬 임시 파일로만 처리됩니다. 공용/타인 계정 쿠키 사용은 권장하지 않습니다.

### ytdown.to 수준으로 안정 운영하기 (서비스 배포용)

ytdown.to 같은 사이트가 잘 되는 이유는 **자체 IP 풀 + 토큰 발급 인프라**를 운영하기 때문입니다. 같은 수준을 원하면 아래를 순서대로 적용하세요.

1. **Residential 프록시 (가장 효과 큼, 권장)**
   - 데이터센터 IP가 차단의 근본 원인이므로, residential/mobile 프록시를 쓰면 쿠키 없이도 안정적으로 동작합니다.
   - Webshare, IPRoyal, Decodo 등에서 월 $3~10 수준으로 시작 가능.
   - 설정: `.streamlit/secrets.toml` 에 아래 한 줄 추가 (또는 환경변수 `YTDLP_PROXY`)
     ```toml
     YTDLP_PROXY = "http://user:pass@host:port"
     ```
2. **PO 토큰 프로바이더 (bgutil) — 무료, 서버에 Node.js 필요**
   - yt-dlp 플러그인 [bgutil-ytdlp-pot-provider](https://github.com/Brainicism/bgutil-ytdlp-pot-provider)를 설치하고 프로바이더(Docker 또는 Node 스크립트)를 함께 띄우면 yt-dlp가 자동으로 PO 토큰을 발급받아 봇 확인을 통과합니다.
   - `pip install bgutil-ytdlp-pot-provider` + 프로바이더 서버 실행 (`docker run -d -p 4416:4416 brainicism/bgutil-ytdlp-pot-provider`)
   - 설치돼 있으면 앱 코드 수정 없이 자동 적용됩니다.
3. **앱 내장 자동 재시도 (기본 제공)**
   - 여러 player_client(web_embedded/tv/ios/android/mweb) 순차 재시도
   - `missing_pot` 포맷 허용 폴백 (PO 토큰 없이 숨겨진 포맷 사용)
4. **쿠키 (개인용 백업 수단)** — 위의 사이드바 쿠키 옵션

> 참고: `This video is DRM protected` 오류가 일반 영상에서 나오는 경우는 대부분 tv 클라이언트의 오탐이며, 앱이 자동으로 다른 클라이언트로 재시도합니다. 진짜 DRM 콘텐츠(영화/렌탈)는 어떤 방법으로도 다운로드할 수 없습니다.

## 저작권 안내

> **이 도구를 사용하여 추출한 악보의 저작권에 대한 모든 책임은 사용자에게 있습니다.**

- 대부분의 악보는 작곡가, 편곡자, 출판사에 저작권이 있습니다.
- 저작권이 있는 악보를 무단으로 복제, 배포, 공유하는 행위는 **저작권법 위반**에 해당할 수 있습니다.
- 이 도구는 개인 연습 및 학습 목적으로만 사용하시기 바랍니다.
- 악보의 상업적 이용, 재배포, 온라인 공유는 반드시 저작권자의 허가를 받은 후 진행해주세요.
- 본 프로젝트 개발자는 사용자의 저작권 침해 행위에 대해 어떠한 법적 책임도 지지 않습니다.

## 악보 감지 원리

1. **밝기 분석**: 프레임 내 밝은 영역(>200) 비율 확인
2. **수평선 감지**: OpenCV morphological operation으로 오선(staff line) 패턴 검출
   - `adaptiveThreshold` → 수평 커널로 `MORPH_OPEN` → 수평선 행 카운트
   - 3개 이상의 distinct 수평선 감지 시 악보로 판단
