# 🎵 YouTube 합창 악보 추출기

악보 영상에서 악보 프레임만 자동 추출하고, 중복 제거 후 인터랙티브 크롭과 A4 PDF/PNG 내보내기를 지원합니다.

두 가지 버전을 제공합니다:

| 버전 | 실행 | 특징 |
|------|------|------|
| **정적 웹앱** (`docs/`) | GitHub Pages / 브라우저 | 서버 불필요, 모든 처리가 브라우저 안에서. 영상 업로드 방식 |
| **Streamlit 앱** (`app.py`) | `streamlit run app.py` | Python 서버 기반. YouTube 링크 자동 다운로드(yt-dlp) 지원 |

> 두 버전은 동일한 악보 추출 로직(밝기 + 오선 감지 → perceptual hash 중복 제거 → 크롭 → PDF/PNG)을 공유합니다.

## 🌐 정적 웹 버전 (GitHub Pages)

`docs/` 폴더에 있는 순수 HTML/JS 단일 페이지 앱입니다. **빌드 도구·서버·설치가 전혀 필요 없습니다.** 영상 디코딩·프레임 추출·악보 감지·중복 제거·크롭·PDF/PNG 생성까지 모두 브라우저 안에서 이루어지며, 어떤 데이터도 서버로 전송되지 않습니다.

**로컬 미리보기**

```bash
# docs 폴더를 아무 정적 서버로 열면 됩니다
npx http-server docs -p 8080
# 또는
python3 -m http.server 8080 -d docs
```

**GitHub Pages 배포**

1. 저장소 **Settings → Pages** 이동
2. **Source**를 `Deploy from a branch`로 설정
3. Branch를 `main`, 폴더를 **`/docs`**로 지정 후 저장
4. 잠시 후 `https://<사용자>.github.io/<저장소>/` 에서 접속

> **YouTube 링크에 대해**: 브라우저만으로는 유튜브 영상을 직접 받을 수 없습니다(CORS·봇 차단). 정적 웹 버전은 사이드바의 안내에 따라 외부 다운로더(ytdown.to)로 영상을 받은 뒤 **파일 업로드**로 올리는 흐름을 사용합니다. YouTube 자동 다운로드가 필요하면 아래 Streamlit 버전을 이용하세요.

사용된 클라이언트 라이브러리(JSZip, jsPDF)는 `docs/vendor/`에 로컬 번들로 포함되어 있어 오프라인·CSP 환경에서도 안전하게 동작합니다.

## 🖥️ Streamlit 버전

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

### YouTube 다운로드가 실패할 때

클라우드 서버(예: Streamlit Cloud)나 일부 IP에서는 YouTube가 봇 확인/DRM 등으로 다운로드를 차단합니다. 앱은 자동으로 여러 `player_client`(web_embedded/tv/ios/android/mweb)와 `missing_pot` 포맷으로 재시도하며, 그래도 막히면:

- **ytdown.to에서 직접 받아 파일 업로드** — 사이드바(및 오류 메시지)에 표시되는 `ytdown.to` 링크로 영상을 받은 뒤, **파일 업로드** 방식으로 올려 추출합니다.

### (선택) 프록시로 서비스 안정화

서비스로 운영하며 링크 다운로드 성공률을 높이고 싶다면, residential 프록시를 설정하면 서버 IP 차단이 근본적으로 해결됩니다. UI에는 노출되지 않으며 `.streamlit/secrets.toml`(또는 환경변수 `YTDLP_PROXY`)에 설정하면 자동 적용됩니다.

```toml
YTDLP_PROXY = "http://user:pass@host:port"
```

> Webshare, IPRoyal 등에서 월 $3~10 수준으로 시작 가능. 진짜 DRM 콘텐츠(영화/렌탈)는 어떤 방법으로도 다운로드할 수 없습니다.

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
