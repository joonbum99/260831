# Database — 검출 이미지의 Supabase 저장

`Backend/inference`가 violation(위반)으로 판정한 이벤트에 대해서만 호출되는 `cloud`
서비스다. 이미지와 detection 메타데이터를 Supabase Storage/DB에 영구 보관한다.
정상(위반 없음) 이미지는 이 서비스로 전달되지 않는다.

## 폴더 구조

```
Database/
├─ cloud/                    # violation 발생 시 Supabase Storage/DB 업로드 (내부 전용: 8002)
├─ create_violations.sql     # Supabase 테이블 생성 SQL
└─ tests/                    # Mock 기반 단위 테스트 (실제 Supabase 없이 동작)
```

## STEP 1. Supabase 프로젝트 설정

1. https://supabase.com 에서 프로젝트 생성
2. 프로젝트 설정 → API 메뉴에서 아래 두 값을 확인
   - `Project URL` → 저장소 루트 `.env`의 `SUPABASE_URL`
   - `service_role` key → `.env`의 `SUPABASE_SERVICE_ROLE_KEY` (절대 외부 공개 금지)

## STEP 2. Supabase Storage bucket 생성

Supabase 대시보드 → Storage → New bucket

- 이름: `violations` (`.env`의 `SUPABASE_BUCKET`과 동일해야 함)
- **반드시 Public으로 생성한다.** 이 서비스가 만드는 `image_url`을 웹의
  `ViolationHistory.js`가 서명(signed URL) 없이 `<img src>`에 그대로 사용하기 때문이다.

## STEP 3. `create_violations.sql` 실행

Supabase 대시보드 → SQL Editor → New query 에 `Database/create_violations.sql` 내용을
붙여넣고 실행한다. `violations` 테이블에 `device_id`, `violation_types`, `max_confidence`,
`detections`(jsonb), `image_path`, `model_name/version` 컬럼이 생성된다.

## 저장 위치

- Storage: `<bucket>/YYYY/MM/DD/<UUID>.jpg` (violation 이미지, bbox 표시됨)
- DB: `violations` 테이블

웹의 위반 이력은 브라우저 메모리에만 있고(새로고침하면 사라짐), Supabase는 화면과
무관하게 별도로 유지되는 감사/보관용 저장소다.

## 환경변수 (`.env`, 저장소 루트)

| 변수 | 설명 |
|---|---|
| `SUPABASE_URL` | STEP 1에서 확인한 Project URL |
| `SUPABASE_SERVICE_ROLE_KEY` | STEP 1에서 확인한 service_role key |
| `SUPABASE_BUCKET` | 기본 `violations` — 반드시 Public |
| `SUPABASE_TABLE` | 기본 `violations` |
| `MODEL_NAME`, `MODEL_VERSION` | DB 기록용 메타데이터 |

## 로컬 개발 / 테스트 (Docker 없이)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install fastapi uvicorn python-multipart supabase pytest

pytest Database/tests -v
```

실제 Supabase key 없이도 Mock 기반 테스트는 모두 통과해야 한다.

## Docker Compose

`Database/cloud`는 저장소 루트의 `docker-compose.yml`에 포함된 `cloud` 서비스로 실행된다
(단독 실행용 compose 파일은 없음). 실행 방법은 저장소 루트 `README.md`와
`Backend/README.md` STEP 5 참고.
