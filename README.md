# 프로젝트 개요 — 공사현장 안전 감지 시스템

ESP32 카메라 → 모델 영상검출 → Supabase 저장 → 웹 대시보드로 이어지는 4개 모듈로 구성된다.

```
esp32/       # ①카메라 인식 및 서버로 전달 (담당: ESP32)
Backend/     # ②모델 영상검출 (보호구/위험구역/가동설비접근/쓰러짐)
Database/    # ③검출된 이미지를 Supabase(DB+Storage)에 저장
web/         # ④실시간 영상, 알람 이력, 갤러리
```

## 전체 아키텍처

```
esp32/ (ESP32-S3)
   │ POST /api/v1/detect (multipart: image+device_id+timestamp+confidence)
   ▼
Backend/receiver  (:8000, 외부 노출) ── 즉시 ack 응답, 백그라운드로 전달
   ▼
Backend/inference (:8001, 내부 전용) ── ONNX Runtime YOLO 추론 +
   │                                    4대 안전 기능 판정(아래 참고)
   │ 판별마다                     │ violation일 때만
   ▼                              ▼
web/ (:4000)                Database/cloud (:8002, 내부 전용)
   │ Socket.IO 실시간 브로드캐스트      │ Supabase Storage + DB 업로드
   ▼                                    ▼
웹 대시보드 (새로고침 시 초기화)      Supabase (영구 보관)
```

`Backend/inference`가 YOLO 추론 한 번으로 판정하는 4대 기능 (`Backend/inference/app/Safety-Feature/`):

| 기능 | 모듈 | 방식 |
|---|---|---|
| 보호구(안전모/안전조끼) 미착용 | `PPE.py` | 미착용 class 직접 검출 |
| 위험구역 출입 | `Danger_zone.py` | 사람 bbox 발 위치가 등록된 폴리곤 안에 들어오는지 |
| 가동설비 접근 | `Operation.py` | 사람 bbox가 설비(machinery/vehicle) bbox 주변 마진과 겹치는지 |
| 쓰러짐 | `Collapse.py` | 사람 bbox 가로/세로 비율이 임계값 이상으로 연속 감지되는지 |

## 빠른 시작

1. `Backend/README.md` — 모델(best.pt→best.onnx) 준비, class 확인, 4대 기능별 환경변수 설정
2. `Database/README.md` — Supabase 프로젝트/버킷/테이블 준비
3. 저장소 루트에서 `.env.example`을 복사해 `.env` 생성 (모든 서비스가 공유)
   ```
   copy .env.example .env
   ```
4. 저장소 루트에서 Docker Compose 실행 (receiver/inference/cloud 3개 서비스)
   ```
   docker compose up -d --build
   ```
5. `web/` 대시보드 실행 (`web/README.md` 또는 루트 `SETUP.md` 참고)

## 로컬 테스트 (Docker 없이)

```
python -m venv .venv
.venv\Scripts\activate
pip install fastapi uvicorn httpx python-multipart opencv-python-headless numpy onnxruntime supabase pytest

pytest Backend/tests -v
pytest Database/tests -v
```

Supabase key와 실제 YOLO 모델이 없어도 Mock 기반 테스트는 모두 통과해야 한다.

## 계약 문서

- 저장소 전체 계약(ESP32/웹 담당 작성 원본): `INTEGRATION.md`, `SETUP.md`
- `Backend/`가 그 계약을 어떻게 구현했는지: `Backend/INTEGRATION.md`
- `Database/`가 그 계약을 어떻게 구현했는지: `Database/INTEGRATION.md`

## 트러블슈팅

| 증상 | 원인 / 해결 |
|---|---|
| inference 서비스가 500 에러 반환 | `best.onnx`가 `Backend/inference/model/`에 없음 → `Backend/README.md` STEP 2 재실행 |
| 미착용인데 ppe_status=NO_PERSON | `.env`의 `PERSON_CLASSES`가 모델의 실제 사람 class 이름과 불일치 |
| 미착용인데 violation=false | `.env`의 `NO_HELMET_CLASSES`/`NO_VEST_CLASSES`가 실제 class 이름과 불일치 |
| cloud_uploaded=false, reason=cooldown | 정상 동작 (`EVENT_COOLDOWN_SEC` 이내 중복 알람 방지) |
| Supabase 업로드 실패 | `.env`의 `SUPABASE_URL`/`SUPABASE_SERVICE_ROLE_KEY` 확인, `Database/README.md` STEP 완료 여부 확인 |
| 웹 대시보드에 아무것도 안 뜸 | `.env`의 `WEB_BASE_URL`이 web이 실제로 떠 있는 주소인지 확인 (컨테이너 안에서는 `localhost` 대신 `host.docker.internal` 또는 실제 LAN IP 필요) |
| ESP32가 계속 재시도/실패 | `/api/v1/detect` 응답이 8초 안에 안 갔거나 4xx/5xx 반환 |
