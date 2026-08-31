# Integration Guide (Backend)

이 문서는 `Backend`(단일 검출서버 `server.py`)가 ESP32/웹과 실제로 어떻게
연결되는지 설명한다.

**계약의 원본은 저장소 루트의 [`/INTEGRATION.md`](../INTEGRATION.md)와 [`/SETUP.md`](../SETUP.md)다**
(ESP32/웹 담당 팀원이 작성). `Backend`는 그 계약을 그대로 구현했고, 아래 내용은
"그 계약을 Backend가 실제로 어떻게 채웠는지"에 대한 설명이다.

Supabase 저장 관련 계약은 [`../Database/INTEGRATION.md`](../Database/INTEGRATION.md) 참고.

---

## 1. ESP32 → backend (`POST /api/v1/detect`)

`esp32/src/main.cpp`의 `uploadDetection()`이 보내는 그대로:

```
POST http://<서버IP>:8000/api/v1/detect
Content-Type: multipart/form-data; boundary=...
```

| 필드 | 타입 | 설명 |
|---|---|---|
| `image` | file (JPEG, `capture.jpg`) | ESP32가 사람을 감지한 그 프레임 원본 |
| `device_id` | text | 카메라 노드 식별자 |
| `timestamp` | text | ISO8601 UTC |
| `confidence` | text(float) | ESP32 FOMO 모델 자체의 "사람 감지" confidence (YOLO PPE confidence와는 다른 값) |

**응답은 반드시 빠르게(수 ms~수백 ms) 나가야 한다** — ESP32가 최대 8초(`HTTP_TIMEOUT_MS`)만
기다리고, 그 안에 2xx가 안 오면 최대 3회 재시도한다. `server.py`는 이미지를 받자마자
`{"received": true, "request_id": "<uuid>"}`로 즉시 ack하고, 실제 YOLO 추론/판정/
Supabase 업로드/웹 push는 FastAPI `BackgroundTasks`로 넘겨 ack 이후에 처리한다
(`server.py`의 `_process_detection`).

---

## 2. backend 내부 판정 → (violation일 때만) cloud

과거에는 receiver(:8000)→inference(:8001) 2단계였지만, 지금은 하나의 프로세스 안에서
`_process_detection()`이 `detection.py`의 3개 판정기(PPE/Operation/Collapse, +비활성
DangerZone)를 순서대로 호출해 합산한다 — 내부 HTTP 홉이 없다. violation일 때만
아래를 호출한다:

```
POST http://cloud:8002/internal/violations     (backend -> Database/cloud)
```

---

## 3. backend → 웹 대시보드 (실시간 push)

**웹은 Supabase를 직접 조회하지 않는다.** `web/server.js`가 아래 3개 엔드포인트로 들어오는
요청을 그대로 Socket.IO로 브라우저에 재전송(broadcast)하는 구조이기 때문에, **이 push가
실패하면 화면에 아무것도 뜨지 않는다** (Supabase 저장과는 완전히 별개 경로).

구현: `server.py`의 `_push_to_web`. 주소는 저장소 루트 `.env`의 `WEB_BASE_URL`
(기본 `http://host.docker.internal:4000`).

| 호출 시점 | 엔드포인트 |
|---|---|
| 판별마다 (violation 무관) | `POST /api/events/live-frame` |
| 3대 기능 중 하나라도 violation이고 cooldown 중이 아닐 때 | `POST /api/events/violation` (live-frame과 동일 payload) |
| cooldown 중일 때 | 위 두 호출 중 live-frame만 (중복 방지) |
| Supabase 업로드 완료/실패 직후 | `POST /api/events/cloud-status` |

payload 필드 매핑 (Backend 판정 결과 -> 웹이 기대하는 필드):

| 웹 필드 | Backend에서의 값 |
|---|---|
| `helmet_detected` / `vest_detected` | `ppe_status`가 `NO_PERSON`/`COMPLIANT`면 둘 다 `true`. `VIOLATION`이면 각각 `NO_HARDHAT`/`NO_SAFETY_VEST`가 없을 때만 `true` |
| `violation` | 보호구/가동설비접근/쓰러짐 중 하나라도 감지되면 `true` (`safety_alerts` 참고) |
| `confidence` | 위반이면 위반 detection 중 최고 confidence, 착용이면 사람 detection 중 최고 confidence, `NO_PERSON`이면 ESP32가 보낸 confidence로 대체 |
| `bbox` | 대표 detection 1개를 `[x, y, w, h]`(픽셀)로 변환. 없으면(`NO_PERSON`) `[0,0,0,0]` |
| `image_base64` | ESP32가 보낸 원본 JPEG bytes 그대로 base64 인코딩 |
| `image_width` / `image_height` | OpenCV로 실제 decode한 이미지 크기 |
| `safety_alerts` / `danger_zone_alert` / `operation_alert` / `collapse_alert` | 기능별 상세 판정 결과 (추가 전용 필드) |

**⚠️ 사람 미감지 시 안전 가드**: `ppe_status == NO_PERSON`이면 보호구 판정에 한해
`violation=false`, `helmet_detected=true`, `vest_detected=true`로 고정한다 —
`detection.py`의 `determine_status()`가 담당.

---

## 4. 에러 응답 / Health check

| 상황 | HTTP status |
|---|---|
| 빈 이미지 | 400 |
| JPEG decode 실패 | 400 |

2xx가 아니면 ESP32가 최대 3회(0.5s/1s/2s 백오프) 재시도한다. 판정/cloud/web 관련
오류는 ack 이후 백그라운드에서 발생하므로 ESP32에는 전달되지 않고 서버 로그
(`docker compose logs backend`, `logs/backend/`)로만 확인 가능하다.

```
GET http://<서버IP>:8000/health
-> {"status": "healthy"|"unhealthy", "health_status": "HEALTHY"|"DEGRADED"|"ERROR", ...}
```
`status`는 하위호환 필드(기존 그대로), `health_status`부터는 안정성 개선(Quality/)으로
추가된 필드다.
