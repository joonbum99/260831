# Integration Guide (Backend)

이 문서는 `Backend`(receiver/inference)가 ESP32/웹과 실제로 어떻게 연결되는지 설명한다.

**계약의 원본은 저장소 루트의 [`/INTEGRATION.md`](../INTEGRATION.md)와 [`/SETUP.md`](../SETUP.md)다**
(ESP32/웹 담당 팀원이 작성). `Backend`는 그 계약을 그대로 구현했고, 아래 내용은
"그 계약을 Backend가 실제로 어떻게 채웠는지"에 대한 설명이다. 계약 자체가 바뀌면
루트 문서가 먼저 바뀌고, 이 문서와 코드는 그에 맞춰 따라가야 한다 (반대 아님).

Supabase 저장 관련 계약은 [`../Database/INTEGRATION.md`](../Database/INTEGRATION.md) 참고.

---

## 1. ESP32 → receiver (`POST /api/v1/detect`)

`esp32/src/main.cpp`의 `uploadDetection()`이 보내는 그대로:

```
POST http://<PI_IP>:8000/api/v1/detect
Content-Type: multipart/form-data; boundary=...
```

| 필드 | 타입 | 설명 |
|---|---|---|
| `image` | file (JPEG, `capture.jpg`) | ESP32가 사람을 감지한 그 프레임 원본 (해상도는 `esp32/include/config.h`의 `CAPTURE_COLS`/`CAPTURE_ROWS`) |
| `device_id` | text | 카메라 노드 식별자 |
| `timestamp` | text | ISO8601 UTC |
| `confidence` | text(float) | ESP32 FOMO 모델 자체의 "사람 감지" confidence (RPi5 YOLO의 PPE confidence와는 다른 값) |

**응답은 반드시 빠르게(수 ms~수백 ms) 나가야 한다** — ESP32가 최대 8초(`HTTP_TIMEOUT_MS`)만
기다리고, 그 안에 2xx가 안 오면 최대 3회 재시도한다. 그래서 receiver는 이미지를 받자마자
`{"received": true, "request_id": "<uuid>"}`로 즉시 ack하고, 실제 YOLO 추론/Supabase
업로드/웹 push는 FastAPI `BackgroundTasks`로 넘겨 ack 이후에 처리한다
(`receiver/app/main.py`의 `_forward_to_inference`).

---

## 2. receiver → inference → (violation일 때만) cloud

내부 전용 API라 팀원이 신경 쓸 필요는 없지만 참고용:

```
POST http://inference:8001/internal/infer      (receiver -> inference, 백그라운드)
POST http://cloud:8002/internal/violations     (inference -> Database/cloud, violation일 때만)
```

판정 로직(사람 감지 게이팅 포함)은 `inference/app/Safety-Feature/PPE.py` 참고. 위험구역/
가동설비접근/쓰러짐은 같은 YOLO 추론 결과를 재사용하는 `Danger_zone.py`/`Operation.py`/
`Collapse.py`가 각각 담당한다 (`inference/app/main.py`에서 네 모듈을 모두 호출해 합산).

---

## 3. inference → 웹 대시보드 (실시간 push)

**웹은 Supabase를 직접 조회하지 않는다.** `web/server.js`가 아래 3개 엔드포인트로 들어오는
요청을 그대로 Socket.IO로 브라우저에 재전송(broadcast)하는 구조이기 때문에, **이 push가
실패하면 화면에 아무것도 뜨지 않는다** (Supabase 저장과는 완전히 별개 경로).

구현: `inference/app/web_client.py` + `inference/app/main.py`. 주소는 저장소 루트 `.env`의
`WEB_BASE_URL` (기본 `http://host.docker.internal:4000` — web이 다른 PC에서 뜨면 그 PC의
LAN IP로 바꿔야 함, 루트 `/INTEGRATION.md` 2절 "공통 사항" 참고).

| 호출 시점 | 엔드포인트 |
|---|---|
| 판별마다 (violation 무관) | `POST /api/events/live-frame` |
| 4대 기능 중 하나라도 violation이고 cooldown 중이 아닐 때 | `POST /api/events/violation` (live-frame과 동일 payload) |
| cooldown 중일 때 | 위 두 호출 중 live-frame만 (새 위반 이력/토스트/Supabase 업로드는 생략 — 중복 방지) |
| Supabase 업로드 완료/실패 직후 | `POST /api/events/cloud-status` |

payload 필드 매핑 (Backend 판정 결과 -> 웹이 기대하는 필드):

| 웹 필드 | Backend에서의 값 |
|---|---|
| `helmet_detected` / `vest_detected` | `ppe_status`가 `NO_PERSON`/`COMPLIANT`면 둘 다 `true`. `VIOLATION`이면 각각 `NO_HARDHAT`/`NO_SAFETY_VEST`가 `violation_types`에 없을 때만 `true` |
| `violation` | 보호구/위험구역/가동설비접근/쓰러짐 중 하나라도 감지되면 `true` (`safety_alerts` 참고) |
| `confidence` | 위반이면 위반 detection 중 최고 confidence, 착용이면 사람 detection 중 최고 confidence, `NO_PERSON`이면 ESP32가 보낸 `confidence`(사람 감지 confidence)로 대체 |
| `bbox` | detector의 `{x1,y1,x2,y2}` 대표 detection 1개를 `[x, y, w, h]`(픽셀, top-left 기준)로 변환. 대표 detection이 없으면(`NO_PERSON`) `[0,0,0,0]` |
| `image_base64` | ESP32가 보낸 원본 JPEG bytes를 그대로 base64 인코딩 (bbox 표시 안 된 원본) |
| `image_width` / `image_height` | OpenCV로 실제 decode한 이미지 크기 (ESP32의 실제 캡처 해상도) |
| `safety_alerts` / `danger_zone_alert` / `operation_alert` / `collapse_alert` | 4대 기능 각각의 상세 판정 결과 (추가 전용 필드, 기존 필드 의미는 그대로 유지) |

**⚠️ 사람 미감지 시 안전 가드**: `ppe_status == NO_PERSON`이면 보호구 판정에 한해
`violation=false`, `helmet_detected=true`, `vest_detected=true`로 고정한다 (루트
`/INTEGRATION.md`가 명시한 "빈 프레임을 위반으로 오판하지 말 것" 요구사항 —
`inference/app/Safety-Feature/PPE.py`의 `determine_status()`가 이 게이팅을 담당).

---

## 4. 에러 응답 (receiver, `/api/v1/detect`)

| 상황 | HTTP status |
|---|---|
| 빈 이미지 | 400 |
| JPEG decode 실패 | 400 |

2xx가 아니면 ESP32가 최대 3회(0.5s/1s/2s 백오프) 재시도한다. inference/cloud/web 관련
오류는 ack 이후 백그라운드에서 발생하므로 ESP32에는 전달되지 않고 서버 로그
(`docker compose logs inference`)로만 확인 가능하다.

### Health check

```
GET http://<PI_IP>:8000/health   -> {"status": "healthy"}
```
