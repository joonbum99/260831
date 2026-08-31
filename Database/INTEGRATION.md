# Integration Guide (Database)

이 문서는 `Database`(cloud 서비스)가 Backend/Supabase와 실제로 어떻게 연결되는지 설명한다.

Backend가 ESP32/웹과 어떻게 연결되는지는 [`../Backend/INTEGRATION.md`](../Backend/INTEGRATION.md) 참고.

---

## 1. Backend/inference → cloud (`POST /internal/violations`)

내부 전용 API로, `Backend/inference`가 보호구/위험구역/가동설비접근/쓰러짐 중 하나라도
violation으로 판정하고 cooldown 중이 아닐 때만 호출한다 (정상 이미지는 이 서비스로 전달되지 않음).

```
POST http://cloud:8002/internal/violations
Content-Type: multipart/form-data
```

| 필드 | 설명 |
|---|---|
| `image` | 위반 근거 bbox가 그려진 annotated JPEG |
| `device_id` | 카메라 노드 식별자 |
| `captured_at` | ESP32가 보낸 원본 타임스탬프 |
| `violation_types` | JSON 배열 (예: `["NO_HARDHAT", "ZONE_INTRUSION:화학품 보관소"]`) |
| `max_confidence` | 이번 이벤트에서 판정 근거가 된 detection들 중 최고 confidence |
| `detections` | 전체 raw detection 목록 (JSON) |
| `model_name`, `model_version` | DB 기록용 메타데이터 |

응답: `{"status": "ok", "image_path": "...", "image_url": "https://..."}`

---

## 2. cloud → Supabase — 완전한 영속 저장소 (웹이 직접 읽지 않음)

웹의 위반 이력은 브라우저 메모리에만 있다 (`web/app/page.js`, 새로고침하면 사라짐,
최대 50건). **Supabase는 웹 화면과 무관하게 별도로 유지되는 감사/보관용 저장소**다 —
이미지와 detection 메타데이터를 영구 보관하려는 목적으로, violation일 때만 기록된다.

- Storage: `<bucket>/YYYY/MM/DD/<UUID>.jpg` (violation 이미지, bbox 표시됨)
- DB: `violations` 테이블 (`create_violations.sql`) — `device_id`, `violation_types`,
  `max_confidence`, `detections`(jsonb), `image_path`, `model_name/version`

**`SUPABASE_BUCKET`은 반드시 Public으로 설정해야 한다** — `cloud` 서비스가 만드는
`image_url`(`SUPABASE_URL/storage/v1/object/public/<bucket>/<path>`)을 웹의
`ViolationHistory.js`가 서명 없이 `<img src>`에 그대로 사용하기 때문이다.

구현: `cloud/app/supabase_client.py`. 키/토큰은 절대 로그에 남기지 않는다.

### Health check

```
GET http://cloud:8002/health   -> {"status": "healthy"}  # Supabase 미설정 시 {"status": "degraded"}
```
