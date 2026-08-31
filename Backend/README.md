# Backend — 모델 영상검출 (보호구 / 가동설비접근 / 쓰러짐)

ESP32로부터 이미지를 받아 YOLO 추론으로 3대 알람 기능을 판정하고, 위반 시
`Database/cloud`로 Supabase 저장을 요청하며, 판별마다 `web/`으로 실시간 이벤트를
push하는 단일 서비스(:8000)다. 위험구역(팻말 인식) 기능은 코드는 남겨뒀지만 팻말
class를 학습하기 전까지 기본 비활성 상태다. 전체 아키텍처는 저장소 루트 `README.md` 참고.

## 폴더 구조 (기능별 3개 파일)

```
Backend/
├─ server.py       # [검출서버] ESP32 수신 + web push + cloud 업로드 (FastAPI, :8000)
├─ detection.py     # [검출조건] 학습모델 로딩 + 보호구/가동설비접근/쓰러짐(+위험구역) 판정
├─ config.py        # [설정] 환경변수 기반 모델/판정/외부연동 값
├─ model/           # best.onnx (직접 생성, git 미포함)
├─ tools/           # best.pt -> best.onnx 변환, 모델 class 확인, 웹캠 시뮬레이터
├─ tests/           # Mock 기반 단위 테스트 (test_detection.py / test_server.py)
└─ samples/         # 로컬 테스트용 이미지 (git 미포함)
```

## STEP 1. best.pt 준비

직접 학습한 가중치가 있다면 그 `best.pt`를 사용한다. 없다면 기본 탑재 모델을 받는다.

**기본 탑재 모델: Hansung-Cho/yolov8-ppe-detection** (YOLOv8n, 640×640, mAP@0.50=0.744)
class(10종): `Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest, machinery, vehicle`
— `NO-Hardhat`/`NO-Safety Vest`는 보호구 판정, `Person`은 3개 기능 공통 전제, `machinery`/`vehicle`은 가동설비 접근 판정에 쓰인다.

```powershell
pip install huggingface_hub
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download(repo_id='Hansung-Cho/yolov8-ppe-detection', filename='best.pt', local_dir='.'))"
```
`Backend/best.pt`로 저장된다(`.gitignore`로 커밋 제외). 없어도 서비스는 뜨고 `/health`가 503만 반환한다.

## STEP 2. best.pt → best.onnx 변환 + class 확인

```powershell
cd Backend
python -m venv .venv
.venv\Scripts\activate
pip install ultralytics onnxruntime

python tools/export_onnx.py --weights ./best.pt --output ./model/best.onnx
python tools/inspect_model.py --weights ./model/best.onnx
```
출력된 class 이름을 보고 저장소 루트 `.env`의 `NO_HELMET_CLASSES`/`NO_VEST_CLASSES`/
`PERSON_CLASSES`/`MACHINERY_CLASSES`를 실제 이름과 맞게 수정한다(모델마다 다를 수 있음).

## STEP 3. 3대 기능 환경변수 (`.env`, 저장소 루트)

| 기능 | 환경변수 | 비고 |
|---|---|---|
| 공통(사람 감지) | `PERSON_CLASSES` | 3개 기능 판정의 공통 전제 |
| 보호구 미착용 | `NO_HELMET_CLASSES`, `NO_VEST_CLASSES` | 학습 불필요, 기존 모델 class 재사용 |
| 가동설비 접근 | `MACHINERY_CLASSES`, `MACHINERY_PROXIMITY_MARGIN_PX` | 학습 불필요, machinery/vehicle bbox 근접도로 판정 |
| 쓰러짐 | `COLLAPSE_ASPECT_RATIO_THRESHOLD`, `COLLAPSE_CONFIRM_COUNT`, `COLLAPSE_CONFIRM_WINDOW_SEC` | 학습 불필요, bbox 비율+연속횟수로 판정 |

전체 목록/기본값은 `.env.example`과 `Backend/config.py` 참고. 판정 근거는
`Backend/INTEGRATION.md`와 `detection.py`의 섹션 주석 참고.

> **위험구역(보류)**: `DANGER_PANEL_CLASSES`를 비워두면 비활성. 팻말/표지판을 새
> class로 학습해 등록하면 동작한다(카메라 각도가 고정되지 않아 좌표 캘리브레이션
> 대신 팻말 자체를 인식하는 방식). 학습 방법은 `detection.py`의 `DangerZoneDetector`
> docstring 참고.

## STEP 4. Docker Compose 실행 (저장소 루트에서)

```bash
docker compose up -d --build
curl http://localhost:8000/health   # {"status": "healthy", "health_status": "HEALTHY", ...}
```

## 로컬 개발 / 테스트 (Docker 없이)

```powershell
pip install -r Backend/requirements.txt -r Database/cloud/requirements.txt -r requirements-dev.txt
pytest Backend/tests -v
```

## PC에서 테스트 이미지 전송

```powershell
curl.exe -X POST "http://<서버IP>:8000/api/v1/detect" `
  -F "image=@Backend/samples/test.jpg;type=image/jpeg" `
  -F "device_id=test-device" -F "timestamp=2026-08-28T10:00:00Z" -F "confidence=0.9"
```
즉시 응답(ack만): `{ "received": true, "request_id": "..." }` — 실제 판정 결과는 웹
대시보드(`http://localhost:4000`) 또는 `docker compose logs -f backend`에서 확인한다.

하드웨어 없이 PC 웹캠으로 테스트하려면: `python Backend/tools/webcam_simulator.py`
