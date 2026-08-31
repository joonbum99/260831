# Backend — 모델 영상검출 (보호구 / 위험구역 / 가동설비접근 / 쓰러짐)

`esp32/`로부터 이미지를 받아(`receiver`) YOLO 추론(`inference`)으로 4대 안전 기능을
판정하고, 위반 시 `Database/cloud`로 넘겨 Supabase에 저장을 요청하며, 판별마다
`web/`으로 실시간 이벤트를 push한다. 전체 아키텍처는 저장소 루트의 `README.md` 참고.

## 폴더 구조

```
Backend/
├─ receiver/    # ESP32로부터 JPEG 수신, inference로 전달 (외부 노출: 8000)
├─ inference/   # ONNX Runtime 기반 YOLO 추론 + 4대 안전 기능 판정 (내부 전용: 8001)
│  └─ app/Safety-Feature/
│     ├─ PPE.py          # 보호구(안전모/안전조끼) 미착용
│     ├─ Danger_zone.py  # 위험구역 출입
│     ├─ Operation.py    # 가동설비 접근
│     └─ Collapse.py     # 쓰러짐
├─ tools/       # best.pt -> best.onnx 변환, 모델 class 확인, 웹캠 시뮬레이터
├─ tests/       # Mock 기반 단위 테스트
└─ samples/     # 로컬 테스트용 이미지 (git에는 커밋되지 않음)
```

## STEP 1. best.pt 준비

직접 학습한 가중치가 있다면 그 `best.pt`를 사용한다. 아직 없다면 아래 기본 탑재 모델을
Hugging Face에서 받아 우선 검증용으로 사용할 수 있다.

### 기본 탑재 모델: Hansung-Cho/yolov8-ppe-detection

- 출처: https://huggingface.co/Hansung-Cho/yolov8-ppe-detection
- 베이스: YOLOv8n (Ultralytics), 입력 640×640
- 성능(검증셋): mAP@0.50 = 0.744, mAP@0.50:0.95 = 0.436
- class(10종, `tools/inspect_model.py`로 실측 확인됨):
  `Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest, machinery, vehicle`
  - `NO-Hardhat`, `NO-Safety Vest`가 `.env.example`의 `NO_HELMET_CLASSES`/`NO_VEST_CLASSES` 기본값과 일치한다.
  - `Person`은 `PERSON_CLASSES`(보호구/위험구역/가동설비접근/쓰러짐 판정 공통 전제), `machinery`/`vehicle`은
    `MACHINERY_CLASSES`(가동설비 접근 판정)에 쓰인다. `Mask/NO-Mask`, `Safety Cone`은 현재 판정에 쓰이지 않는다.

```powershell
pip install huggingface_hub
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download(repo_id='Hansung-Cho/yolov8-ppe-detection', filename='best.pt', local_dir='.'))"
```

위 명령을 실행하면 `Backend/best.pt`로 저장된다 (`.gitignore`에 의해 Git에는 커밋되지 않음).

`best.pt`가 아직 없어도 이후 STEP은 계속 진행할 수 있다 (receiver/cloud 서비스와 테스트는
모델 없이도 동작한다. inference 서비스만 실제 추론 시 오류를 반환한다).

## STEP 2. best.pt → best.onnx 변환

```powershell
cd Backend
python -m venv .venv
.venv\Scripts\activate
pip install ultralytics onnxruntime

python tools/export_onnx.py --weights ./best.pt --output ./inference/model/best.onnx
```

`--weights`를 생략하면 workspace 전체에서 `best.pt`를 자동으로 찾는다.

## STEP 3. ONNX 모델 클래스 확인 (매우 중요)

미착용/사람/설비 class 이름은 모델마다 다를 수 있으므로 반드시 실제 값을 확인한다.

```powershell
python tools/inspect_model.py --weights ./inference/model/best.onnx
```

기본 탑재 모델 기준 실제 출력:
```
0: Hardhat
1: Mask
2: NO-Hardhat
3: NO-Mask
4: NO-Safety Vest
5: Person
6: Safety Cone
7: Safety Vest
8: machinery
9: vehicle
```

이 출력을 보고 저장소 루트 `.env`의 `NO_HELMET_CLASSES`, `NO_VEST_CLASSES`, `PERSON_CLASSES`,
`MACHINERY_CLASSES` 값을 실제 이름과 맞게 수정한다.

> 모델에 `NO-Hardhat` 계열의 명시적인 미착용 class가 없고 `Person/Hardhat/Safety Vest` 같은
> 착용 class만 있다면, inference 서비스는 미착용을 함부로 확정하지 않고 로그로 경고만 남긴다.

## STEP 4. 4대 안전 기능 환경변수 설정 (`.env`, 저장소 루트)

| 기능 | 환경변수 | 설명 |
|---|---|---|
| 공통(사람 감지) | `PERSON_CLASSES` | 사람으로 인식할 class 이름 (모든 판정의 전제) |
| 보호구 | `NO_HELMET_CLASSES`, `NO_VEST_CLASSES` | 미착용 class 이름 |
| 위험구역 | `DANGER_ZONES_JSON` | 카메라 화면 기준 폴리곤 좌표 목록. 비우면 비활성화. 예: `[{"name":"화학품 보관소","polygon":[[0,300],[640,300],[640,480],[0,480]]}]` |
| 가동설비 접근 | `MACHINERY_CLASSES`, `MACHINERY_PROXIMITY_MARGIN_PX` | 설비 class 이름, 접근으로 볼 여유 마진(px) |
| 쓰러짐 | `COLLAPSE_ASPECT_RATIO_THRESHOLD`, `COLLAPSE_CONFIRM_COUNT`, `COLLAPSE_CONFIRM_WINDOW_SEC` | 쓰러짐 후보 판정 비율, 확정에 필요한 연속 횟수/시간창 |

전체 목록/기본값은 `.env.example`(저장소 루트)과 `Backend/inference/app/config.py`를 참고한다.
위험구역은 카메라별로 픽셀 좌표를 한 번 수동 캘리브레이션해야 하고, 가동설비는 화면에 보이면
"가동 중"으로 간주한다 — 두 기능 모두 새 class를 학습하지 않고 기존 모델 출력(사람/설비 bbox)만
재사용하는 방식이다. 자세한 판정 근거는 `Backend/INTEGRATION.md`와 각 모듈의 docstring 참고.

## STEP 5. Docker Compose 실행 (저장소 루트에서)

```bash
# 이 저장소를 Raspberry Pi로 옮긴 뒤 (git clone 또는 scp)
docker compose up -d --build
curl http://localhost:8000/health   # {"status": "healthy"}
```

## 로컬 개발 / 테스트 (Docker 없이)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install fastapi uvicorn httpx python-multipart opencv-python-headless numpy onnxruntime supabase pytest

pytest Backend/tests -v
```

## PC에서 테스트 이미지 전송

```powershell
curl.exe -X POST "http://<RASPBERRY_PI_IP>:8000/api/v1/detect" `
  -F "image=@Backend/samples/test.jpg;type=image/jpeg" `
  -F "device_id=test-device" `
  -F "timestamp=2026-08-28T10:00:00Z" `
  -F "confidence=0.9"
```

즉시 응답(ack만, 판정 결과 아님): `{ "received": true, "request_id": "..." }`

실제 판정 결과는 웹 대시보드(`http://localhost:4000`) 또는
`docker compose logs -f inference`(`ppe_status`, `safety_alerts` 등)에서 확인한다.

하드웨어 없이 PC 웹캠으로 전체 파이프라인을 테스트하려면:
```powershell
python Backend/tools/webcam_simulator.py
```
