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
| 위험구역 | `DANGER_PANEL_CLASSES`, `DANGER_PANEL_PROXIMITY_MARGIN_PX` | 위험구역 팻말 class 이름(직접 학습 필요, STEP 5 참고), 접근으로 볼 여유 마진(px) |
| 가동설비 접근 | `MACHINERY_CLASSES`, `MACHINERY_PROXIMITY_MARGIN_PX` | 설비 class 이름, 접근으로 볼 여유 마진(px) |
| 쓰러짐 | `COLLAPSE_ASPECT_RATIO_THRESHOLD`, `COLLAPSE_CONFIRM_COUNT`, `COLLAPSE_CONFIRM_WINDOW_SEC` | 쓰러짐 후보 판정 비율, 확정에 필요한 연속 횟수/시간창 |

전체 목록/기본값은 `.env.example`(저장소 루트)과 `Backend/inference/app/config.py`를 참고한다.
가동설비 접근은 화면에 보이면 "가동 중"으로 간주하며, 기존 모델의 machinery/vehicle class를
재사용하는 방식이라 새 학습이 필요 없다. 위험구역 출입은 **카메라 각도가 고정되지 않으므로**
좌표 캘리브레이션 대신 팻말/표지판 자체를 새 class로 학습해 매 프레임 인식하는 방식이다 —
가동설비 접근과 동일하게 bbox 근접도로 판정하지만, 팻말 class 학습이 선행되어야 한다
(STEP 5 참고). 자세한 판정 근거는 `Backend/INTEGRATION.md`와 각 모듈의 docstring 참고.

## STEP 5. 위험구역 팻말(화학품 보관소/전기실 표지판) 학습

기본 탑재 모델에는 이 class가 없으므로 직접 학습해야 한다. ESP32 카메라 각도가
고정되지 않는다는 전제이므로, 좌표를 등록하는 게 아니라 **팻말 자체를 인식**시킨다.

**1. 이미지 확보**
- 가장 정확한 방법은 실제 현장에 설치된 그 팻말/표지판을 직접 촬영하는 것이다. 되도록
  ESP32로 직접 찍어서(PC 웹캠 아님) 실제 배치 때와 동일한 해상도·화각·화질을 맞춘다.
  각도(정면/좌우/상하 기울임), 거리, 조명(밝음/어두움/역광), 사람이 앞을 가린 상태 등
  다양한 조건으로 최소 150~300장을 목표로 한다. 팻말이 안 보이는 negative 이미지도
  30~50장 섞으면 오탐이 줄어든다.
- KOSHA(한국산업안전보건공단) 표준 규격 표지판이라면 표준 도안이 같으므로, 다른
  현장/설비에 붙은 같은 규격 표지판 사진을 추가로 모아 각도·조명 다양성을 보충할 수 있다.
  다만 최종 정확도는 실제 배치될 그 팻말 사진 비중이 높을수록 좋다.
- Roboflow Universe에서 "hazard sign", "warning sign detection" 등으로 기존 공개
  데이터셋을 찾아 보조 데이터로 섞는 것도 가능하지만, 실제 팻말 사진을 대체할 수는 없다.

**2. 라벨링**
- [Roboflow](https://roboflow.com)에 이미지를 업로드하고 팻말 부분에 바운딩 박스를
  그린 뒤 class 이름을 붙인다 (예: `chemical_panel`, `electric_panel`).
- "YOLOv8" 포맷으로 export하면 train/valid/test 분할과 회전/밝기 augmentation까지
  자동 처리된다 — 카메라 각도가 계속 바뀌는 조건에 특히 도움이 된다.

**3. 학습 (기존 PPE class와 합쳐서 한 모델로)**

`inference/app/main.py`는 **하나의 YOLO 모델**이 반환한 `detections` 목록을 4개 기능이
공유하는 구조라, 새 class를 별도 모델이 아니라 **기존 모델에 합쳐서** 학습해야 한다.
원본 PPE 학습 이미지(Hansung-Cho 데이터셋 등)를 구할 수 있다면 새 팻말 이미지와 합쳐
아래처럼 진행한다.

```
pip install ultralytics
# data.yaml에 기존 10개 class + 새 팻말 class(chemical_panel, electric_panel 등)를
# 모두 나열하고, 이미지들의 경로를 합친다.
yolo train model=yolov8n.pt data=data.yaml imgsz=640 epochs=100
```

원본 학습 이미지를 구할 수 없다면(가중치 `best.pt`만 있는 경우) 기존 `best.pt`에서 이어
학습하되, 기존 class를 "잊어버리는" 현상(catastrophic forgetting)을 줄이기 위해 학습률을
낮추고 epoch을 적게 잡는 것이 좋다. 학습 후에는 반드시 기존 PPE 판정이 여전히 잘 되는지
검증한다.

**4. 기존 파이프라인에 연결**

```powershell
python tools/export_onnx.py --weights ./best.pt --output ./inference/model/best.onnx
python tools/inspect_model.py --weights ./inference/model/best.onnx
```

출력된 class 목록에서 새 팻말 class 이름을 확인해 저장소 루트 `.env`의
`DANGER_PANEL_CLASSES`에 등록하면 바로 동작한다 (코드 변경 불필요).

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
