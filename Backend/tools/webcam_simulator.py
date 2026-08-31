"""
라즈베리파이/ESP32 하드웨어 없이 PC 웹캠으로 전체 파이프라인을 테스트하기 위한 도구.

PC 웹캠에서 프레임을 주기적으로 캡처해 receiver의 /api/v1/detect로 그대로
POST한다 (ESP32가 보내는 것과 동일한 multipart 필드: image, device_id,
timestamp, confidence). 실제 판정 결과는 웹 대시보드(http://localhost:4000)에서
실시간으로 확인한다.

실행 예시:
    python tools/webcam_simulator.py
    python tools/webcam_simulator.py --receiver-url http://localhost:8000 --interval 2 --camera 0
"""
import argparse
import time
from datetime import datetime, timezone

import cv2
import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receiver-url", default="http://localhost:8000")
    parser.add_argument("--device-id", default="webcam-test")
    parser.add_argument("--camera", type=int, default=0, help="cv2.VideoCapture 인덱스")
    parser.add_argument("--interval", type=float, default=2.0, help="캡처 주기(초)")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"카메라(index={args.camera})를 열 수 없습니다.")

    print(f"[webcam_simulator] {args.receiver_url}/api/v1/detect 로 {args.interval}초마다 전송 시작 (Ctrl+C로 종료)")

    client = httpx.Client(timeout=10)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[webcam_simulator] 프레임 캡처 실패, 재시도")
                time.sleep(args.interval)
                continue

            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                print("[webcam_simulator] JPEG 인코딩 실패, 재시도")
                time.sleep(args.interval)
                continue

            timestamp = datetime.now(timezone.utc).isoformat()
            files = {"image": ("frame.jpg", encoded.tobytes(), "image/jpeg")}
            data = {
                "device_id": args.device_id,
                "timestamp": timestamp,
                "confidence": "0.95",
            }
            try:
                response = client.post(f"{args.receiver_url}/api/v1/detect", data=data, files=files)
                response.raise_for_status()
                print(f"[webcam_simulator] {timestamp} 전송 완료 -> {response.json()}")
            except httpx.HTTPError as exc:
                print(f"[webcam_simulator] 전송 실패: {exc}")

            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("[webcam_simulator] 종료합니다.")
    finally:
        cap.release()
        client.close()


if __name__ == "__main__":
    main()
