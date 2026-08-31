# receiver+inference를 통합한 단일 검출 서버 (:8000). 빌드 컨텍스트는 저장소 루트다
# (docker-compose.yml 참고) — Quality/ 공유 패키지를 함께 COPY하기 위함.
FROM python:3.11-slim

WORKDIR /app

# OpenCV가 필요로 하는 최소 시스템 라이브러리
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY Backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY Quality ./Quality
COPY Backend/config.py Backend/detection.py Backend/server.py ./
# best.onnx는 tools/export_onnx.py 결과물로 채워진다 (레포에는 커밋하지 않음).
COPY Backend/model ./model

EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
