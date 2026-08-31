# 빌드 컨텍스트는 저장소 루트다 (docker-compose.yml 참고) — Quality/ 공유 패키지를
# 이 서비스와 별도로 COPY하기 위함이다. 경로는 모두 루트 기준.
FROM python:3.11-slim

WORKDIR /app

COPY Database/cloud/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY Quality ./Quality
COPY Database/cloud/app ./app

EXPOSE 8002

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002"]
