# Демо конвеєра локалізації (ДЗ 18 × курсова) на CPU: повний L0 з LoMa-R працює й на Intel Mac.
#
#   docker build -t uav-loc-demo .
#   docker run --rm -v "$PWD/demo_out:/app/demo_out" uav-loc-demo                  # demo_data/, L0 і L1
#   docker run --rm -v "$PWD/demo_out:/app/demo_out" uav-loc-demo --mode L0 --names s002
#   docker run --rm -v "$PWD/data/uavisloc_rgb_512:/data:ro" -v "$PWD/demo_out:/app/demo_out" uav-loc-demo --data /data --queries 10
#
# Ваги моделей завантажуються під час збирання й лежать в образі: запуск інтернету не потребує.
FROM --platform=linux/amd64 python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/cache/huggingface TORCH_HOME=/opt/cache/torch
WORKDIR /app

COPY requirements-common.txt requirements-docker-cpu.txt ./
RUN pip install -r requirements-docker-cpu.txt

COPY localization/ localization/
COPY research_semantic.py demo.py ./
RUN python -m localization.download_weights

COPY demo_data/ demo_data/
COPY docs/architecture/ docs/architecture/

ENTRYPOINT ["python", "demo.py"]
CMD ["--mode", "both"]
