FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04

RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 python3-pip ffmpeg && \
    rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --break-system-packages \
    faster-whisper==1.2.1 \
    av==18.1.1 \
    ctranslate2==4.9.2 \
    tqdm==4.70.1 \
    nvidia-cublas-cu12==12.9.3.13 \
    nvidia-cudnn-cu12==9.29.0.40

COPY transcribe.py /app/transcribe.py

ENTRYPOINT ["python3", "/app/transcribe.py"]
