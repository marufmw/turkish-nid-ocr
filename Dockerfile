FROM golang:1.23-bookworm AS build
WORKDIR /src
COPY go.mod main.go ./
RUN CGO_ENABLED=0 go build -o /out/mrzcheck .

FROM python:3.10-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir paddleocr==3.7.0 onnxruntime==1.23.2

# Bake the OCR models into the image at build time by running a throwaway
# prediction against a synthetic image. Without this, paddlex downloads
# ~200-400MB of models on every fresh `docker run --rm` (nothing persists
# between containers), making each run take minutes instead of seconds.
RUN python3 -c "from PIL import Image; Image.new('RGB', (200, 80), 'white').save('/tmp/warm.png')" \
    && paddlex --pipeline OCR --input /tmp/warm.png --save_path /tmp/warm_out --device cpu --engine onnxruntime \
    && rm -rf /tmp/warm.png /tmp/warm_out

COPY --from=build /out/mrzcheck /usr/local/bin/mrzcheck

WORKDIR /data
ENTRYPOINT ["mrzcheck"]
