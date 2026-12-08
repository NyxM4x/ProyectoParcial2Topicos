# API de Vigía: clasificador y agente. La web y la contraseña van en
# deploy/web.Dockerfile.
FROM python:3.14-slim

# opencv-python necesita estas librerías del sistema, que la imagen slim no trae.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Las mismas versiones probadas con Python 3.14; instala torch solo para CPU.
COPY requirements-py314.txt .
RUN pip install --no-cache-dir -r requirements-py314.txt

# Pesos del clasificador (copia del release del grupo del primer parcial).
# El checksum detiene la construcción si el archivo cambia.
ARG WEIGHTS_URL=https://github.com/NyxM4x/ProyectoParcial2Topicos/releases/download/modelos-2026-11-02
ADD --chmod=644 --checksum=sha256:ad8ed70f25a1172e260d4f96e7cc91ecfa52b37c010e2dc9259c2f90ef59d29b \
    ${WEIGHTS_URL}/model_mobilenet_lstm.pt artifacts/model_mobilenet_lstm.pt
ADD --chmod=644 --checksum=sha256:b2bd1c7000e8f3223d3722ee6902696cd33cbf5b56c54dd1c9f2338f725aafc5 \
    ${WEIGHTS_URL}/model_interior.pt artifacts/model_interior.pt
ADD --chmod=644 --checksum=sha256:3aad600d9bf7e545dc9cb29824cd002c034006cfa410a5de9decf4335938cd67 \
    ${WEIGHTS_URL}/model_exterior.pt artifacts/model_exterior.pt

COPY artifacts/metrics_*.json artifacts/
COPY agent/ agent/
COPY api/ api/
COPY src/ src/
COPY scripts/telegram_chat_id.py scripts/

# La API no corre como root; solo puede escribir en logs/.
RUN useradd --create-home vigia && mkdir logs && chown vigia logs
USER vigia

EXPOSE 8000
# Un solo proceso: las conversaciones del agente viven en memoria.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
