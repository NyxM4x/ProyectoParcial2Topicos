"""Captura del tramo que se pide revisar, para acompañar la alerta.

El clasificador puntúa tramos de 2 segundos, no frames sueltos: la captura
muestra de qué parte del video habla la alerta, no el instante exacto de la
acción.

No es preprocesamiento del modelo: solo lee un frame para que lo mire una
persona.
"""

from __future__ import annotations

from pathlib import Path

import cv2

MAX_SIDE = 960  # lado mayor en píxeles: se ve bien en el teléfono y pesa poco
JPEG_QUALITY = 85


def capture_frame(video_path: Path, second: float) -> bytes | None:
    """Devuelve como JPEG el frame que se ve en un segundo del video.

    Devuelve None en vez de fallar: sin captura la alerta de texto sigue
    sirviendo.

    Args:
        video_path: video ya analizado.
        second: momento a capturar.

    Returns:
        La imagen en JPEG, o None si no se pudo leer.
    """
    capture = cv2.VideoCapture(str(video_path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            return None
        capture.set(cv2.CAP_PROP_POS_FRAMES, min(max(0, int(second * fps)), total - 1))
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        return None

    height, width = frame.shape[:2]
    scale = MAX_SIDE / max(height, width)
    if scale < 1:
        frame = cv2.resize(frame, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return jpg.tobytes() if ok else None
