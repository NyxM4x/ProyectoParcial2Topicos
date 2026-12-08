"""El servicio de predicción del primer parcial, visto como herramienta.

El agente no carga el modelo ni preprocesa nada: llama por HTTP a /predict y
/metrics, los mismos que usa la pestaña Analizar. Así el resultado que usa el
agente es el real y el servicio original no cambia.
"""

from __future__ import annotations

from pathlib import Path

import httpx


class PredictionError(RuntimeError):
    """El servicio de predicción no pudo dar un resultado."""

    def __init__(self, message: str, retryable: bool = False) -> None:
        """Guarda si tiene sentido volver a intentarlo.

        Args:
            message: qué pasó.
            retryable: True si el servicio está caído o con un error propio;
                False si rechazó el video, que no mejorará al reintentar.
        """
        super().__init__(message)
        self.retryable = retryable


class PredictionClient:
    """Llama al servicio de predicción existente."""

    def __init__(self, base_url: str, timeout: float = 180.0) -> None:
        """Guarda dónde está el servicio.

        Args:
            base_url: raíz de la API FastAPI.
            timeout: segundos de espera; un video de 2 minutos en CPU tarda.
        """
        self.base_url = base_url
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: object) -> dict:
        """Hace la llamada y traduce cualquier fallo a PredictionError.

        Args:
            method: GET o POST.
            path: ruta del endpoint.
            **kwargs: argumentos para httpx.

        Returns:
            El JSON de la respuesta.

        Raises:
            PredictionError: sin conexión, respuesta de error o sin JSON.
        """
        try:
            response = httpx.request(method, f"{self.base_url}{path}",
                                     timeout=self.timeout, **kwargs)
        except httpx.HTTPError as exc:
            raise PredictionError("no se pudo conectar con el servicio de predicción",
                                  retryable=True) from exc
        try:
            body = response.json()
        except ValueError as exc:
            raise PredictionError(f"el servicio respondió {response.status_code}",
                                  retryable=response.status_code >= 500) from exc
        if response.status_code >= 400:
            raise PredictionError(str(body.get("detail") or response.status_code),
                                  retryable=response.status_code >= 500)
        return body

    def predict(self, video_path: Path, filename: str, mode: str, threshold: float) -> dict:
        """Clasifica un video con POST /predict.

        Args:
            video_path: video guardado en el servidor.
            filename: nombre original, para validar la extensión.
            mode: peleas, interior o exterior.
            threshold: umbral de 0 a 1.

        Returns:
            La respuesta de /predict.

        Raises:
            PredictionError: si el servicio falla o rechaza el video.
        """
        with video_path.open("rb") as handle:
            return self._request(
                "POST", "/predict",
                files={"file": (filename, handle, "video/mp4")},
                data={"mode": mode, "threshold": str(threshold)},
            )

    def metrics(self, mode: str) -> dict:
        """Métricas de prueba del clasificador de un modo (GET /metrics).

        Args:
            mode: peleas, interior o exterior.

        Returns:
            El reporte de métricas guardado al evaluar.

        Raises:
            PredictionError: si no hay métricas o el servicio falla.
        """
        # El modo peleas guarda sus métricas con el nombre del modelo.
        name = "mobilenet_lstm" if mode == "peleas" else mode
        return self._request("GET", "/metrics", params={"model": name})
