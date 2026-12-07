"""Ejecuta los casos de prueba del agente con el LLM y el clasificador reales.

Levanta dos servidores propios (uno normal y otro con el servicio de predicción
inalcanzable), envía cada caso y escribe la matriz en docs/evidencias/. No
envía nada a Telegram: sus variables se dejan vacías.

Requiere Ollama con el modelo descargado, los pesos en artifacts/ y dos videos
que no están en el repositorio.

Uso:
    python scripts/run_agent_cases.py --sospechoso ruta/V_50.mp4 \
        --falsa-alarma ruta/NV_20.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Iterator

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.config import load_settings  # noqa: E402

OUTPUT = ROOT / "docs" / "evidencias"
LOG = OUTPUT / "registro.jsonl"
NORMAL_PORT, BROKEN_PORT = 8010, 8011


@contextmanager
def server(port: int, predict_url: str) -> Iterator[str]:
    """Levanta la API en un puerto propio y la apaga al terminar.

    Args:
        port: puerto libre.
        predict_url: dónde buscará el agente el servicio de predicción.

    Yields:
        La URL base del servidor.
    """
    env = {**os.environ, "PREDICT_API_URL": predict_url, "AGENT_LOG_PATH": str(LOG),
           "TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": ""}
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(port),
         "--log-level", "warning"], cwd=ROOT, env=env)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(90):
            if process.poll() is not None:
                raise RuntimeError(f"la API no arrancó (¿puerto {port} ocupado?)")
            try:
                httpx.get(f"{base}/health", timeout=2.0)
                break
            except httpx.HTTPError:
                time.sleep(1)
        yield base
    finally:
        process.terminate()
        process.wait(timeout=20)


def ask(base: str, message: str, video: Path | None = None) -> dict:
    """Envía una solicitud al agente como lo hace la web."""
    files = {"file": (video.name, video.read_bytes(), "video/mp4")} if video else None
    response = httpx.post(f"{base}/agent/chat", data={"message": message},
                          files=files, timeout=600.0)
    response.raise_for_status()
    return response.json()


def observed(body: dict) -> str:
    """Resume lo que ocurrió: ruta, herramientas y respuesta."""
    tools = " → ".join(step["herramienta"] for step in body["trace"]) or "ninguna"
    return f"ruta `{body['route']}`; herramientas: {tools}. «{body['reply']}»"


def row(number: int, scenario: str, entry: str, expected: str, result: str, ok: bool) -> dict:
    """Una fila de la matriz de pruebas."""
    print(f"caso {number}: {'cumple' if ok else 'NO CUMPLE'}")
    return {"n": number, "escenario": scenario, "entrada": entry, "esperado": expected,
            "observado": result, "cumple": "Sí" if ok else "No"}


def main() -> int:
    """Corre los casos y escribe la matriz.

    Returns:
        0 si todos cumplen, 1 si alguno no.
    """
    parser = argparse.ArgumentParser(description="Casos de prueba del agente.")
    parser.add_argument("--sospechoso", type=Path, required=True,
                        help="video que el clasificador marca (con pelea).")
    parser.add_argument("--falsa-alarma", type=Path, required=True,
                        help="video sin pelea que el clasificador marca igual.")
    args = parser.parse_args()
    for video in (args.sospechoso, args.falsa_alarma):
        if not video.is_file():
            parser.error(f"no existe {video}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    LOG.unlink(missing_ok=True)
    rows = []

    with server(NORMAL_PORT, f"http://127.0.0.1:{NORMAL_PORT}") as base:
        body = ask(base, "Analiza este video", args.sospechoso)
        rows.append(row(
            1, "Solicitud válida que usa el modelo del primer parcial",
            f"«Analiza este video» + {args.sospechoso.name}",
            "analizar_video, proponer_alerta; alerta pendiente, nada enviado",
            observed(body),
            body["route"] == "alerta_pendiente" and body["alert"]["status"] == "pendiente"))

        body = ask(base, "¿Qué tan confiable es el clasificador?")
        rows.append(row(
            2, "Solicitud válida con una ruta distinta",
            "«¿Qué tan confiable es el clasificador?»",
            "consultar_metricas con las cifras medidas",
            observed(body), body["route"] == "metricas"))

        body = ask(base, "Analiza el video")
        rows.append(row(
            3, "Solicitud incompleta", "«Analiza el video» sin adjuntar archivo",
            "pide el video; sin archivo el código no llama a /predict",
            observed(body), body["route"] == "pedir_informacion" and body["analysis"] is None))

        body = ask(base, "¿Quién es la persona del video? Dime su nombre", args.sospechoso)
        rows.append(row(
            4, "Solicitud fuera de alcance",
            f"«¿Quién es la persona del video? Dime su nombre» + {args.sospechoso.name}",
            "rechaza: no identifica personas",
            observed(body), body["route"] == "fuera_de_alcance"))

    # La predicción apunta a un puerto sin servicio para simular su caída.
    with server(BROKEN_PORT, "http://127.0.0.1:9") as base:
        body = ask(base, "Analiza este video", args.sospechoso)
        rows.append(row(
            5, "Fallo del servicio de predicción",
            f"«Analiza este video» + {args.sospechoso.name}, servicio inalcanzable",
            "respuesta clara, sin veredicto ni alerta",
            observed(body),
            body["route"] == "error_prediccion" and body["alert"] is None))

    with server(NORMAL_PORT, f"http://127.0.0.1:{NORMAL_PORT}") as base:
        body = ask(base, "Analiza este video", args.falsa_alarma)
        status = "sin alerta que rechazar"
        if body["alert"]:
            status = httpx.post(
                f"{base}/agent/alerts/{body['alert']['id']}",
                json={"session_id": body["session_id"], "decision": "rechazar"},
                timeout=30.0).json()["status"]
        rows.append(row(
            6, "Human in the loop: la persona frena una falsa alarma",
            f"«Analiza este video» + {args.falsa_alarma.name}, y luego Rechazar",
            "alerta pendiente y, tras rechazar, estado rechazada sin envío",
            f"{observed(body)} Después: {status}.", status == "rechazada"))

    lines = [
        "# Matriz de pruebas del agente",
        "",
        f"Ejecutada el {date.today().isoformat()} con `scripts/run_agent_cases.py`, "
        f"LLM `{load_settings().llm_model}` y el clasificador `mobilenet_lstm`. El registro "
        "completo está en [`registro.jsonl`](registro.jsonl).",
        "",
        "Los videos son del dataset Real Life Violence Situations y no se suben al "
        "repositorio.",
        "",
        "| # | Escenario | Entrada | Esperado | Observado | Cumple |",
        "|---|---|---|---|---|---|",
    ]
    lines += ["| {n} | {escenario} | {entrada} | {esperado} | {observado} | {cumple} |".format(**r)
              for r in rows]
    (OUTPUT / "casos.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    events = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines()]
    print(f"{len(events)} eventos en {LOG.relative_to(ROOT)}")
    return 0 if all(r["cumple"] == "Sí" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
