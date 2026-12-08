"""Ejecuta los casos de prueba del agente con el LLM y el clasificador reales.

Levanta sus propios servidores (normal, con el servicio de predicción
inalcanzable y con una carpeta de cámara temporal), envía cada caso y escribe la
matriz en docs/evidencias/ o en --salida. No envía nada a Telegram: sus variables
se dejan vacías.

Requiere Ollama con el modelo descargado, los pesos en artifacts/ y videos que
no están en el repositorio. Sin --falsa-alarma se omite el caso 6.

Uso:
    python scripts/run_agent_cases.py --sospechoso ruta/V_50.mp4 \
        --falsa-alarma ruta/NV_20.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Iterator

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.config import load_settings  # noqa: E402

DEFAULT_OUTPUT = ROOT / "docs" / "evidencias"
NORMAL_PORT, BROKEN_PORT = 8010, 8011


@contextmanager
def server(port: int, predict_url: str, log: Path, watch_dir: str = "") -> Iterator[str]:
    """Levanta la API en un puerto propio y la apaga al terminar.

    Args:
        port: puerto libre.
        predict_url: dónde buscará el agente el servicio de predicción.
        log: archivo de registro de esta corrida.
        watch_dir: carpeta de cámaras; vacía desactiva la vigilancia.

    Yields:
        La URL base del servidor.
    """
    env = {**os.environ, "PREDICT_API_URL": predict_url, "AGENT_LOG_PATH": str(log),
           "TELEGRAM_BOT_TOKEN": "", "TELEGRAM_CHAT_ID": "",
           "WATCH_DIR": watch_dir, "WATCH_SECONDS": "1",
           "WATCH_AUTO_SEND_THRESHOLD": ""}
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


def ask(base: str, message: str, video: Path | None = None,
        session_id: str | None = None) -> dict:
    """Envía una solicitud al agente como lo hace la web."""
    files = {"file": (video.name, video.read_bytes(), "video/mp4")} if video else None
    data = {"message": message}
    if session_id:
        data["session_id"] = session_id
    response = httpx.post(f"{base}/agent/chat", data=data, files=files, timeout=600.0)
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


def wait_for_camera(base: str, seconds: float = 300.0) -> dict:
    """Espera a que el video dejado en la carpeta termine de procesarse."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        items = httpx.get(f"{base}/agent/inbox", timeout=60.0).json()["items"]
        if items and items[0]["estado"] not in ("en_cola", "analizando"):
            return items[0]
        time.sleep(2)
    raise RuntimeError("el video de la carpeta no se procesó a tiempo")


def main() -> int:
    """Corre los casos y escribe la matriz.

    Returns:
        0 si todos cumplen, 1 si alguno no.
    """
    parser = argparse.ArgumentParser(description="Casos de prueba del agente.")
    parser.add_argument("--sospechoso", type=Path, required=True,
                        help="video que el clasificador marca (con pelea).")
    parser.add_argument("--falsa-alarma", type=Path,
                        help="video sin pelea que el clasificador marca igual.")
    parser.add_argument("--salida", type=Path, default=DEFAULT_OUTPUT,
                        help="carpeta donde escribir la matriz y el registro.")
    args = parser.parse_args()
    videos = [video for video in (args.sospechoso, args.falsa_alarma) if video]
    for video in videos:
        if not video.is_file():
            parser.error(f"no existe {video}")

    output = args.salida.resolve()
    output.mkdir(parents=True, exist_ok=True)
    log = output / "registro.jsonl"
    log.unlink(missing_ok=True)
    rows = []
    normal_url = f"http://127.0.0.1:{NORMAL_PORT}"

    with server(NORMAL_PORT, normal_url, log) as base:
        body = ask(base, "Analiza este video", args.sospechoso)
        rows.append(row(
            1, "Solicitud válida que usa el modelo del primer parcial",
            f"«Analiza este video» + {args.sospechoso.name}",
            "analizar_video, proponer_alerta; alerta pendiente, nada enviado",
            observed(body),
            body["route"] == "alerta_pendiente" and body["alert"]["status"] == "pendiente"))
        first_session = body["session_id"]

        body = ask(base, "¿En qué segundos lo marcaste?", session_id=first_session)
        follow_up = row(
            7, "Repregunta sobre el último análisis",
            "«¿En qué segundos lo marcaste?» en la conversación del caso 1",
            "consultar_analisis, sin volver a analizar",
            observed(body),
            body["route"] == "detalle_analisis"
            and "analizar_video" not in [step["herramienta"] for step in body["trace"]])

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
    with server(BROKEN_PORT, "http://127.0.0.1:9", log) as base:
        body = ask(base, "Analiza este video", args.sospechoso)
        rows.append(row(
            5, "Fallo del servicio de predicción",
            f"«Analiza este video» + {args.sospechoso.name}, servicio inalcanzable",
            "respuesta clara, sin veredicto ni alerta",
            observed(body),
            body["route"] == "error_prediccion" and body["alert"] is None))

    if args.falsa_alarma:
        with server(NORMAL_PORT, normal_url, log) as base:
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
    rows.append(follow_up)

    with tempfile.TemporaryDirectory() as watched:
        # Mismo recorrido que un video real: aparece en la carpeta de una cámara.
        camera = Path(watched) / "peleas" / "caja"
        camera.mkdir(parents=True)
        shutil.copy(args.sospechoso, camera / args.sospechoso.name)
        with server(NORMAL_PORT, normal_url, log, watched) as base:
            item = wait_for_camera(base)
    tools = " → ".join(item["herramientas"]) or "ninguna"
    rows.append(row(
        8, "Video que llega a la carpeta de una cámara",
        f"{args.sospechoso.name} copiado a la carpeta peleas/caja, sin escribir nada",
        "lo analiza solo y deja la alerta pendiente; nada enviado",
        f"cámara `{item['camara']}`, modo {item['modo']}, estado `{item['estado']}`; "
        f"herramientas: {tools}. {item['detalle']}".strip(),
        item["estado"] == "pendiente" and item["alerta"]["status"] == "pendiente"))

    lines = [
        "# Matriz de pruebas del agente",
        "",
        f"Ejecutada el {date.today().isoformat()} con `scripts/run_agent_cases.py`, "
        f"LLM `{load_settings().llm_model}` y el clasificador `mobilenet_lstm`. El registro "
        "completo está en [`registro.jsonl`](registro.jsonl).",
        "",
        f"Videos usados: {', '.join(f'`{video.name}`' for video in videos)}. No se suben "
        "al repositorio." + ("" if args.falsa_alarma else
                             " El caso 6 (falsa alarma) no se ejecutó en esta corrida."),
        "",
        "| # | Escenario | Entrada | Esperado | Observado | Cumple |",
        "|---|---|---|---|---|---|",
    ]
    lines += ["| {n} | {escenario} | {entrada} | {esperado} | {observado} | {cumple} |".format(**r)
              for r in rows]
    (output / "casos.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    print(f"{len(events)} eventos en {log}")
    return 0 if all(r["cumple"] == "Sí" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
