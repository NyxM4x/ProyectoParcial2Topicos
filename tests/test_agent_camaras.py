"""Tests de las repreguntas y de la carpeta de cámaras, sin red.

El modelo de lenguaje y el servicio de predicción son falsos; las decisiones del
modelo real se prueban con scripts/run_agent_cases.py.
"""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from agent.config import ROOT, load_settings
from agent.core import AlertAlreadyDecided
from agent.inbox import Inbox
from agent.predictor import PredictionClient, PredictionError
from agent.sessions import SessionStore
from agent.telegram import TelegramError
from agent.watcher import MAX_ATTEMPTS, CameraWatcher
from api import agent_routes, main
from tests.test_agent import (
    NORMAL,
    FakeLLM,
    FakePredictor,
    call,
    log_entries,
    make_agent,
    make_session,
    say,
)


def decisions() -> list:
    """Lo que decide el modelo ante un video sospechoso."""
    return [call("analizar_video", modo="peleas"), call("proponer_alerta")]


# -----------------------------------------------------------------------------
# Repreguntas y redacción de la alerta
# -----------------------------------------------------------------------------

def test_repregunta_responde_sin_volver_a_analizar(tmp_path: Path) -> None:
    llm = FakeLLM(*decisions(), call("consultar_analisis"), say("texto que se ignora"))
    predictor = FakePredictor()
    agent, sent = make_agent(tmp_path, llm, predictor)
    session = make_session(tmp_path)
    alert_id = agent.handle(session, "Analiza").alert["id"]

    reply = agent.handle(session, "¿En qué segundos?")

    assert reply.route == "detalle_analisis"
    assert "0.0-2.0 s (90%)" in reply.reply and "pendiente" in reply.reply
    assert len(predictor.calls) == 1
    # No es un análisis nuevo: la alerta pendiente sigue siendo la misma.
    assert reply.analysis is None and session.alert.id == alert_id
    assert sent == []


def test_la_herramienta_de_repreguntas_solo_se_ofrece_con_analisis(tmp_path: Path) -> None:
    class Recorder(FakeLLM):
        """Anota qué herramientas se ofrecieron en cada llamada."""

        offered: list[list[str]] = []

        def chat(self, messages: list[dict], tools: list[dict]) -> object:
            self.offered.append([tool["function"]["name"] for tool in tools])
            return super().chat(messages, tools)

    llm = Recorder(*decisions(), call("consultar_analisis"), say("ok"))
    agent, _ = make_agent(tmp_path, llm)
    session = make_session(tmp_path)

    agent.handle(session, "Analiza")
    agent.handle(session, "¿En qué segundos?")

    assert "consultar_analisis" not in llm.offered[0]
    assert "consultar_analisis" in llm.offered[2]
    # Con análisis no se manda el historial: solo instrucciones y la pregunta.
    assert [m["role"] for m in llm.seen[2]] == ["system", "user"]


def test_repregunta_sin_analisis_no_inventa(tmp_path: Path) -> None:
    llm = FakeLLM(call("consultar_analisis"), call("pedir_informacion", pregunta=""))
    agent, _ = make_agent(tmp_path, llm)

    reply = agent.handle(make_session(tmp_path, with_video=False), "¿En qué segundo?")

    assert reply.route == "pedir_informacion"
    assert "error" in reply.trace[0]["resultado"]


def test_la_alerta_no_incluye_texto_libre_del_modelo(tmp_path: Path) -> None:
    llm = FakeLLM(call("analizar_video", modo="peleas"),
                  call("proponer_alerta", nota="Posiblemos revisar"))
    agent, _ = make_agent(tmp_path, llm)

    text = agent.handle(make_session(tmp_path), "Analiza").alert["text"]

    assert "Posiblemos" not in text
    assert "Revisar primero: 0.0-2.0 s (90%)" in text
    assert "Cámara:" not in text


@pytest.mark.parametrize("response, retryable", [
    (httpx.ConnectError("refused"), True),
    (httpx.Response(503, json={"detail": "Modelo no disponible"}), True),
    (httpx.Response(413, json={"detail": "Video demasiado largo"}), False),
])
def test_solo_los_fallos_pasajeros_se_reintentan(
        monkeypatch: pytest.MonkeyPatch, response: object, retryable: bool) -> None:
    def fake_request(*args: object, **kwargs: object) -> httpx.Response:
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(httpx, "request", fake_request)
    with pytest.raises(PredictionError) as error:
        PredictionClient("http://x").metrics("peleas")
    assert error.value.retryable is retryable


# -----------------------------------------------------------------------------
# Carpeta de cámaras
# -----------------------------------------------------------------------------

class Clock:
    """Reloj que el test adelanta a mano."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make_watcher(tmp_path: Path, replies: list, predictor: FakePredictor | None = None,
                 send: object = None) -> tuple[CameraWatcher, list[str], Clock]:
    """Vigilante sobre una carpeta temporal."""
    agent, sent = make_agent(tmp_path, FakeLLM(*replies), predictor, send)
    clock = Clock()
    watcher = CameraWatcher(Inbox(tmp_path / "entrada"), agent, clock=clock)
    return watcher, sent, clock


def drop_video(watcher: CameraWatcher, folder: str = "interior/caja",
               name: str = "v.mp4", data: bytes = b"video") -> Path:
    """Copia un video a la carpeta de una cámara."""
    path = watcher.inbox.root / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def run(watcher: CameraWatcher) -> dict:
    """Dos revisiones: la primera lo ve, la segunda lo recibe y lo procesa."""
    watcher.tick()
    watcher.tick()
    return watcher.inbox.items()[0]


def test_la_carpeta_fija_el_modo_y_deja_la_alerta_pendiente(tmp_path: Path) -> None:
    predictor = FakePredictor()
    # El modelo pide "peleas", pero el video está en la carpeta interior.
    watcher, sent, _ = make_watcher(tmp_path, decisions(), predictor)
    source = drop_video(watcher)

    item = run(watcher)

    assert predictor.calls == [("interior", 0.5)]
    assert item["estado"] == "pendiente" and item["camara"] == "caja"
    assert "Cámara: caja" in item["alerta"]["text"]
    assert item["herramientas"] == ["analizar_video", "proponer_alerta"]
    assert sent == []
    assert not source.exists() and watcher.inbox.video_path(item["id"]).is_file()


def test_no_lee_un_video_que_todavia_se_esta_copiando(tmp_path: Path) -> None:
    watcher, _, _ = make_watcher(tmp_path, [])
    path = drop_video(watcher, data=b"mitad")
    watcher.tick()
    path.write_bytes(b"mitad y el resto")

    watcher.tick()

    assert watcher.inbox.items() == [] and path.exists()


def test_video_normal_no_genera_alerta(tmp_path: Path) -> None:
    watcher, _, _ = make_watcher(
        tmp_path, [call("analizar_video", modo="interior"), say("normal")],
        FakePredictor(NORMAL))
    drop_video(watcher, "interior")

    item = run(watcher)

    assert item["estado"] == "normal" and item["alerta"] is None
    assert item["camara"] == ""


def test_si_el_modelo_no_propone_la_alerta_el_video_no_se_pierde(tmp_path: Path) -> None:
    watcher, sent, _ = make_watcher(
        tmp_path, [call("analizar_video", modo="interior"), say("parece sospechoso")])
    drop_video(watcher)

    item = run(watcher)

    assert item["estado"] == "pendiente" and "por el código" in item["detalle"]
    assert any(e["evento"] == "respaldo" for e in log_entries(tmp_path))
    assert sent == []


def test_servicio_caido_deja_el_video_en_cola_y_reintenta(tmp_path: Path) -> None:
    predictor = FakePredictor(PredictionError("servicio caído", retryable=True))
    watcher, _, clock = make_watcher(
        tmp_path, [call("analizar_video", modo="interior"), *decisions()], predictor)
    drop_video(watcher)
    assert run(watcher)["estado"] == "en_cola"

    watcher.tick()  # todavía no pasó la espera
    assert len(predictor.calls) == 1

    predictor.result = FakePredictor().result
    clock.now += watcher.retry_seconds
    watcher.tick()

    assert watcher.inbox.items()[0]["estado"] == "pendiente"


def test_video_rechazado_por_el_servicio_queda_como_error(tmp_path: Path) -> None:
    watcher, _, _ = make_watcher(
        tmp_path, [call("analizar_video", modo="interior")],
        FakePredictor(PredictionError("no se pudo leer el video")))
    drop_video(watcher)

    item = run(watcher)

    assert item["estado"] == "error" and "no se pudo leer" in item["detalle"]


def test_si_el_modelo_nunca_analiza_se_deja_de_insistir(tmp_path: Path) -> None:
    watcher, _, clock = make_watcher(tmp_path, [say("hola")] * MAX_ATTEMPTS)
    drop_video(watcher)
    run(watcher)

    for _ in range(MAX_ATTEMPTS - 1):
        clock.now += watcher.retry_seconds
        watcher.tick()

    item = watcher.inbox.items()[0]
    assert item["estado"] == "error" and item["intentos"] == MAX_ATTEMPTS


def test_la_bandeja_sobrevive_a_un_reinicio(tmp_path: Path) -> None:
    watcher, _, _ = make_watcher(tmp_path, decisions())
    drop_video(watcher)
    pending = run(watcher)
    drop_video(watcher, name="otro.mp4")
    watcher.tick()
    half_done = watcher.ingest()[0]
    watcher.inbox.update(half_done["id"], estado="analizando")

    reopened = Inbox(tmp_path / "entrada")

    assert reopened.get(pending["id"])["estado"] == "pendiente"
    assert reopened.get(half_done["id"])["estado"] == "en_cola"


def test_una_bandeja_danada_se_aparta_sin_borrarla(tmp_path: Path) -> None:
    root = tmp_path / "entrada"
    root.mkdir()
    (root / "bandeja.json").write_text("{roto", encoding="utf-8")

    inbox = Inbox(root)

    assert inbox.items() == []
    assert (root / "bandeja.corrupto").read_text(encoding="utf-8") == "{roto"


def test_decidir_en_la_bandeja_envia_una_sola_vez(tmp_path: Path) -> None:
    watcher, sent, _ = make_watcher(tmp_path, decisions())
    drop_video(watcher)
    item_id = run(watcher)["id"]
    inbox, agent = watcher.inbox, watcher.agent

    assert inbox.decide(item_id, "aprobar", "Corregido", agent)["estado"] == "enviada"
    with pytest.raises(AlertAlreadyDecided):
        inbox.decide(item_id, "aprobar", None, agent)
    assert sent == ["Corregido"]


def test_si_telegram_falla_la_alerta_de_camara_sigue_pendiente(tmp_path: Path) -> None:
    def broken(text: str) -> None:
        raise TelegramError("sin red")

    watcher, _, _ = make_watcher(tmp_path, decisions(), send=broken)
    drop_video(watcher)
    item_id = run(watcher)["id"]

    with pytest.raises(TelegramError):
        watcher.inbox.decide(item_id, "aprobar", None, watcher.agent)
    assert watcher.inbox.get(item_id)["estado"] == "pendiente"


def test_la_carpeta_se_configura_por_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WATCH_DIR", "")
    assert load_settings().watch_dir is None
    monkeypatch.setenv("WATCH_DIR", "entrada")
    assert load_settings().watch_dir == ROOT / "entrada"


# -----------------------------------------------------------------------------
# Rutas HTTP de la bandeja
# -----------------------------------------------------------------------------

@pytest.fixture
def camera_web(tmp_path: Path) -> tuple[TestClient, str, list[str]]:
    """API con un video de cámara ya analizado."""
    watcher, sent, _ = make_watcher(tmp_path, decisions())
    drop_video(watcher)
    item_id = run(watcher)["id"]
    runtime = agent_routes.Runtime(None, watcher.agent, SessionStore(), watcher.inbox)
    main.app.dependency_overrides[agent_routes.get_runtime] = lambda: runtime
    yield TestClient(main.app), item_id, sent
    main.app.dependency_overrides.clear()


def test_bandeja_web_lista_muestra_el_video_y_decide(
        camera_web: tuple[TestClient, str, list[str]]) -> None:
    client, item_id, sent = camera_web

    listing = client.get("/agent/inbox").json()
    assert listing["activa"] and listing["items"][0]["estado"] == "pendiente"
    assert client.get(f"/agent/inbox/{item_id}/video").content == b"video"

    url = f"/agent/inbox/{item_id}"
    assert client.post(url, json={"decision": "rechazar"}).json()["estado"] == "rechazada"
    assert client.post(url, json={"decision": "aprobar"}).status_code == 409
    assert client.post("/agent/inbox/no-existe", json={"decision": "aprobar"}).status_code == 404
    assert client.get("/agent/inbox/no-existe/video").status_code == 404
    assert sent == []


def test_sin_carpeta_la_bandeja_esta_desactivada(tmp_path: Path) -> None:
    agent, _ = make_agent(tmp_path, FakeLLM())
    runtime = agent_routes.Runtime(None, agent, SessionStore())
    main.app.dependency_overrides[agent_routes.get_runtime] = lambda: runtime
    try:
        client = TestClient(main.app)
        assert client.get("/agent/inbox").json() == {"activa": False, "carpeta": None, "items": []}
    finally:
        main.app.dependency_overrides.clear()
