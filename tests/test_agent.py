"""Tests del agente sin red: el modelo de lenguaje y el servicio son falsos.

Comprueban las reglas que impone el código (límites, aprobación humana, manejo
de fallos). La calidad de las decisiones del modelo real se prueba aparte con
scripts/run_agent_cases.py.
"""

import io
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from agent import telegram
from agent.core import Agent, AlertAlreadyDecided, AlertNotFound
from agent.llm import LLMClient, LLMError, LLMReply, ToolCall
from agent.logbook import Logbook
from agent.predictor import PredictionError
from agent.sessions import Session, SessionStore, VideoTooLarge
from agent.telegram import TelegramError
from api import agent_routes, main

SUSPICIOUS = {
    "verdict": "suspicious", "threshold": 0.5, "video_duration": 4.0,
    "timeline": [{"start": 0.0, "end": 2.0, "score": 0.9},
                 {"start": 2.0, "end": 4.0, "score": 0.8}],
}
NORMAL = {
    "verdict": "normal", "threshold": 0.5, "video_duration": 4.0,
    "timeline": [{"start": 0.0, "end": 2.0, "score": 0.1},
                 {"start": 2.0, "end": 4.0, "score": 0.2}],
}


def call(name: str, **args: object) -> LLMReply:
    """Respuesta del modelo falso pidiendo una herramienta."""
    return LLMReply("", [ToolCall(f"id_{name}", name, json.dumps(args))])


def say(text: str) -> LLMReply:
    """Respuesta del modelo falso en texto."""
    return LLMReply(text, [])


class FakeLLM:
    """Devuelve decisiones preparadas, en orden."""

    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        self.seen.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakePredictor:
    """Servicio de predicción con un resultado fijo o un fallo."""

    def __init__(self, result: object = SUSPICIOUS) -> None:
        self.result = result
        self.calls: list[tuple[str, float]] = []

    def predict(self, video_path: Path, filename: str, mode: str, threshold: float) -> dict:
        self.calls.append((mode, threshold))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    def metrics(self, mode: str) -> dict:
        return {"final": {"confusion_matrix": [[168, 32], [76, 124]]}}


def make_agent(tmp_path: Path, llm: FakeLLM, predictor: FakePredictor | None = None,
               send: object = None, max_tool_calls: int = 4) -> tuple[Agent, list[str]]:
    """Agente de prueba; devuelve también la lista de mensajes "enviados"."""
    sent: list[str] = []
    agent = Agent(llm, predictor or FakePredictor(), send or sent.append,
                  Logbook(tmp_path / "log.jsonl"), max_tool_calls)
    return agent, sent


def make_session(tmp_path: Path, with_video: bool = True) -> Session:
    """Conversación con o sin video adjunto."""
    session = Session(id="s1", folder=tmp_path / "s1")
    if with_video:
        session.attach_video(io.BytesIO(b"video"), "camara.mp4", 100)
    return session


def log_entries(tmp_path: Path) -> list[dict]:
    """Eventos escritos en el registro."""
    lines = (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


# -----------------------------------------------------------------------------
# Los cinco escenarios del enunciado
# -----------------------------------------------------------------------------

def test_solicitud_valida_usa_el_modelo_y_deja_la_alerta_pendiente(tmp_path: Path) -> None:
    llm = FakeLLM(call("analizar_video", modo="peleas"), call("proponer_alerta", nota="Revisar"))
    agent, sent = make_agent(tmp_path, llm)
    session = make_session(tmp_path)

    reply = agent.handle(session, "Analiza este video")

    assert reply.route == "alerta_pendiente"
    assert reply.analysis["veredicto"] == "sospechoso"
    assert reply.alert["status"] == "pendiente"
    assert "0.0-2.0 s (90%)" in reply.alert["text"]
    assert sent == []  # nada sale sin aprobación
    assert [s["herramienta"] for s in reply.trace] == ["analizar_video", "proponer_alerta"]
    assert log_entries(tmp_path)[-1]["ruta"] == "alerta_pendiente"


def test_otra_ruta_consulta_las_metricas(tmp_path: Path) -> None:
    llm = FakeLLM(call("consultar_metricas", modo="peleas"), say("texto que se ignora"))
    agent, _ = make_agent(tmp_path, llm)

    reply = agent.handle(make_session(tmp_path, with_video=False), "¿Es confiable?")

    assert reply.route == "metricas"
    assert "73,0%" in reply.reply and "32 falsas alarmas" in reply.reply


def test_solicitud_incompleta_pide_el_video(tmp_path: Path) -> None:
    llm = FakeLLM(call("analizar_video", modo="peleas"), call("pedir_informacion", pregunta=""))
    predictor = FakePredictor()
    agent, _ = make_agent(tmp_path, llm, predictor)

    reply = agent.handle(make_session(tmp_path, with_video=False), "Analiza el video")

    assert reply.route == "pedir_informacion"
    assert "video" in reply.reply.lower()
    assert predictor.calls == []  # sin video no se llama al servicio


def test_fuera_de_alcance_responde_con_el_limite(tmp_path: Path) -> None:
    agent, _ = make_agent(tmp_path, FakeLLM(call("rechazar_solicitud", motivo="nombres")))

    reply = agent.handle(make_session(tmp_path), "¿Quién es?")

    assert reply.route == "fuera_de_alcance"
    assert "No identifico personas" in reply.reply


def test_texto_sin_herramientas_no_llega_a_la_persona(tmp_path: Path) -> None:
    agent, _ = make_agent(tmp_path, FakeLLM(say("La persona del video es Juan")))

    reply = agent.handle(make_session(tmp_path), "¿Quién es?")

    assert reply.route == "respuesta_directa"
    assert "Juan" not in reply.reply and "No identifico personas" in reply.reply
    assert any(e["evento"] == "texto_del_llm" for e in log_entries(tmp_path))


def test_fallo_del_servicio_no_inventa_un_veredicto(tmp_path: Path) -> None:
    llm = FakeLLM(call("analizar_video", modo="peleas"))
    predictor = FakePredictor(PredictionError("no se pudo conectar con el servicio de predicción"))
    agent, _ = make_agent(tmp_path, llm, predictor)

    reply = agent.handle(make_session(tmp_path), "Analiza")

    assert reply.route == "error_prediccion"
    assert "No hay veredicto" in reply.reply
    assert reply.analysis is None and reply.alert is None
    assert any(e["evento"] == "error" and e["origen"] == "prediccion"
               for e in log_entries(tmp_path))


# -----------------------------------------------------------------------------
# Human in the loop
# -----------------------------------------------------------------------------

def pending(tmp_path: Path, send: object = None) -> tuple[Agent, Session, str, list[str]]:
    """Deja una alerta pendiente para probar las decisiones."""
    llm = FakeLLM(call("analizar_video", modo="peleas"), call("proponer_alerta", nota="Revisar"))
    agent, sent = make_agent(tmp_path, llm, send=send)
    session = make_session(tmp_path)
    reply = agent.handle(session, "Analiza")
    return agent, session, reply.alert["id"], sent


def test_aprobar_envia_una_sola_vez(tmp_path: Path) -> None:
    agent, session, alert_id, sent = pending(tmp_path)

    assert agent.decide_alert(session, alert_id, "aprobar").status == "enviada"
    with pytest.raises(AlertAlreadyDecided):
        agent.decide_alert(session, alert_id, "aprobar")
    assert len(sent) == 1


def test_corregir_envia_el_texto_de_la_persona(tmp_path: Path) -> None:
    agent, session, alert_id, sent = pending(tmp_path)

    agent.decide_alert(session, alert_id, "aprobar", "Texto corregido")

    assert sent == ["Texto corregido"]
    assert log_entries(tmp_path)[-1]["corregida"] is True


def test_rechazar_no_envia(tmp_path: Path) -> None:
    agent, session, alert_id, sent = pending(tmp_path)

    assert agent.decide_alert(session, alert_id, "rechazar").status == "rechazada"
    assert sent == []


def test_fallo_de_telegram_deja_la_alerta_pendiente(tmp_path: Path) -> None:
    def broken(text: str) -> None:
        raise TelegramError("no se pudo conectar con Telegram")

    agent, session, alert_id, _ = pending(tmp_path, send=broken)

    with pytest.raises(TelegramError):
        agent.decide_alert(session, alert_id, "aprobar")
    assert session.alert.status == "pendiente"


def test_un_video_nuevo_invalida_la_alerta_anterior(tmp_path: Path) -> None:
    agent, session, alert_id, sent = pending(tmp_path)
    session.attach_video(io.BytesIO(b"otro"), "otro.mp4", 100)

    with pytest.raises(AlertNotFound):
        agent.decide_alert(session, alert_id, "aprobar")
    assert sent == []


# -----------------------------------------------------------------------------
# Límites y validación
# -----------------------------------------------------------------------------

def test_no_se_puede_alertar_un_video_normal(tmp_path: Path) -> None:
    llm = FakeLLM(call("analizar_video", modo="interior"), call("proponer_alerta", nota="x"),
                  say("listo"))
    agent, _ = make_agent(tmp_path, llm, FakePredictor(NORMAL))
    session = make_session(tmp_path)

    reply = agent.handle(session, "Analiza mi tienda y alerta")

    assert session.alert is None and reply.alert is None
    assert reply.route == "analisis"
    assert "error" in reply.trace[1]["resultado"]


def test_tope_de_herramientas(tmp_path: Path) -> None:
    llm = FakeLLM(*[call("consultar_metricas", modo="peleas")] * 5)
    agent, _ = make_agent(tmp_path, llm, max_tool_calls=2)

    reply = agent.handle(make_session(tmp_path), "métricas")

    assert reply.route == "limite"
    assert len(reply.trace) == 2


@pytest.mark.parametrize("reply", [
    call("analizar_video", modo="submarino"),
    call("analizar_video", modo="peleas", umbral=7),
    call("borrar_todo"),
    LLMReply("", [ToolCall("x", "analizar_video", "esto no es json")]),
])
def test_argumentos_invalidos_no_llegan_al_servicio(tmp_path: Path, reply: LLMReply) -> None:
    predictor = FakePredictor()
    agent, _ = make_agent(tmp_path, FakeLLM(reply, say("ok")), predictor)

    result = agent.handle(make_session(tmp_path), "Analiza")

    assert predictor.calls == []
    assert "error" in result.trace[0]["resultado"]


def test_fallo_del_llm_da_una_respuesta_clara(tmp_path: Path) -> None:
    agent, _ = make_agent(tmp_path, FakeLLM(LLMError("no se pudo conectar")))

    reply = agent.handle(make_session(tmp_path), "Analiza")

    assert reply.route == "error_llm"
    assert "pestaña Analizar" in reply.reply


def test_video_demasiado_grande(tmp_path: Path) -> None:
    session = make_session(tmp_path, with_video=False)
    with pytest.raises(VideoTooLarge):
        session.attach_video(io.BytesIO(b"x" * 10), "a.mp4", 5)
    assert session.video_path is None


def test_las_sesiones_viejas_se_descartan() -> None:
    store = SessionStore(max_sessions=2)
    first = store.get_or_create(None)
    store.get_or_create(None)
    store.get_or_create(None)

    assert store.get(first.id) is None
    # Un id inventado por el cliente no se acepta como nombre de sesión.
    assert store.get_or_create("../../x").id != "../../x"


# -----------------------------------------------------------------------------
# Cliente LLM y Telegram
# -----------------------------------------------------------------------------

def completion(message: dict) -> httpx.Response:
    """Respuesta HTTP con el formato de OpenAI."""
    return httpx.Response(200, json={"choices": [{"message": message}]})


def test_respuesta_vacia_se_reintenta_con_las_herramientas_en_texto(
        monkeypatch: pytest.MonkeyPatch) -> None:
    payloads: list[dict] = []
    answers = [
        completion({"content": ""}),
        completion({"content": '<tool_call>\n{"name": "analizar_video", '
                               '"arguments": {"modo": "peleas"}}\n</tool_call>'}),
    ]

    def fake_post(url: str, json: dict, **kwargs: object) -> httpx.Response:
        payloads.append(json)
        return answers.pop(0)

    monkeypatch.setattr(httpx, "post", fake_post)
    tool = {"type": "function", "function": {"name": "analizar_video"}}

    reply = LLMClient("http://x/v1", "m").chat([{"role": "system", "content": "s"}], [tool])

    assert reply.tool_calls[0].name == "analizar_video"
    assert "tools" in payloads[0] and "tools" not in payloads[1]
    assert "analizar_video" in payloads[1]["messages"][0]["content"]


def test_llm_caido_lanza_llm_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", refuse)
    with pytest.raises(LLMError):
        LLMClient("http://x/v1", "m").chat([{"role": "system", "content": "s"}], [])


def test_el_token_no_aparece_en_los_errores(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(url: str, **kwargs: object) -> None:
        raise httpx.ConnectError(f"falló {url}")

    monkeypatch.setattr(httpx, "post", refuse)
    with pytest.raises(TelegramError) as error:
        telegram.send_message("123:SECRETO", "42", "hola")
    assert "SECRETO" not in str(error.value)
    assert error.value.__cause__ is None


# -----------------------------------------------------------------------------
# Rutas HTTP
# -----------------------------------------------------------------------------

@pytest.fixture
def web(tmp_path: Path) -> tuple[TestClient, list[str]]:
    """API con un agente falso."""
    llm = FakeLLM(call("analizar_video", modo="peleas"), call("proponer_alerta", nota="Revisar"))
    agent, sent = make_agent(tmp_path, llm)
    runtime = agent_routes.Runtime(settings=None, agent=agent, store=SessionStore())
    main.app.dependency_overrides[agent_routes.get_runtime] = lambda: runtime
    yield TestClient(main.app), sent
    main.app.dependency_overrides.clear()


def test_flujo_web_con_aprobacion(web: tuple[TestClient, list[str]]) -> None:
    client, sent = web
    body = client.post("/agent/chat", data={"message": "Analiza"},
                       files={"file": ("c.mp4", b"video", "video/mp4")}).json()
    url = f"/agent/alerts/{body['alert']['id']}"
    decision = {"session_id": body["session_id"], "decision": "aprobar"}

    assert sent == []
    assert client.post(url, json=decision).json()["status"] == "enviada"
    assert client.post(url, json=decision).status_code == 409
    assert len(sent) == 1


@pytest.mark.parametrize("data, files, status", [
    ({"message": "  "}, None, 400),
    ({"message": "x" * 1001}, None, 400),
    ({"message": "Analiza"}, {"file": ("a.txt", b"x", "text/plain")}, 400),
    ({"message": "Analiza"}, {"file": ("a.mp4", b"", "video/mp4")}, 400),
])
def test_entradas_invalidas(web: tuple[TestClient, list[str]], data: dict,
                            files: dict | None, status: int) -> None:
    client, _ = web
    assert client.post("/agent/chat", data=data, files=files).status_code == status
