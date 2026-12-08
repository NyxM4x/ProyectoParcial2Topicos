"""Tests del envío automático de las alertas de cámara, sin red."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent.config import load_settings
from agent.core import AUTO_HEADER, AUTO_NOTE, MAX_CAPTION_CHARS, build_alert_text
from agent.sessions import SessionStore
from agent.telegram import TelegramError
from api import agent_routes, main
from tests.test_agent import NORMAL, FakeLLM, FakePredictor, call, log_entries, make_session, say
from tests.test_agent_camaras import decisions, drop_video, make_watcher, run

# La puntuación máxima del clasificador falso es 0.9.


def test_un_video_muy_claro_se_envia_solo_y_lo_dice(tmp_path: Path) -> None:
    watcher, sent, _ = make_watcher(tmp_path, decisions())
    watcher.auto_send_threshold = 0.9
    drop_video(watcher)

    item = run(watcher)

    assert item["estado"] == "enviada" and "automáticamente" in item["detalle"]
    assert len(sent) == 1 and sent[0].startswith(AUTO_HEADER) and sent[0].endswith(AUTO_NOTE)
    assert item["alerta"]["text"] == sent[0]
    events = [e["evento"] for e in log_entries(tmp_path)]
    # No se registra como si alguien hubiera aprobado.
    assert "envio_automatico" in events and "decision_humana" not in events


@pytest.mark.parametrize("threshold", [None, 0.95])
def test_apagado_o_bajo_el_umbral_la_alerta_espera(tmp_path: Path, threshold: float | None) -> None:
    watcher, sent, _ = make_watcher(tmp_path, decisions())
    watcher.auto_send_threshold = threshold
    drop_video(watcher)

    item = run(watcher)

    assert item["estado"] == "pendiente" and sent == []


def test_un_video_normal_nunca_se_envia(tmp_path: Path) -> None:
    watcher, sent, _ = make_watcher(
        tmp_path, [call("analizar_video", modo="interior"), say("normal")], FakePredictor(NORMAL))
    watcher.auto_send_threshold = 0.5
    drop_video(watcher)

    assert run(watcher)["estado"] == "normal" and sent == []


def test_si_telegram_falla_queda_pendiente_y_se_puede_decidir(tmp_path: Path) -> None:
    attempts: list[str] = []

    def flaky(text: str) -> None:
        attempts.append(text)
        if len(attempts) == 1:
            raise TelegramError("sin red")

    watcher, _, _ = make_watcher(tmp_path, decisions(), send=flaky)
    watcher.auto_send_threshold = 0.9
    drop_video(watcher)
    item = run(watcher)

    assert item["estado"] == "pendiente" and "sin red" in item["detalle"]
    # El borrador conserva su texto normal: quien lo apruebe sí lo habrá mirado.
    assert not item["alerta"]["text"].startswith(AUTO_HEADER)
    watcher.tick()
    assert len(attempts) == 1  # no insiste solo
    assert watcher.inbox.decide(item["id"], "aprobar", None, watcher.agent)["estado"] == "enviada"


def test_una_alerta_ya_decidida_no_se_vuelve_a_enviar(tmp_path: Path) -> None:
    watcher, sent, _ = make_watcher(tmp_path, decisions())
    drop_video(watcher)
    item_id = run(watcher)["id"]
    watcher.inbox.decide(item_id, "rechazar", None, watcher.agent)

    item = watcher.inbox.auto_send(item_id, 0.9, watcher.agent)

    assert item["estado"] == "rechazada" and sent == []


def test_el_agente_no_envia_solo_por_debajo_del_umbral(tmp_path: Path) -> None:
    watcher, sent, _ = make_watcher(tmp_path, decisions())
    session = make_session(tmp_path)
    watcher.agent.handle(session, "Analiza")

    with pytest.raises(ValueError):
        watcher.agent.auto_send(session, 0.95)

    assert sent == [] and session.alert.status == "pendiente"


def test_el_chat_siempre_espera_aprobacion(tmp_path: Path) -> None:
    # Aunque el umbral esté activo para las cámaras, el chat no usa el vigilante.
    watcher, sent, _ = make_watcher(tmp_path, decisions())
    watcher.auto_send_threshold = 0.5
    runtime = agent_routes.Runtime(None, watcher.agent, SessionStore(), watcher.inbox, 0.5)
    main.app.dependency_overrides[agent_routes.get_runtime] = lambda: runtime
    try:
        client = TestClient(main.app)
        reply = client.post("/agent/chat", data={"message": "Analiza"},
                            files={"file": ("v.mp4", b"video", "video/mp4")}).json()
        listing = client.get("/agent/inbox").json()
    finally:
        main.app.dependency_overrides.clear()

    assert reply["alert"]["status"] == "pendiente" and sent == []
    assert listing["envio_automatico_desde"] == 0.5


def test_el_texto_automatico_cabe_al_pie_de_la_foto() -> None:
    segments = [{"inicio_s": 2.0 * i, "fin_s": 2.0 * i + 2, "puntuacion": 0.99}
                for i in range(60)]
    analysis = {"modo": "interior", "umbral": 0.5, "tramos_sobre_umbral": segments}
    text = build_alert_text("v" * 80, analysis, "c" * 60, 1.0)

    extra = len(AUTO_HEADER) + len(AUTO_NOTE)

    assert len(text) + extra < MAX_CAPTION_CHARS


@pytest.mark.parametrize("raw, expected", [("", None), ("  ", None), ("0.9", 0.9), ("1", 1.0)])
def test_el_umbral_se_lee_de_la_variable(
        monkeypatch: pytest.MonkeyPatch, raw: str, expected: float | None) -> None:
    monkeypatch.setenv("WATCH_AUTO_SEND_THRESHOLD", raw)
    assert load_settings().watch_auto_send_threshold == expected


@pytest.mark.parametrize("raw", ["0.2", "90", "nada"])
def test_un_umbral_invalido_se_rechaza(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("WATCH_AUTO_SEND_THRESHOLD", raw)
    with pytest.raises(ValueError):
        load_settings()
