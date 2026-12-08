"""Tests de la captura que acompaña la alerta, sin red."""

import base64
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from agent import telegram
from agent.core import MAX_CAPTION_CHARS, Agent, build_alert_text
from agent.inbox import Inbox
from agent.sessions import Session
from agent.snapshot import MAX_SIDE, capture_frame
from tests.test_agent import FakeLLM, call, make_agent
from tests.test_agent_camaras import decisions, drop_video, make_watcher, run

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE = FIXTURES / "sample_video.mp4"  # 3 s a 30 fps; el rojo sube con cada frame


def decode(jpg: bytes) -> np.ndarray:
    """Imagen BGR a partir de los bytes de un JPEG."""
    return cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)


def pending_alert(tmp_path: Path) -> tuple[Agent, Session, FakeLLM, list[tuple]]:
    """Alerta pendiente sobre un video legible; anota lo que se manda a enviar."""
    sent: list[tuple] = []
    llm = FakeLLM(*decisions())
    agent, _ = make_agent(tmp_path, llm, send=lambda *args: sent.append(args))
    session = Session(id="s1", folder=tmp_path / "s1")
    with SAMPLE.open("rb") as video:
        session.attach_video(video, "camara.mp4", 10 ** 7)
    agent.handle(session, "Analiza")
    return agent, session, llm, sent


# -----------------------------------------------------------------------------
# Recorte del frame
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("second, frame_index", [(0.5, 15), (2.5, 75), (99.0, 89)])
def test_la_captura_es_del_segundo_pedido(second: float, frame_index: int) -> None:
    frame = decode(capture_frame(SAMPLE, second))

    # Margen por la compresión del video y del JPEG.
    assert abs(frame[:, :, 2].mean() - frame_index * 255 / 89) < 10


def test_sin_video_legible_no_hay_captura() -> None:
    assert capture_frame(FIXTURES / "video_corrupto.mp4", 1.0) is None


def test_una_captura_grande_se_reduce(tmp_path: Path) -> None:
    path = tmp_path / "grande.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 1080))
    for _ in range(10):
        writer.write(np.zeros((1080, 1920, 3), dtype=np.uint8))
    writer.release()

    assert decode(capture_frame(path, 0.5)).shape[:2] == (540, MAX_SIDE)


# -----------------------------------------------------------------------------
# La captura en la alerta
# -----------------------------------------------------------------------------

def test_aprobar_envia_el_texto_con_la_captura_que_vio_la_persona(tmp_path: Path) -> None:
    agent, session, llm, sent = pending_alert(tmp_path)
    alert = session.alert
    # El tramo más alto va de 0 a 2 s: la captura es de su centro.
    assert "Captura: segundo 1.0" in alert.text
    assert sent == []

    agent.decide_alert(session, alert.id, "aprobar")

    assert sent == [(alert.text, base64.b64decode(alert.image))]
    # La imagen no pasa por el modelo de lenguaje ni por el registro.
    assert alert.image[:60] not in str(llm.seen)
    log = (tmp_path / "log.jsonl").read_text(encoding="utf-8")
    assert alert.image[:60] not in log and '"captura": true' in log


def test_rechazar_no_envia_la_captura(tmp_path: Path) -> None:
    agent, session, _, sent = pending_alert(tmp_path)

    agent.decide_alert(session, session.alert.id, "rechazar")

    assert sent == []


def test_con_captura_el_texto_debe_caber_al_pie_de_la_foto(tmp_path: Path) -> None:
    agent, session, _, sent = pending_alert(tmp_path)

    with pytest.raises(ValueError):
        agent.decide_alert(session, session.alert.id, "aprobar", "x" * (MAX_CAPTION_CHARS + 1))

    assert sent == [] and session.alert.status == "pendiente"


def test_la_alerta_de_un_video_largo_cabe_al_pie_de_la_foto() -> None:
    segments = [{"inicio_s": 2.0 * i, "fin_s": 2.0 * i + 2, "puntuacion": 0.99}
                for i in range(60)]
    analysis = {"modo": "interior", "umbral": 0.5, "tramos_sobre_umbral": segments}

    text = build_alert_text("v" * 80, analysis, "c" * 60, 1.0)

    assert len(text) <= MAX_CAPTION_CHARS and "y 48 más" in text


def test_la_bandeja_guarda_la_captura_solo_hasta_decidir(tmp_path: Path) -> None:
    sent: list[tuple] = []
    watcher, _, _ = make_watcher(tmp_path, decisions(), send=lambda *args: sent.append(args))
    drop_video(watcher, data=SAMPLE.read_bytes())
    item = run(watcher)
    assert item["alerta"]["image"]

    decided = watcher.inbox.decide(item["id"], "aprobar", None, watcher.agent)

    assert len(sent) == 1 and decode(sent[0][1]) is not None
    assert decided["alerta"]["image"] is None
    assert Inbox(tmp_path / "entrada").get(item["id"])["alerta"]["image"] is None


# -----------------------------------------------------------------------------
# Telegram
# -----------------------------------------------------------------------------

def test_telegram_manda_la_foto_con_el_texto_al_pie(monkeypatch: pytest.MonkeyPatch) -> None:
    posts: list[tuple[str, dict]] = []

    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        posts.append((url, kwargs))
        return httpx.Response(200)

    monkeypatch.setattr(httpx, "post", fake_post)

    telegram.send_message("123:ABC", "42", "hola", b"jpg")
    telegram.send_message("123:ABC", "42", "hola")

    assert posts[0][0].endswith("/sendPhoto")
    assert posts[0][1]["data"] == {"chat_id": "42", "caption": "hola"}
    assert posts[0][1]["files"]["photo"][1] == b"jpg"
    assert posts[1][0].endswith("/sendMessage")
