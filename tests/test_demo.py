"""The Streamlit demo runs end to end against a real API server."""
import socket
import threading
import time

import pytest
import uvicorn

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from tests.test_api import client, worker_for  # noqa: E402,F401  (fixture)


@pytest.fixture
def api_url(client, monkeypatch):  # noqa: F811
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(client.app, port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    worker, stop = worker_for(client), threading.Event()

    def work():
        while not stop.is_set():
            worker.run_once() or time.sleep(0.05)

    threading.Thread(target=work, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    monkeypatch.setenv("VITRIN_API_URL", f"http://127.0.0.1:{port}")
    yield
    stop.set()
    server.should_exit = True


def test_demo_renders_and_a_purchase_changes_recommendations(api_url):
    at = AppTest.from_file("../demo/app.py", default_timeout=30).run()
    assert not at.exception and not at.error
    assert [s.value for s in at.subheader][:4] == ["stub", "stub", "History", "Recommended"]
    at.button[0].click().run()
    assert not at.exception
    assert at.success and "processed" in at.success[0].value
    assert {"Before", "After"} <= {s.value for s in at.subheader}


def test_demo_cold_user(api_url):
    at = AppTest.from_file("../demo/app.py", default_timeout=30).run()
    at.text_input[1].set_value("stranger").run()
    assert not at.exception
    assert any("cold-start" in i.value for i in at.info)
