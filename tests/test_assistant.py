"""The question assistant and the /ask route, with a fake Claude client and fake search (no API key)."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app as api
import assistant

LUBBOCK = "USW00023042"
CHUNK = {"title": "Cotton Heat Stress (AZ1448)", "publisher": "University of Arizona Cooperative Extension",
         "year": "2008", "url": "https://example.org/az1448.pdf", "text": "Heat stress cuts fruit retention."}
FORECAST = {"station_id": LUBBOCK, "station_name": "Lubbock Intl AP", "status": "ok",
            "data_through": "2025-07-14", "forecast_for": "2025-07-15", "forecast_high_f": 101.2,
            "heat_stress": True, "heat_line_f": 93.0, "typical_error_f": 5.87, "model": "PyTorch LSTM"}


class FakeSearch:
    def __init__(self):
        self.queries = []

    def search(self, question, k=3, mode="meaning"):
        self.queries.append(question)
        return [CHUNK] * k


class FakeClient:
    """Records the request; answers like messages.create would."""

    def __init__(self, text="Yes, 101 F is above the heat line [1].", stop_reason="end_turn"):
        self.calls = []
        self.messages = self
        self.reply = SimpleNamespace(stop_reason=stop_reason, content=[
            SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)])

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.reply


def test_ask_sends_forecast_and_numbered_excerpts():
    client, search = FakeClient(), FakeSearch()
    out = assistant.ask("  Will cotton\nbe hurt? ", FORECAST, search, client)
    assert out["question"] == "Will cotton be hurt?"
    assert out["answer"] == "Yes, 101 F is above the heat line [1]."  # thinking block skipped
    assert [s["n"] for s in out["sources"]] == [1, 2, 3, 4]
    call = client.calls[0]
    assert call["model"] == "claude-haiku-5-5"
    text = call["messages"][0]["content"]
    assert "Forecast high tomorrow: 101.2 F" in text and "[1] Cotton Heat Stress" in text
    assert "<question>\nWill cotton be hurt?\n</question>" in text
    assert "101.2" in search.queries[0]


@pytest.mark.parametrize("question", ["", "   ", "x" * 301])
def test_ask_rejects_empty_or_long_questions(question):
    with pytest.raises(assistant.AskError):
        assistant.ask(question, FORECAST, FakeSearch(), FakeClient())


def test_ask_without_forecast_or_after_refusal():
    with pytest.raises(assistant.AskError, match="no forecast"):
        assistant.ask("Hot?", {"status": "no_recent_data"}, FakeSearch(), FakeClient())
    with pytest.raises(assistant.AskError, match="could not answer"):
        assistant.ask("Hot?", FORECAST, FakeSearch(), FakeClient(stop_reason="refusal"))


@pytest.fixture
def fake_assistant(monkeypatch):
    fake = FakeClient()
    monkeypatch.setitem(api._assistant, "search", FakeSearch())
    monkeypatch.setitem(api._assistant, "client", fake)
    return fake


def test_ask_route_uses_newest_forecast(fake_assistant):
    r = TestClient(api.app).post("/ask", json={"question": "Is tomorrow a heat day?", "station": LUBBOCK})
    assert r.status_code == 200
    assert r.json()["forecast"] == api.FORECASTS[LUBBOCK]
    assert r.json()["sources"][0]["title"] == CHUNK["title"]


def test_ask_route_treats_chosen_day_as_today(fake_assistant):
    r = TestClient(api.app).post("/ask", json={"question": "Hot?", "station": LUBBOCK, "date": "2025-07-14"})
    assert r.status_code == 200
    f = r.json()["forecast"]
    assert (f["data_through"], f["forecast_for"]) == ("2025-07-14", "2025-07-15")
    row = api.TEST[(api.TEST["station_id"] == LUBBOCK) & (api.TEST["forecast_for"] == "2025-07-15")]
    assert f["forecast_high_f"] == round(float(row["forecast_high"].iloc[0]), 1)


def test_ask_route_errors(fake_assistant):
    c = TestClient(api.app)
    assert c.post("/ask", json={"question": "Hot?", "station": "NOPE"}).status_code == 404
    assert c.post("/ask", json={"question": "", "station": LUBBOCK}).status_code == 422
    assert c.post("/ask", json={"question": "Hot?", "station": LUBBOCK, "date": "1999-01-01"}).status_code == 404


def test_ask_route_without_key_says_not_set_up(monkeypatch):
    monkeypatch.setitem(api._assistant, "search", FakeSearch())
    monkeypatch.setitem(api._assistant, "client", None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = TestClient(api.app).post("/ask", json={"question": "Hot?", "station": LUBBOCK})
    assert r.status_code == 503
