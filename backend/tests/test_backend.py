import os, tempfile
os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/t.db"
os.environ["FRONTEND_DIR"] = "/nonexistent"
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.simulation import ChipSimulator, SCENARIOS
from app.tissues import get_tissue


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def start(c, **kw):
    r = c.post("/api/experiments", json={"autorun": False, "seed": 3, **kw})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_nominal_is_steady():
    sim = ChipSimulator(get_tissue("liver"), seed=1, noise=False)
    act = sim.nominal_actuators()
    for _ in range(300):
        r = sim.step(2, act)
    assert abs(r["ph"] - 7.4) < 0.01 and abs(r["do"] - 4.0) < 0.05 and abs(r["temp"] - 37) < 0.05 and abs(r["flow"] - 60) < 0.5


def test_meta_endpoints(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert "liver" in client.get("/api/tissues").json()
    assert {s["name"] for s in client.get("/api/scenarios").json()} >= set(SCENARIOS)


def test_no_active_experiment_conflict(client):
    client.app  # noqa
    from app.runtime import runtime
    runtime.stop_session()
    assert client.get("/api/status").status_code == 409


def test_normal_run_stays_healthy(client):
    eid = start(client, name="normal", scenario="normal")
    f = client.post("/api/simulation/step?n=300").json()
    assert all(v == "optimal" for v in f["status"].values())
    assert not f["anomaly"]["is_anomaly"]
    assert f["forecast"]["ph"]["values"]


def test_anomaly_detected_and_alerted(client):
    eid = start(client, name="o2", scenario="oxygen_variation", mode="manual")
    client.post("/api/simulation/step?n=400")
    alerts = client.get(f"/api/experiments/{eid}/alerts").json()
    assert any(a["parameter"] == "do" for a in alerts)
    assert any(a["source"] == "ai" for a in alerts)


def test_auto_control_beats_manual(client):
    a = start(client, name="manual", scenario="temperature_spike", mode="manual")
    client.post("/api/simulation/step?n=400"); client.post("/api/experiments/active/stop")
    b = start(client, name="auto", scenario="temperature_spike", mode="auto")
    client.post("/api/simulation/step?n=400"); client.post("/api/experiments/active/stop")
    cmp = client.get(f"/api/experiments/compare?ids={a},{b}").json()
    assert cmp["most_stable"] == b
    assert client.get(f"/api/experiments/{b}/actions").json()


def test_manual_actuator_and_mode(client):
    start(client, name="m", scenario="normal")
    client.post("/api/simulation/step?n=5")
    r = client.post("/api/control/actuators", json={"pump": 100}).json()
    assert r["mode"] == "manual" and r["actuators"]["pump"] == 100
    client.post("/api/simulation/step?n=60")
    assert client.get("/api/status").json()["reading"]["flow"] > 80
    assert client.post("/api/control/mode", json={"mode": "auto"}).json()["mode"] == "auto"


def test_custom_scenario_and_reports(client):
    eid = start(client, name="custom", scenario="normal")
    client.post("/api/simulation/scenario", json={"name": "custom", "params": {"met_mult": 1.5}})
    client.post("/api/simulation/step?n=200")
    client.post("/api/experiments/active/stop")
    s = client.get(f"/api/experiments/{eid}/summary").json()
    assert s["metrics"]["samples"] == 200 and "stability" in s["text"].lower()
    assert client.get(f"/api/experiments/{eid}/report.csv").text.startswith("t,ph,do")
    pdf = client.get(f"/api/experiments/{eid}/report.pdf")
    assert pdf.content[:4] == b"%PDF"


def test_bad_inputs(client):
    assert client.post("/api/experiments", json={"tissue": "brain"}).status_code == 422
    assert client.post("/api/experiments", json={"scenario": "nope"}).status_code == 422
    assert client.get("/api/experiments/9999").status_code == 404


def test_websocket_frame_and_command(client):
    start(client, name="ws")
    client.post("/api/simulation/step?n=3")
    with client.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["type"] == "frame"
        ws.send_json({"cmd": "scenario", "name": "ph_variation"})
        assert ws.receive_json() == {"type": "ack", "cmd": "scenario"}
        ws.send_json({"cmd": "bogus"})
        assert ws.receive_json()["type"] == "error"


def test_autorun_streams_live(client):
    import time
    start_id = client.post("/api/experiments", json={"name": "live", "scenario": "multi_fault", "seed": 5}).json()["id"]
    with client.websocket_connect("/ws/live") as ws:
        ts = [ws.receive_json()["reading"]["t"] for _ in range(3)]
    assert ts == sorted(ts) and len(set(ts)) == 3
    client.post("/api/experiments/active/stop")
    assert client.get(f"/api/experiments/{start_id}").json()["status"] == "stopped"
