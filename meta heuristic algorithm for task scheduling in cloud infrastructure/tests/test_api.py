"""API integration tests using httpx.AsyncClient + ASGITransport."""

from __future__ import annotations
import pytest
import httpx
from api.main import app

pytestmark = pytest.mark.anyio

transport = httpx.ASGITransport(app=app)


async def _post(payload: dict) -> httpx.Response:
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post("/api/simulate", json=payload)


async def _get(path: str) -> httpx.Response:
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get(path)


# ---------------------------------------------------------------------------
# Health endpoints
# ---------------------------------------------------------------------------

async def test_health_root():
    r = await _get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


async def test_health_check():
    r = await _get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# /api/simulate: schema invariants
# ---------------------------------------------------------------------------

PAYLOAD = {"tasks": 10, "vms": 3, "iterations": 15, "population": 6, "seed": 42}


async def test_simulate_status_ok():
    r = await _post(PAYLOAD)
    assert r.status_code == 200


async def test_simulate_top_level_keys():
    """All original top-level keys must be present."""
    r = await _post(PAYLOAD)
    data = r.json()
    for key in ("seed", "task_count", "vm_count", "vms", "results", "energy_note"):
        assert key in data, f"missing key: {key}"


async def test_simulate_results_keys():
    """Every result row must contain all original keys."""
    r = await _post(PAYLOAD)
    data = r.json()
    required_original = {
        "algorithm", "makespan_seconds", "load_imbalance_seconds",
        "energy_proxy_joules", "fitness", "vm_completion_times", "assignment",
    }
    for row in data["results"]:
        for key in required_original:
            assert key in row, f"result row missing key: {key}"


async def test_simulate_gap_pct_present():
    """Step 1: gap_pct must be present in every result row."""
    r = await _post(PAYLOAD)
    for row in r.json()["results"]:
        assert "gap_pct" in row
        assert row["gap_pct"] >= 0.0


async def test_simulate_five_algorithms():
    r = await _post(PAYLOAD)
    names = [row["algorithm"] for row in r.json()["results"]]
    assert len(names) == 5
    assert set(names) == {"FCFS", "Round Robin", "Genetic Algorithm", "Particle Swarm", "Hybrid GA-PSO"}


async def test_simulate_deterministic():
    """Same seed must give identical response."""
    r1 = await _post(PAYLOAD)
    r2 = await _post(PAYLOAD)
    assert r1.json() == r2.json()


async def test_simulate_seed_changes_result():
    r1 = await _post({**PAYLOAD, "seed": 42})
    r2 = await _post({**PAYLOAD, "seed": 99})
    fitnesses1 = [row["fitness"] for row in r1.json()["results"]]
    fitnesses2 = [row["fitness"] for row in r2.json()["results"]]
    assert fitnesses1 != fitnesses2


# ---------------------------------------------------------------------------
# Step 5: fitness_mode optional field
# ---------------------------------------------------------------------------

async def test_simulate_fitness_mode_legacy_default():
    """Sending no fitness_mode must behave identically to explicit legacy."""
    r_default = await _post(PAYLOAD)
    r_legacy = await _post({**PAYLOAD, "fitness_mode": "legacy"})
    assert r_default.json() == r_legacy.json()


async def test_simulate_fitness_mode_minmax_valid():
    r = await _post({**PAYLOAD, "fitness_mode": "minmax"})
    assert r.status_code == 200
    data = r.json()
    for key in ("seed", "task_count", "vm_count", "vms", "results", "energy_note"):
        assert key in data


async def test_simulate_invalid_fitness_mode_rejected():
    r = await _post({**PAYLOAD, "fitness_mode": "bogus"})
    assert r.status_code == 422
