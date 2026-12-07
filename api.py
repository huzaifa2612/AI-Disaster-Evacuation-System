from threading import Lock, RLock
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from data import groups, shelters
from map_data import roads
from state_manager import (
    new_state,
    set_road_status,
    calculate_plan,
    confirm_arrival,
)
from live_state import get_live_snapshot
from qa_service import ask_question

app = FastAPI(
    title="AI Disaster Evacuation & Shelter Allocation System",
    version="0.4.0",
)

STATE_LOCK = RLock()
DOCUMENT_LOCK = Lock()
SIMULATION = new_state(groups, shelters, roads)


class RoadUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    start: str = Field(min_length=1, max_length=20)
    end: str = Field(min_length=1, max_length=20)
    blocked: bool
    expected_version: int = Field(ge=0)


class ArrivalUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    group_id: str = Field(min_length=1, max_length=20)
    expected_version: int = Field(ge=0)


class QARequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    question: str = Field(min_length=1, max_length=500)
    mode: Literal["live", "documents"] = "live"


@app.get("/")
def home():
    return {
        "message": "Disaster simulation API is running",
        "simulation": True,
        "state_url": "/api/state",
        "docs_url": "/docs",
    }


@app.get("/api/state")
def read_state():
    with STATE_LOCK:
        return get_live_snapshot(SIMULATION)


@app.post("/api/roads")
def update_road(update: RoadUpdate):
    with STATE_LOCK:
        if update.expected_version != SIMULATION["version"]:
            raise HTTPException(
                status_code=409,
                detail="State changed. Refresh before updating.",
            )

        try:
            set_road_status(
                SIMULATION,
                update.start.strip().upper(),
                update.end.strip().upper(),
                update.blocked,
                expected_version=update.expected_version,
            )
        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

        return get_live_snapshot(SIMULATION)


@app.post("/api/arrivals")
def record_arrival(update: ArrivalUpdate):
    with STATE_LOCK:
        if update.expected_version != SIMULATION["version"]:
            raise HTTPException(
                status_code=409,
                detail="State changed. Refresh before updating.",
            )

        try:
            calculate_plan(SIMULATION)

            confirm_arrival(
                SIMULATION,
                update.group_id.strip().upper(),
                expected_version=update.expected_version,
            )
        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

        return get_live_snapshot(SIMULATION)


@app.post("/api/ask")
def answer_api(request: QARequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )

    if request.mode == "live":
        with STATE_LOCK:
            return ask_question(
                SIMULATION,
                question,
                mode="live",
            )

    # Low-memory laptop: aik waqt mein aik document request.
    if not DOCUMENT_LOCK.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            detail="Document assistant is busy. Try again shortly.",
        )

    try:
        return ask_question(
            {},
            question,
            mode="documents",
        )
    except (RuntimeError, OSError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail=f"Document service unavailable: {error}",
        ) from error
    finally:
        DOCUMENT_LOCK.release()

@app.get("/dashboard", include_in_schema=False)
def dashboard():
    from pathlib import Path
    from fastapi.responses import FileResponse

    return FileResponse(
        Path(__file__).resolve().parent / "dashboard.html"
    )

@app.get("/api/map")
def read_map():
    from copy import deepcopy
    from astar_routing import positions

    with STATE_LOCK:
        snapshot = get_live_snapshot(SIMULATION)

        return {
            "source": "application_state",
            "simulation": True,
            "version": snapshot["version"],
            "positions": deepcopy(positions),
            "roads": deepcopy(SIMULATION["roads"]),
            "allocations": snapshot["allocations"],
        }        