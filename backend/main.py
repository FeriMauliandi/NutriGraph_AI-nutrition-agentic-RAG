import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from langchain_community.cache import SQLiteCache
from langchain_core.globals import set_llm_cache
from langchain_core.messages import RemoveMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Command
from pydantic import BaseModel, Field

import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.agents.graph import build_graph
from src.core.config import settings
from src.database.checkpoints import prune_checkpoints

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _first_interrupt(snapshot):
    if snapshot is None:
        return None
    interrupts = getattr(snapshot, "interrupts", ()) or ()
    if interrupts:
        return interrupts[0]
    for task in getattr(snapshot, "tasks", ()) or ():
        task_interrupts = getattr(task, "interrupts", ()) or ()
        if task_interrupts:
            return task_interrupts[0]
    return None


def _interrupt_question(interrupt_obj) -> str:
    value = getattr(interrupt_obj, "value", None)
    if isinstance(value, dict):
        return str(value.get("question") or "")
    return str(value or "")


def _format_items(items: List[Any]) -> List[str]:
    formatted: List[str] = []
    for item in items:
        if isinstance(item, dict):
            quantity = float(item.get("quantity", 1) or 1)
            name = str(item.get("asli", ""))
            unit = str(item.get("unit") or "").strip()
            if unit:
                formatted.append(f"{quantity:g} {unit} {name}")
            elif quantity > 1:
                formatted.append(f"{quantity:g}x {name}")
            else:
                formatted.append(name)
        else:
            formatted.append(str(item))
    return formatted


def _initial_state(request: "DietRequest") -> Dict[str, Any]:
    """State awal turn baru.

    `RemoveMessage(id=REMOVE_ALL_MESSAGES)` benar-benar mengosongkan channel
    messages (mengirim `[]` saja tidak menghapus karena reducer `add_messages`).
    Field hasil tool lama tidak perlu dihapus: aggregate memfilter berdasarkan
    `turn_id` yang selalu baru.
    """
    return {
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
        "user_input": request.user_input,
        "image_data": request.image_data,
        "intent": "",
        "extracted_items": [],
        "needs_clarification": False,
        "clarification_question": "",
        "clarification_type": "",
        "clarification_rounds": 0,
        "detected_from_image": bool(request.image_data),
        "image_items_confirmed": False,
        "meal_time": "",
        "turn_id": "",
        "pending_tool_calls": [],
        "tool_results": [],
        "nutrition_data": {},
        "nutrition_sources": [],
        "api_success": True,
        "failed_items": [],
        "retry_count": 0,
        "retry_hint": "",
        "literature_context": "",
        "literature_sources": [],
        "analysis": None,
        "final_analysis": "",
        "error_logs": [],
    }


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    os.makedirs(settings.CACHE_DIR, exist_ok=True)
    checkpoint_dir = os.path.dirname(os.path.abspath(settings.CHECKPOINT_DB_PATH))
    os.makedirs(checkpoint_dir, exist_ok=True)
    set_llm_cache(SQLiteCache(database_path=os.path.join(settings.CACHE_DIR, "langchain_cache.db")))

    # Prune sebelum saver dibuka agar tidak berebut lock dengan koneksi async.
    prune_checkpoints(
        db_path=settings.CHECKPOINT_DB_PATH,
        keep_threads=settings.CHECKPOINT_KEEP_THREADS,
    )

    async with AsyncSqliteSaver.from_conn_string(settings.CHECKPOINT_DB_PATH) as saver:
        fastapi_app.state.graph = build_graph(saver)
        logger.info("NutriGraph graph siap dengan AsyncSqliteSaver")
        yield


app = FastAPI(
    title="NutriGraph AI — Dietary Tracker Agent API",
    description="API untuk analisis nutrisi otonom menggunakan LangGraph & Groq",
    version="1.0.0",
    lifespan=lifespan,
)


class DietRequest(BaseModel):
    user_input: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(default="default_user", min_length=1, max_length=128)
    image_data: Optional[str] = None


class DietResponse(BaseModel):
    extracted_items: List[str] = Field(default_factory=list)
    final_analysis: str
    needs_clarification: bool = False
    clarification_question: str = ""
    analysis: Optional[Dict[str, Any]] = None


@app.get("/")
def read_root():
    return {"message": "Dietary Tracker Agent API berjalan dengan lancar! 🚀"}


@app.post("/api/v1/analyze", response_model=DietResponse)
async def analyze_diet(request: DietRequest, http_request: Request):
    graph = http_request.app.state.graph
    config = {"configurable": {"thread_id": request.session_id}}
    logger.info("Request analisis session=%s", request.session_id)

    try:
        snapshot = await graph.aget_state(config)
        pending = _first_interrupt(snapshot)

        if pending is not None:
            # Lanjutkan human-in-the-loop di node clarification yang ter-interrupt.
            await graph.ainvoke(Command(resume=request.user_input), config=config)
        else:
            await graph.ainvoke(_initial_state(request), config=config)

        snapshot = await graph.aget_state(config)
        pending = _first_interrupt(snapshot)
        values = snapshot.values if snapshot else {}

        if pending is not None:
            question = _interrupt_question(pending)
            return DietResponse(
                extracted_items=_format_items(values.get("extracted_items", [])),
                final_analysis=question,
                needs_clarification=True,
                clarification_question=question,
                analysis=None,
            )

        return DietResponse(
            extracted_items=_format_items(values.get("extracted_items", [])),
            final_analysis=values.get("final_analysis", ""),
            needs_clarification=bool(values.get("needs_clarification", False)),
            clarification_question=values.get("clarification_question", ""),
            analysis=values.get("analysis"),
        )

    except Exception as exc:
        logger.exception("Error saat memproses graph untuk session=%s", request.session_id)
        raise HTTPException(
            status_code=500, detail="Terjadi kesalahan internal pada agen AI."
        ) from exc
