"""Server-side log of recent analyses (summaries only, no images).

The History page keeps full results with thumbnails in the browser's localStorage. This
endpoint is a lightweight server view of the same activity, useful for demos and debugging.
"""

from collections import deque
from datetime import datetime, timezone
from itertools import count

from fastapi import APIRouter, FastAPI, Request, Response, status

from app.schemas import HistoryResponse

MAX_ENTRIES = 20
router = APIRouter(tags=["history"])
_ids = count(1)


def init_history(app: FastAPI) -> None:
    app.state.history = deque(maxlen=MAX_ENTRIES)


def record_history(app: FastAPI, result: dict) -> None:
    app.state.history.appendleft(
        {
            "id": next(_ids),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": result["model"],
            "total_kcal": result["total_kcal"],
            "item_names": [it["name"] for it in result["items"]],
            "demo_mode": result["demo_mode"],
        }
    )


@router.get("/history", response_model=HistoryResponse)
def get_history(request: Request) -> dict:
    return {"entries": list(request.app.state.history)}


@router.delete("/history", status_code=status.HTTP_204_NO_CONTENT)
def clear_history(request: Request) -> Response:
    request.app.state.history.clear()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
