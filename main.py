import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from nobodywho import Model

from inference import (
    MODEL_FILENAME,
    MODEL_REPO,
    PROJECTION_FILENAME,
    PROJECTION_REPO,
    inference_haiku,
    inference_nobodywho,
    silence_stderr,
)

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
load_dotenv(dotenv_path=APP_DIR / ".env", override=True)
MODEL_CACHE_DIRS = [
    Path.home() / "Library/Caches/nobodywho/models",
    Path.home() / ".cache/nobodywho/models",
]

REFERENCES = json.loads(s=(DATA_DIR / "invoices.json").read_text(encoding="utf-8"))
DOCUMENTS = [
    {
        "id": document_id,
        "name": f"Invoice {number:02d}",
        "source": REFERENCES[document_id]["source"],
        "image_url": f"/documents/{document_id}.jpg",
    }
    for number, document_id in enumerate(REFERENCES, start=1)
]
DOCUMENTS_BY_ID = {document["id"]: document for document in DOCUMENTS}
METHODS = {
    "nobodywho": {
        "name": "Local AI (NobodyWho)",
        "button": "Extract locally",
        "description": "Runs on this computer",
        "model_name": "Qwen3.5-0.8B",
        "model_url": f"https://huggingface.co/{MODEL_REPO}",
        "provider_name": "Qwen",
        "provider_url": "https://huggingface.co/Qwen",
        "logo": "/static/brand/qwen.webp",
    },
    "haiku": {
        "name": "Cloud AI (Claude Haiku)",
        "button": "Extract with Claude",
        "description": "Sends the invoice to Claude",
        "model_name": "Claude Haiku 4.5",
        "model_url": "https://www.anthropic.com/claude/haiku",
        "provider_name": "Anthropic",
        "provider_url": "https://www.anthropic.com/",
    },
}
model: Model | None = None
model_lock = threading.Lock()


def model_path_for(filename: str, repo: str = MODEL_REPO) -> str:
    for cache_dir in MODEL_CACHE_DIRS:
        cached_path = cache_dir / repo / filename
        if cached_path.exists():
            return str(cached_path)
    return f"huggingface:{repo}/{filename}"


def load_model() -> Model:
    global model

    with model_lock:
        if model is None:
            with silence_stderr():
                model = Model(
                    model_path=model_path_for(filename=MODEL_FILENAME),
                    projection_model_path=model_path_for(
                        filename=PROJECTION_FILENAME, repo=PROJECTION_REPO
                    ),
                )
        return model


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    load_model()
    yield


app = FastAPI(title="Invoice extraction lab", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
app.mount("/documents", StaticFiles(directory=DATA_DIR), name="documents")
templates = Jinja2Templates(directory=APP_DIR / "templates")


def run_local(image_path: Path) -> tuple[dict, dict]:
    loaded_model = load_model()
    with model_lock, silence_stderr():
        return inference_nobodywho(model=loaded_model, image_path=image_path)


def process_method(document: dict, method_id: str) -> tuple[dict, dict]:
    image_path = DATA_DIR / f"{document['id']}.jpg"
    if method_id == "haiku":
        return inference_haiku(image_path=image_path)
    return run_local(image_path=image_path)


async def process_document(document: dict, method_id: str) -> dict:
    try:
        output, metadata = await run_in_threadpool(
            partial(process_method, document=document, method_id=method_id)
        )
        return {"document": document, "output": output, "metadata": metadata}
    except (requests.ConnectionError, requests.Timeout):
        return {
            "document": document,
            "error": "No internet connection. Claude needs internet access to extract this invoice.",
        }
    except Exception as error:  # noqa: BLE001
        return {"document": document, "error": str(error)}


async def process_all_documents(method_id: str) -> tuple[list[dict], dict]:
    started_at = time.monotonic()
    tasks = [
        asyncio.create_task(
            coro=process_document(document=document, method_id=method_id)
        )
        for document in DOCUMENTS
    ]
    results = await asyncio.gather(*tasks)
    completed_results = [result for result in results if "metadata" in result]
    average_price = (
        sum(result["metadata"]["price_usd"] for result in completed_results)
        / len(completed_results)
        if completed_results
        else 0
    )
    return results, {
        "latency_seconds": time.monotonic() - started_at,
        "price_usd": average_price,
        "completed_count": len(completed_results),
    }


@app.get("/health")
async def health() -> dict:
    return {"service": "invoice-demo", "ready": True}


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "documents": DOCUMENTS,
            "methods": METHODS,
            "selected_document": DOCUMENTS[0],
            "document": DOCUMENTS[0],
            "ground_truth": REFERENCES[DOCUMENTS[0]["id"]]["expected"],
        },
    )


@app.get("/preview/{document_id}", response_class=HTMLResponse)
async def preview(request: Request, document_id: str) -> HTMLResponse:
    document = DOCUMENTS_BY_ID.get(document_id, DOCUMENTS[0])
    return templates.TemplateResponse(
        request=request,
        name="preview.html",
        context={
            "document": document,
            "methods": METHODS,
            "ground_truth": REFERENCES[document["id"]]["expected"],
            "clear_results": True,
        },
    )


@app.post("/process/{method_id}", response_class=HTMLResponse)
async def process(request: Request, method_id: str) -> HTMLResponse:
    form = await request.form()
    document = DOCUMENTS_BY_ID.get(str(form.get("document_id", "")))

    if document is None or method_id not in METHODS:
        return templates.TemplateResponse(
            request=request,
            name="method_result.html",
            context={"error": "Select a valid document and method."},
            status_code=400,
        )

    result = await process_document(document=document, method_id=method_id)
    return templates.TemplateResponse(
        request=request,
        name="method_result.html",
        context={"method_id": method_id, **result},
    )


@app.post("/process-all/{method_id}", response_class=HTMLResponse)
async def process_all(request: Request, method_id: str) -> HTMLResponse:
    if method_id not in METHODS:
        return templates.TemplateResponse(
            request=request,
            name="batch_result.html",
            context={"error": "Select a valid method."},
            status_code=400,
        )

    results, metadata = await process_all_documents(method_id=method_id)
    return templates.TemplateResponse(
        request=request,
        name="batch_result.html",
        context={
            "method_id": method_id,
            "results": results,
            "metadata": metadata,
        },
    )
