import base64
import ctypes
import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import requests
from nobodywho import Chat, Image, Model, Prompt, SamplerPresets

MODEL_REPO = "NobodyWho/Qwen_Qwen3.5-0.8B-GGUF"
MODEL_FILENAME = "Qwen_Qwen3.5-0.8B-Q4_K_M-vendor-sampling.gguf"
PROJECTION_REPO = "mradermacher/Qwen3.5-0.8B-GGUF"
PROJECTION_FILENAME = "Qwen3.5-0.8B.mmproj-Q8_0.gguf"
HAIKU_MODEL = "anthropic/claude-haiku-4.5"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

FIELDS = """invoice_number: Exact value printed after Invoice number, Invoice no., or Invoice ID
invoice_date: Date printed next to Invoice Date, not the due date
due_date: Date printed next to Due Date, or an empty string when absent
seller: Company issuing the invoice, not the Buyer or Bill To name
buyer_name: Person or company name in the Buyer or Bill To section, or an empty string when absent
buyer_address: Complete postal address in the Buyer or Bill To section, joined on one line, or an empty string when absent
buyer_phone: Phone number in the Buyer or Bill To section, or an empty string when absent
buyer_email: Email in the Buyer or Bill To section, or an empty string when absent
buyer_website: Website in the Buyer or Bill To section, or an empty string when absent
total: Final amount and currency printed next to TOTAL, not SUB_TOTAL, tax, or an item amount"""

FIELD_NAMES = [
    "invoice_number",
    "invoice_date",
    "due_date",
    "seller",
    "buyer_name",
    "buyer_address",
    "buyer_phone",
    "buyer_email",
    "buyer_website",
    "total",
]
JSON_SCHEMA = {
    "type": "object",
    "properties": {name: {"type": "string"} for name in FIELD_NAMES},
    "required": FIELD_NAMES,
    "additionalProperties": False,
}
SYSTEM_PROMPT = f"""Extract the following from the image:

{FIELDS}

Respond with only a JSON object. Do not include any text outside the JSON."""


@contextmanager
def silence_stderr() -> Iterator[None]:
    stderr = sys.stderr.fileno()
    saved_stderr = os.dup(stderr)
    sys.stderr.flush()
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), stderr)
            yield
            ctypes.CDLL(None).fflush(None)
    finally:
        os.dup2(saved_stderr, stderr)
        os.close(saved_stderr)


def inference_nobodywho(model: Model, image_path: Path) -> tuple[dict, dict]:
    started_at = time.perf_counter()
    chat = Chat(
        model=model,
        n_ctx=2048,
        sampler=SamplerPresets.greedy(),
        system_prompt=SYSTEM_PROMPT,
        allow_thinking=False,
    )
    response = chat.ask(Prompt(parts=[Image(path=image_path)])).completed().strip()
    if response.startswith("```json") and response.endswith("```"):
        response = response.removeprefix("```json").removesuffix("```").strip()
    result = json.loads(s=response)
    del chat
    return result, {
        "latency_seconds": round(time.perf_counter() - started_at, 3),
        "price_usd": 0.0,
    }


def inference_haiku(image_path: Path) -> tuple[dict, dict]:
    started_at = time.perf_counter()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in .env to use Claude.")
    image = base64.b64encode(s=image_path.read_bytes()).decode(encoding="ascii")
    response = requests.post(
        url=OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": HAIKU_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Extract the invoice fields from this image.",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image}"},
                        },
                    ],
                },
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "invoice",
                    "strict": True,
                    "schema": JSON_SCHEMA,
                },
            },
            "provider": {"require_parameters": True},
        },
        timeout=120,
    )
    response.raise_for_status()
    response_data = response.json()
    completion = response_data["choices"][0]["message"]["content"]
    return json.loads(s=completion), {
        "latency_seconds": round(time.perf_counter() - started_at, 3),
        "price_usd": response_data["usage"]["cost"],
    }
