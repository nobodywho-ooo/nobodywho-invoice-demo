"""Compare model candidates on the invoice extraction task.

Usage: uv run eval.py --label baseline --repo unsloth/Qwen3.5-2B-GGUF \
    --file Qwen3.5-2B-Q4_K_M.gguf --mmproj mmproj-F16.gguf
"""

import argparse
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

from nobodywho import Chat, Image, Model, Prompt, SamplerPresets

from inference import FIELD_NAMES, SYSTEM_PROMPT, silence_stderr

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
RESULTS_DIR = APP_DIR / "eval_results"
CACHE_DIRS = [
    Path.home() / "Library/Caches/nobodywho/models",
    Path.home() / ".cache/nobodywho/models",
]
REFERENCES = json.loads(s=(DATA_DIR / "invoices.json").read_text(encoding="utf-8"))


def local_path(repo: str, filename: str) -> str:
    for cache_dir in CACHE_DIRS:
        cached = cache_dir / repo / filename
        if cached.exists():
            return str(cached)
    return f"huggingface:{repo}/{filename}"


def disk_size_gb(repo: str, filenames: list[str]) -> float:
    total = 0.0
    for filename in filenames:
        for cache_dir in CACHE_DIRS:
            cached = cache_dir / repo / filename
            if cached.exists():
                total += cached.stat().st_size
                break
    return round(total / 1e9, 2)


def normalize(value: str) -> str:
    return re.sub(pattern=r"\s+", repl=" ", string=value.strip().casefold())


DATE_FORMATS = ["%Y-%m-%d", "%d-%b-%Y", "%d-%B-%Y", "%d/%m/%Y", "%m/%d/%Y", "%d.%m.%Y"]
CURRENCIES = {"$": "usd", "€": "eur", "£": "gbp"}


def parse_date(value: str) -> str | None:
    for date_format in DATE_FORMATS:
        try:
            return (
                datetime.strptime(normalize(value), date_format)
                .replace(tzinfo=UTC)
                .date()
                .isoformat()
            )
        except ValueError:
            continue
    return None


def clean_token(token: str) -> str:
    token = re.sub(
        pattern=r"(?i)\b(tel|phone|email|site|web|website|fax)\s*[:\-]?",
        repl="",
        string=token,
    )
    for symbol, code in CURRENCIES.items():
        token = token.replace(symbol, code)
    return normalize(token).replace("(", "").replace(")", "").strip(",.")


def semantic_match(field: str, predicted: str, expected: str) -> bool:
    if field in ("invoice_date", "due_date"):
        predicted_date = parse_date(predicted)
        expected_date = parse_date(expected)
        if predicted_date and expected_date:
            return predicted_date == expected_date
    predicted_tokens = sorted(
        filter(None, [clean_token(t) for t in predicted.split(",")])
    )
    expected_tokens = sorted(
        filter(None, [clean_token(t) for t in expected.split(",")])
    )
    return predicted_tokens == expected_tokens


def extract(model: Model, image_path: Path, n_ctx: int) -> dict:
    chat = Chat(
        model=model,
        n_ctx=n_ctx,
        sampler=SamplerPresets.greedy(),
        system_prompt=SYSTEM_PROMPT,
        allow_thinking=False,
    )
    response = chat.ask(Prompt(parts=[Image(path=image_path)])).completed().strip()
    del chat
    if response.startswith("```json") and response.endswith("```"):
        response = response.removeprefix("```json").removesuffix("```").strip()
    return json.loads(s=response)


def evaluate(label: str, repo: str, filename: str, mmproj: str, n_ctx: int) -> dict:
    started = time.perf_counter()
    with silence_stderr():
        model = Model(
            model_path=local_path(repo=repo, filename=filename),
            projection_model_path=local_path(repo=repo, filename=mmproj),
        )
    load_seconds = round(time.perf_counter() - started, 1)

    rows, exact_hits, semantic_hits, errors, latencies = [], 0, 0, 0, []
    for document_id, reference in REFERENCES.items():
        image_path = DATA_DIR / f"{document_id}.jpg"
        expected = reference["expected"]
        row = {"document": document_id, "fields": {}}
        inference_started = time.perf_counter()
        try:
            with silence_stderr():
                output = extract(model=model, image_path=image_path, n_ctx=n_ctx)
            latencies.append(time.perf_counter() - inference_started)
        except Exception as error:  # noqa: BLE001
            errors += 1
            row["error"] = str(error)[:200]
            rows.append(row)
            continue

        for field in FIELD_NAMES:
            predicted = output.get(field) or ""
            expected_value = expected.get(field, "")
            exact = predicted == expected_value
            semantic = exact or semantic_match(
                field=field, predicted=predicted, expected=expected_value
            )
            exact_hits += exact
            semantic_hits += semantic
            row["fields"][field] = {
                "expected": expected_value,
                "predicted": predicted,
                "exact": exact,
                "semantic": semantic,
            }
        rows.append(row)

    total_fields = len(REFERENCES) * len(FIELD_NAMES)
    return {
        "label": label,
        "repo": repo,
        "file": filename,
        "mmproj": mmproj,
        "n_ctx": n_ctx,
        "size_gb": disk_size_gb(repo=repo, filenames=[filename, mmproj]),
        "load_seconds": load_seconds,
        "exact_accuracy": round(exact_hits / total_fields, 3),
        "semantic_accuracy": round(semantic_hits / total_fields, 3),
        "failed_documents": errors,
        "mean_latency_seconds": round(sum(latencies) / len(latencies), 3)
        if latencies
        else None,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--file", required=True)
    parser.add_argument("--mmproj", required=True)
    parser.add_argument("--n-ctx", type=int, default=8192)
    args = parser.parse_args()

    result = evaluate(
        label=args.label,
        repo=args.repo,
        filename=args.file,
        mmproj=args.mmproj,
        n_ctx=args.n_ctx,
    )
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{args.label}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    summary = {key: value for key, value in result.items() if key != "rows"}
    print(json.dumps(summary, indent=2))
