"""Process records with bounded concurrency, retries, and per-item failures."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Result:
    index: int
    value: dict[str, str] | None
    error: str | None


def call_with_retry(
    operation: Callable[[], T],
    retryable: Callable[[Exception], bool],
    *,
    attempts: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Retry temporary failures only, with a fixed attempt budget."""
    if attempts < 1:
        raise ValueError("attempts must be positive.")
    for attempt in range(attempts):
        try:
            return operation()
        except Exception as error:
            if attempt == attempts - 1 or not retryable(error):
                raise
            sleep(random.uniform(0, min(4.0, 0.5 * 2 ** attempt)))
    raise RuntimeError("No attempt was made.")


def is_retryable_openai(error: Exception) -> bool:
    from openai import APIConnectionError, APIStatusError

    if isinstance(error, APIConnectionError):
        return True
    if not isinstance(error, APIStatusError):
        return False
    if error.status_code == 429 and error.code in {"insufficient_quota", "billing_hard_limit_reached"}:
        return False
    return error.status_code in {408, 429, 500, 502, 503, 504}


def process_batch(
    records: Iterable[str],
    worker: Callable[[str], dict[str, str]],
    *,
    workers: int = 3,
) -> list[Result]:
    """Limit parallel I/O and keep outputs in the same order as the inputs."""
    if workers < 1:
        raise ValueError("workers must be positive.")

    def process_one(item: tuple[int, str]) -> Result:
        index, text = item
        try:
            if not text.strip():
                raise ValueError("The record is blank.")
            return Result(index, worker(text), None)
        except Exception as error:
            # Keep the exception type rather than echoing raw provider text.
            return Result(index, None, type(error).__name__)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(process_one, enumerate(records)))


def make_summarizer(client, model: str) -> Callable[[str], dict[str, str]]:
    from pydantic import BaseModel

    class Summary(BaseModel):
        category: Literal["question", "issue", "other"]
        summary: str

    def summarize(text: str) -> dict[str, str]:
        response = call_with_retry(
            lambda: client.responses.parse(
                model=model,
                instructions="Classify the input record and summarize it in one short sentence.",
                input=text,
                text_format=Summary,
            ),
            is_retryable_openai,
        )
        if response.status != "completed" or response.output_parsed is None:
            raise ValueError("No usable summary was returned.")
        return response.output_parsed.model_dump()

    return summarize


def demo_worker(text: str) -> dict[str, str]:
    category = "question" if text.rstrip().endswith("?") else "other"
    return {"category": category, "summary": text.strip()[:80]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, help="UTF-8 JSON array of strings")
    parser.add_argument("--model", help="Categorize and summarize with OpenAI")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    records = json.loads(args.file.read_text(encoding="utf-8")) if args.file else [
        "Where can I download my receipt?", "", "The appointment is confirmed.",
    ]
    if not isinstance(records, list) or any(not isinstance(text, str) for text in records):
        parser.error("Expected a JSON array of strings.")

    if args.model:
        from openai import OpenAI

        # The application owns retries here; disable the SDK's automatic retries.
        with OpenAI(timeout=20.0, max_retries=0) as client:
            results = process_batch(records, make_summarizer(client, args.model), workers=args.workers)
    else:
        results = process_batch(records, demo_worker, workers=args.workers)

    print(json.dumps([asdict(result) for result in results], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
