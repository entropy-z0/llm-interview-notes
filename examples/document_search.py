"""Read local documents, retrieve chunks, and measure search quality by source."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .starter_rag import DOCS, Passage, search


@dataclass(frozen=True)
class Chunk:
    source: str
    offset: int
    text: str

    @property
    def id(self) -> str:
        return f"{self.source}#{self.offset}"


@dataclass(frozen=True)
class EvalCase:
    question: str
    relevant_sources: frozenset[str]


def chunk_text(source: str, text: str, *, size: int = 500, overlap: int = 80) -> list[Chunk]:
    """Q1: keep offsets into the original text and avoid a duplicate final window."""
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Require size > 0 and 0 <= overlap < size.")
    chunks = []
    for start in range(0, len(text), size - overlap):
        end = min(start + size, len(text))
        part = text[start:end]
        if part.strip():
            chunks.append(Chunk(source, start, part))
        if end == len(text):
            break
    return chunks


def read_documents(directory: Path, *, size: int = 500, overlap: int = 80) -> list[Chunk]:
    if not directory.is_dir():
        raise ValueError("The document path must be a directory.")
    chunks = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            name = path.relative_to(directory).as_posix()
            chunks.extend(chunk_text(name, path.read_bytes().decode("utf-8"), size=size, overlap=overlap))
    return chunks


def rank_sources(question: str, chunks: Sequence[Chunk], *, top_k: int = 3) -> list[Chunk]:
    """Rank chunks, then keep only each source's best-ranked chunk."""
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    by_id = {chunk.id: chunk for chunk in chunks}
    passages = [Passage(chunk.id, chunk.text) for chunk in chunks]
    candidates = search(question, passages, top_k=len(passages))
    seen = set()
    hits = []
    for index_hit in candidates:
        hit = by_id[index_hit.id]
        if hit.source in seen:
            continue
        hits.append(hit)
        seen.add(hit.source)
        if len(hits) == top_k:
            break
    return hits


def measure(
    cases: Iterable[EvalCase],
    retrieve: Callable[[str], Iterable[str]],
    *,
    top_k: int = 3,
) -> dict[str, float | int | None]:
    """Q2: compare ordered source IDs with labeled relevance sets."""
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    hit_sum = recall_sum = reciprocal_sum = 0.0
    answerable = unanswerable = empty_on_unanswerable = 0
    for case in cases:
        found = list(dict.fromkeys(retrieve(case.question)))[:top_k]
        expected = case.relevant_sources
        if not expected:
            unanswerable += 1
            empty_on_unanswerable += int(not found)
            continue

        answerable += 1
        matches = set(found) & expected
        hit_sum += bool(matches)
        recall_sum += len(matches) / len(expected)
        rank = next((i for i, source in enumerate(found, 1) if source in expected), None)
        reciprocal_sum += 1 / rank if rank is not None else 0

    return {
        "top_k": top_k,
        "answerable": answerable,
        "unanswerable": unanswerable,
        "hit_rate_at_k": hit_sum / answerable if answerable else None,
        "recall_at_k": recall_sum / answerable if answerable else None,
        "mrr_at_k": reciprocal_sum / answerable if answerable else None,
        "empty_result_rate_on_unanswerable": (
            empty_on_unanswerable / unanswerable if unanswerable else None
        ),
    }


def read_eval_cases(path: Path) -> list[EvalCase]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Expected a JSON list of evaluation cases.")
    cases = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Each evaluation case must be an object.")
        question, sources = item.get("question"), item.get("relevant_sources")
        if (not isinstance(question, str) or not question.strip() or not isinstance(sources, list)
                or any(not isinstance(source, str) or not source for source in sources)):
            raise ValueError("Each case needs question and a list of relevant_sources.")
        cases.append(EvalCase(question, frozenset(sources)))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, help="Directory containing UTF-8 Markdown or text")
    parser.add_argument("--query", default="cancel booking")
    parser.add_argument("--eval-file", type=Path, help="JSON file with labeled cases")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if args.docs is not None:
        chunks = read_documents(args.docs)
    else:
        chunks = [chunk for doc in DOCS for chunk in chunk_text(doc.id, doc.text)]

    hits = rank_sources(args.query, chunks, top_k=args.top_k)
    print(json.dumps([asdict(chunk) for chunk in hits], ensure_ascii=False, indent=2))

    cases = None
    if args.eval_file is not None:
        cases = read_eval_cases(args.eval_file)
    elif args.docs is None:
        cases = [
            EvalCase("cancel booking", frozenset({"cancel"})),
            EvalCase("receipt", frozenset({"receipt"})),
            EvalCase("volcano", frozenset()),
        ]
    if cases is not None:
        def retrieve(question: str) -> list[str]:
            return [hit.source for hit in rank_sources(question, chunks, top_k=args.top_k)]

        print(json.dumps(measure(cases, retrieve, top_k=args.top_k), indent=2))


if __name__ == "__main__":
    main()
