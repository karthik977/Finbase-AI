import asyncio
import json
from pathlib import Path
from typing import Any

from app.config import PROJECT_DIR, TOP_K
from app.rag import get_rag_service


DEFAULT_SET = PROJECT_DIR / "evaluation" / "questions.json"


def evaluate(question_file: Path = DEFAULT_SET) -> dict[str, Any]:
    questions = json.loads(question_file.read_text(encoding="utf-8"))
    service = get_rag_service()
    retrieval_hits = answerable = citation_matches = 0
    fact_matches = expected_facts = accurate_answers = 0
    reciprocal_ranks: list[float] = []
    abstention_correct = abstention_total = 0

    for case in questions:
        hits = service.retrieve(case["question"], top_k=TOP_K)
        expected_source = case.get("expected_source")
        should_abstain = case.get("should_abstain", False)
        result = asyncio.run(service.answer(case["question"]))
        if should_abstain:
            abstention_total += 1
            abstained = result["mode"] == "abstain" and not result["citations"]
            abstention_correct += int(abstained)
            print(f"[{'PASS' if abstained else 'CHECK'}] {case['question']} — abstention")
            continue

        answerable += 1
        ranks = [
            index
            for index, hit in enumerate(hits, start=1)
            if hit["source"] == expected_source
        ]
        rank = min(ranks, default=None)
        retrieved = rank is not None
        retrieval_hits += int(retrieved)
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        cited_sources = [citation["source"] for citation in result["citations"]]
        citation_matches += int(bool(cited_sources) and cited_sources[0] == expected_source)
        expected_terms = case.get("expected_answer_terms", [])
        matched_terms = sum(
            term.casefold() in result["answer"].casefold() for term in expected_terms
        )
        expected_facts += len(expected_terms)
        fact_matches += matched_terms
        accurate = bool(expected_terms) and matched_terms == len(expected_terms)
        accurate_answers += int(accurate)
        print(
            f"[{'PASS' if retrieved and accurate else 'CHECK' if retrieved else 'MISS'}] "
            f"{case['question']} — {expected_source}, rank {rank or 'not in top-k'}, "
            f"answer key {matched_terms}/{len(expected_terms)}"
        )

    metrics = {
        "questions": len(questions),
        "answerable_questions": answerable,
        "retrieval_recall_at_k": round(retrieval_hits / answerable, 3) if answerable else 0,
        "mean_reciprocal_rank": round(sum(reciprocal_ranks) / answerable, 3) if answerable else 0,
        "top_1_source_accuracy": round(citation_matches / answerable, 3) if answerable else 0,
        "expected_answer_fact_recall": round(fact_matches / expected_facts, 3) if expected_facts else 0,
        "all_expected_answer_facts_accuracy": (
            round(accurate_answers / answerable, 3) if answerable else 0
        ),
        "unsupported_questions": abstention_total,
        "unsupported_abstention_accuracy": (
            round(abstention_correct / abstention_total, 3) if abstention_total else 0
        ),
        "note": (
            "Answer fact coverage checks expected phrases only; it does not detect extra incorrect "
            "claims. Human review is still required for groundedness and financial-number accuracy."
        ),
    }
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    evaluate()
