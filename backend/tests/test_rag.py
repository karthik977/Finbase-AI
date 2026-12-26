import asyncio
from pathlib import Path

from app.rag import RagService
from app.schemas import ChatMessage
from app.vector_store import VectorStore


class FakeEmbeddingModel:
    class Vector(list):
        def tolist(self):
            return list(self)

    def encode(self, text, normalize_embeddings=True):
        if isinstance(text, list):
            return [self.Vector([1.0, 0.0]) for _ in text]
        if "home loan" in text.lower():
            return self.Vector([0.629, (1 - 0.629**2) ** 0.5])
        if "moon" in text.lower():
            return self.Vector([0.0, 1.0])
        return self.Vector([1.0, 0.0])


def make_service(tmp_path: Path) -> RagService:
    store = VectorStore(tmp_path / "test.sqlite3")
    store.replace_all(
        [
            {
                "id": "loan-policy",
                "source": "sample_5.pdf",
                "title": "Personal Loans",
                "page": 4,
                "section": "4.2 Foreclosure",
                "content": (
                    "Q001: What is the foreclosure charge for a personal loan?\n\n"
                    "According to policy, the applicable foreclosure charge is 3% of "
                    "the outstanding principal plus 18% GST."
                ),
                "embedding": [1.0, 0.0],
            }
        ]
    )
    return RagService(model=FakeEmbeddingModel(), store=store)


def test_answer_returns_the_retrieved_source_and_page(tmp_path):
    result = asyncio.run(make_service(tmp_path).answer("personal loan foreclosure charges"))

    assert result["grounded"] is True
    assert "3%" in result["answer"]
    assert "Q001:" not in result["answer"]
    assert result["citations"][0]["source"] == "sample_5.pdf"
    assert result["citations"][0]["page"] == 4


def test_unsupported_question_abstains_without_citations(tmp_path):
    result = asyncio.run(
        make_service(tmp_path).answer(
            "Does FinBase offer a 30-year home loan?",
            [ChatMessage(role="user", content="What are personal loan foreclosure charges?")],
        )
    )

    assert result["mode"] == "abstain"
    assert result["grounded"] is False
    assert result["citations"] == []


def test_follow_up_retrieval_uses_the_previous_customer_question(tmp_path, monkeypatch):
    service = make_service(tmp_path)
    retrieved_queries = []
    original_retrieve = service.retrieve

    def capture_query(query, top_k=5):
        retrieved_queries.append(query)
        return original_retrieve(query, top_k)

    monkeypatch.setattr(service, "retrieve", capture_query)
    asyncio.run(
        service.answer(
            "What about after 18 months?",
            [ChatMessage(role="user", content="What are personal loan foreclosure charges?")],
        )
    )

    assert retrieved_queries == [
        "What are personal loan foreclosure charges? What about after 18 months?"
    ]


def test_extractive_answer_prefers_the_minimum_deposit_value(tmp_path):
    service = make_service(tmp_path)
    answer = service._extractive_answer(
        "What is the minimum fixed deposit amount?",
        [
            {
                "content": (
                    "The 7-day minimum Fixed Deposit holding period earns zero interest. "
                    "FinBase offers digital Fixed Deposits starting with a minimum deposit "
                    "of I1,000 per booking."
                )
            }
        ],
    )

    assert "I1,000" in answer
    assert "7-day minimum" not in answer


def test_extractive_answer_keeps_the_complete_kyc_document_list(tmp_path):
    service = make_service(tmp_path)
    answer = service._extractive_answer(
        "Which documents are accepted for Video KYC?",
        [
            {
                "content": (
                    "Section 2: Officially Valid Documents Accepted\n\n"
                    "FinBase accepts these 5 identity documents:\n"
                    "1. Aadhaar Card.\n"
                    "2. PAN Card.\n"
                    "3. Indian Passport.\n"
                    "4. Driving License.\n"
                    "5. Voter ID Card.\n"
                    "Section 3: Video KYC Process"
                )
            }
        ],
    )

    assert all(name in answer for name in ["Aadhaar", "PAN", "Passport", "Driving License", "Voter ID"])


def test_extractive_answer_returns_all_savings_rate_tiers(tmp_path):
    service = make_service(tmp_path)
    answer = service._extractive_answer(
        "What is the savings account interest rate?",
        [
            {
                "content": (
                    "Daily Balance Slab Annual Interest Rate (p.a.) Calculation Basis\n\n"
                    "Up to I1,00,000 3.50% p.a. Daily ledger closing balance\n\n"
                    "Above I1,00,000 and up to I10,00,000 6.00% p.a. Incremental balance\n\n"
                    "Above I10,00,000 7.00% p.a. Incremental balance\n\n"
                    "Interest is compounded on a quarterly basis."
                )
            }
        ],
    )

    assert all(rate in answer for rate in ["3.50%", "6.00%", "7.00%"])


def test_extractive_answer_covers_card_fees_and_rewards(tmp_path):
    service = make_service(tmp_path)
    answer = service._extractive_answer(
        "What are the credit card annual fees and cashback benefits?",
        [
            {
                "content": (
                    "1.1 FinBase Neo Credit Card (Lifetime Free)\n\n"
                    "\uFFFD Joining & Renewal Fee: Zero annual fee forever.\n"
                    "\n\uFFFD Rewards & Cashback: Flat 1.0% unlimited cashback.\n\n"
                    "1.2 FinBase Luxe Credit Card (Lifestyle & Travel)\n\n"
                    "\uFFFD Joining & Annual Fee: I999 + 18% GST.\n"
                    "\n\uFFFD Rewards: 2.0% cashback online and 1.0% cashback offline.\n\n"
                    "1.3 FinBase Metal Credit Card (Ultra-Premium)\n\n"
                    "\uFFFD Joining & Annual Fee: I4,999 + 18% GST.\n"
                    "\uFFFD Rewards: 3.5% reward points and 1.5% on other retail categories."
                )
            }
        ],
    )

    assert all(value in answer for value in ["Neo Credit Card", "Luxe Credit Card", "Metal Credit Card"])
    assert "I999" in answer and "I4,999" in answer
    assert "1.0% unlimited cashback" in answer and "2.0% cashback" in answer


def test_card_fee_answer_retrieves_metal_tier_separately(tmp_path, monkeypatch):
    service = make_service(tmp_path)
    question = "What are the credit card annual fees and cashback benefits?"
    general_hit = {
        "source": "sample_3.pdf",
        "title": "Credit Cards",
        "page": 1,
        "section": "Card Tiers",
        "content": (
            "1.1 FinBase Neo Credit Card (Lifetime Free)\n\n"
            "\uFFFD Joining & Renewal Fee: Zero annual fee forever.\n\n"
            "\uFFFD Rewards & Cashback: Flat 1.0% unlimited cashback.\n\n"
            "1.2 FinBase Luxe Credit Card (Lifestyle & Travel)\n\n"
            "\uFFFD Joining & Annual Fee: I999 + 18% GST.\n\n"
            "\uFFFD Rewards: 2.0% cashback online and 1.0% cashback offline."
        ),
        "similarity": 0.8,
        "lexical_score": 0.8,
    }
    metal_hit = {
        **general_hit,
        "page": 2,
        "content": (
            "1.3 FinBase Metal Credit Card (Ultra-Premium)\n\n"
            "\uFFFD Joining & Annual Fee: I4,999 + 18% GST.\n\n"
            "\uFFFD Rewards: 3.5% reward points on flights and hotels."
        ),
    }
    queries = []

    def retrieve(query, top_k=5):
        queries.append(query)
        return [metal_hit] if "Ultra-Premium" in query else [general_hit]

    monkeypatch.setattr(service, "retrieve", retrieve)
    result = asyncio.run(service.answer(question))

    assert any("Ultra-Premium" in query for query in queries)
    assert "I4,999 + 18% GST" in result["answer"]
    assert "3.5% reward points" in result["answer"]
    assert {citation["page"] for citation in result["citations"]} >= {1, 2}
    metal_citation = next(
        citation
        for citation in result["citations"]
        if "Metal Credit Card" in citation["section"]
    )
    assert "I4,999 + 18% GST" in metal_citation["excerpt"]


def test_citation_is_reordered_to_the_chunk_containing_the_answer_value(tmp_path):
    store = VectorStore(tmp_path / "citation.sqlite3")
    store.replace_all(
        [
            {
                "id": "irrelevant-holding",
                "source": "sample_2.pdf",
                "title": "Payments",
                "page": 3,
                "section": None,
                "content": (
                    "The 7-day minimum Fixed Deposit holding period earns zero interest. "
                    "Minimum deposit amount is not listed."
                ),
                "embedding": [1.0, 0.0],
            },
            {
                "id": "minimum-value",
                "source": "sample_1.pdf",
                "title": "Fixed Deposits",
                "page": 1,
                "section": None,
                "content": "Fixed Deposits start with a minimum deposit of I1,000 per booking.",
                "embedding": [1.0, 0.0],
            },
        ]
    )
    service = RagService(model=FakeEmbeddingModel(), store=store)

    result = asyncio.run(service.answer("What is the minimum fixed deposit amount?"))

    assert "I1,000" in result["answer"]
    assert result["citations"][0]["source"] == "sample_1.pdf"
    assert result["citations"][0]["page"] == 1
