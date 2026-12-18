"""A fictional evidence pack for the CLI and Streamlit citation audit example."""

from __future__ import annotations

from .citations import CitationAudit, EvidenceItem, EvidencePack, enforce_citations


def example_pack() -> EvidencePack:
    return EvidencePack(items=[
        EvidenceItem("F1", "financial", "Example Co.", "Annual figures", "Revenue",
                     "Revenue rose 12% to $56 million."),
        EvidenceItem("E1", "passage", "Example Co.", "Operations", "Filing excerpt",
                     "Our largest customer postponed an order until June."),
    ])


def example_draft() -> dict:
    return {"thesis": [
        {"text": "Revenue rose 12%.", "citations": ["F1"]},
        {"text": "Revenue rose 21%.", "citations": ["F1"]},
        {"text": "Margins improved.", "citations": ["E9"]},
        {"text": "The largest customer delayed an order.", "citations": ["E1"],
         "quote": "We had a delay in shipments."},
        {"text": "The order moved to June.", "citations": ["E1"],
         "quote": "postponed an order until June"},
    ]}


def run_example() -> tuple[dict, CitationAudit]:
    return enforce_citations(example_draft(), example_pack())


def check_revenue(text: str) -> bool:
    """Run one claim against F1 to demonstrate what a numeric check can miss."""
    pack = example_pack()
    # The interactive example has one source, even when a user types an inline tag.
    financial = EvidencePack(items=[item for item in pack.items if item.id == "F1"])
    cleaned, _ = enforce_citations({"thesis": [{"text": text, "citations": ["F1"]}]}, financial)
    return bool(cleaned["thesis"])


def main() -> None:
    print("Example Co. | Fictional evidence | Offline citation audit\n")
    for item in example_pack().items:
        print(f"[{item.id}] {item.text}")
    print("\nDraft")
    for claim in example_draft()["thesis"]:
        print(f'[{claim["citations"][0]}] {claim["text"]}', end="")
        print(f' Quote: "{claim["quote"]}"' if claim.get("quote") else "")

    memo, audit = run_example()
    print(f"\nKept {audit.claims_kept} of {audit.claims_total} claims")
    for claim in memo["thesis"]:
        print(f'[{claim["citations"][0]}] {claim["text"]}', end="")
        print(f' Quote: "{claim["quote"]}"' if claim["quote"] else "")
    print(f"\nRemoved {len(audit.dropped)} claims")
    for reason in audit.dropped:
        print(reason)
    print(f"Quotes verified: {audit.quotes_verified}. Quotes removed: {audit.quotes_removed}.")

    for draft in ("Revenue rose 56%.", "Revenue growth was -12%.",
                  "Revenue was $56 billion.", "Revenue was $56,000,000."):
        verdict = "passed" if check_revenue(draft) else "failed"
        print(f'Numeric check: "{draft}" {verdict}.')
    counterexample = "Revenue fell 12%."
    status = "passed" if check_revenue(counterexample) else "failed"
    print(f'\nReview limit: "{counterexample}" {status} the check. The source says revenue rose.')
    print("Check the meaning against the original evidence before relying on the memo.")


if __name__ == "__main__":
    main()
