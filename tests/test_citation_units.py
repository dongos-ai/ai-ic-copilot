"""Regression cases for magnitude, precision and signs in the offline citation audit."""

import pytest

from copilot.citations import EvidenceItem, EvidencePack, enforce_citations


@pytest.mark.parametrize("source,draft,accept", [
    ("Revenue was $56 million.", "Revenue was $56 billion.", False),
    ("Revenue was $56 million.", "Revenue was $.056B.", True),
    ("Revenue was $56 billion.", "Revenue was $.056B.", False),
    ("The deal was $56 million.", "A $56-million deal.", True),
    ("The deal was $56.", "A $56-million deal.", False),
    ("Revenue was $56\u00a0million.", "Revenue was $56,000,000.", True),
    ("Revenue was $56\u202fmillion.", "Revenue was $56.", False),
    ("Sales (in thousands) | $416,161 | 6%", "Sales were $416.2 billion.", False),
    ("Sales (in thousands) | $416,161 | 6%", "Sales were $416.2 million.", True),
    ("Sales (in millions) | $416,161 | 6%", "Sales were $416,161.", False),
    ("In thousands\nSales | $416,161 | 6%", "Sales were $416.2 billion.", False),
    ("In thousands\nSales | $416,161 | 6%", "Sales were $416.2 million.", True),
    ("In millions\nSales | $416,161 | 6%", "Sales grew 6%.", True),
    ("In thousands\nSales | $416,161 million | 6%", "Sales were $416.2 billion.", True),
    ("Sales were $56 million.", "Sales were $56 billion, or $56M.", False),
    ("Revenue was $56 million.", "Revenue was $56.", False),
    ("Revenue was $56 million.", "Revenue was $56,000,000.", True),
    ("Revenue was $56 million.", "Revenue was $0.056B.", True),
    ("Revenue was $56 million.", "Revenue was $0B.", False),
    ("Revenue was $56,000,000.", "Revenue was $56M.", True),
    ("Revenue was $56,000.", "Revenue was $56 billion.", False),
    ("Net loss was -$12.5 million.", "Net loss was $12.5 million.", False),
    ("Cash flow was $−12.5M.", "Cash flow was -$12,500,000.", True),
    ("Value was $229,181 thousand.", "Value was $229.2 million.", True),
    ("Value was $229,181 thousand.", "Value was $229.1 million.", False),
    ("The fee was $8,779 million.", "The fee was $8.8B.", True),
    ("Value was $1.25 trillion.", "Value was $1,250 billion.", True),
    ("Value was $1.25 trillion.", "Value was $1,250 million.", False),
    ("Value was $1.25 billion.", "Value was $1,250M.", True),
    ("Value was $0.75bn.", "Value was $750 million.", True),
    ("Value was $1K.", "Value was $1,000.", True),
    ("Value was 2 million.", "Value was 2 billion.", False),
    ("Sales grew 12%.", "Sales were $12 million.", False),
    ("Sales were $12 million.", "Sales grew 12%.", False),
    ("Growth was 1,000%.", "Growth was 1%.", False),
    ("The firm has 3 stores.", "Sales were 3 million.", False),
    ("Cash was $9,007,199,254,740,992.", "Cash was $9,007,199,254,740,993.", False),
])
def test_scale_is_part_of_a_cited_quantity(source, draft, accept):
    pack = EvidencePack([EvidenceItem("F1", "financial", "Example", "Annual", "Fact", source)])
    claims = {"thesis": [{"text": draft, "citations": ["F1"]}]}
    cleaned, audit = enforce_citations(claims, pack)
    assert bool(cleaned["thesis"]) is accept
    assert bool(audit.dropped) is not accept
