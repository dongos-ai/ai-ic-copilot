"""Topic titles and search terms shared by retrieval and evidence formatting."""

# One BM25 query per memo section. "kinds" says which documents to search; "k" is how many passages to keep.
# Queries are keyword bags: order and repeats don't matter (tokenize() also merges word forms), so just list
# the vocabulary a good passage for that section would use.
MEMO_QUERIES: dict[str, dict] = {
    "business": {
        "title": "Business overview",
        "kinds": ["business"],
        "k": 4,
        "query": "company designs develops manufactures sells products services customers markets segments "
                 "platform subscription revenue sources distribution channels competition competitive strategy "
                 "brand technology",
    },
    "growth": {
        "title": "Growth drivers (bull case)",
        "kinds": ["mdna", "call_prepared"],
        "k": 4,
        "query": "growth grew increased higher demand strong record expansion new products launch adoption "
                 "customers market share backlog bookings momentum opportunity accelerate revenue sales",
    },
    "headwinds": {
        "title": "Headwinds (bear case)",
        "kinds": ["mdna", "risk", "call_qa"],
        "k": 4,
        "query": "decline decreased lower weakness weaker pressure headwinds slowdown softness competition pricing "
                 "tariffs trade inflation costs uncertain uncertainty adverse impact negative reduced challenges "
                 "delays macroeconomic margin compression",
    },
    "risks": {
        "title": "Top risks",
        "kinds": ["risk"],
        "k": 5,
        "query": "material adverse effect risk depend dependence customers suppliers supply chain competition "
                 "regulation litigation cybersecurity economic conditions demand loss key",
    },
    "financial_performance": {
        "title": "Financial performance",
        "kinds": ["mdna"],
        "k": 4,
        "query": "net sales revenue increased decreased compared prior year gross margin operating income "
                 "operating expenses net income results fiscal percentage primarily driven",
    },
    # The MD&A paragraph that explains operating cash flow (one-off payments, working capital). One passage:
    # the runner-ups on real 10-Ks were unrelated "primarily driven" paragraphs.
    "cash_flow": {
        "title": "Cash flow",
        "kinds": ["mdna"],
        "k": 1,
        "query": "cash flows net cash provided used operating activities increased decreased primarily due driven "
                 "payments working capital partially offset",
    },
    "management_outlook": {
        "title": "Management outlook and guidance",
        "kinds": ["call_prepared", "call_qa"],
        "k": 5,
        "query": "expect outlook guidance next quarter full year fiscal anticipate range approximately midpoint "
                 "raise reiterate revenue margin trends going forward",
    },
    "capital_allocation": {
        "title": "Capital allocation",
        "kinds": ["mdna", "call_prepared"],
        "k": 3,
        "query": "capital allocation share repurchase buyback dividend returned shareholders acquisitions "
                 "capital expenditures debt repayment liquidity cash flow authorization program",
    },
    "accounting_quality": {
        "title": "Accounting quality",
        "kinds": ["mdna", "risk"],
        "k": 3,
        "query": "critical accounting estimates judgment receivables inventory reserves allowance "
                 "impairment goodwill stock-based compensation revenue recognition internal control material "
                 "weakness restatement write-down",
    },
}
