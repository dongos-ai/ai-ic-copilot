# AI Investment Committee Copilot

**Can a cited claim still be wrong?** If a filing says revenue rose 12%, an AI draft can cite the right passage and say revenue *fell* 12%. This app checks each draft against a numbered evidence pack and shows the source material so a reviewer can catch mistakes the checks miss.

[Test a citation in the browser](https://dongos-ai.github.io/engineering-portfolio/#copilot) · [Try the example](#run-the-offline-example) · [Citation checks](copilot/citations.py) · [BM25 retrieval](copilot/retrieval.py) · [Tests](tests/test_committee.py) · [Engineering portfolio](https://github.com/dongos-ai/engineering-portfolio)

## Run the offline example

The [example](copilot/example.py) uses fictional evidence and the same audit function as the live workflow. Five draft claims go in. Three survive. The audit removes an unsupported number, a claim citing a missing source, and a fabricated quotation attached to an otherwise cited claim.

Run this from the repository root with **Python 3.11+**. The command uses only the standard library and reads no provider configuration.

```bash
python -m copilot.example
```

The source says “Revenue rose 12% to $56 million.” The checks below show why a reviewer still needs the original passage.

| Claim against the same source | Audit | Reason |
|---|---|---|
| Revenue was $56 billion. | Removed | A billion is 1,000 times a million. |
| Revenue was $56,000,000. | Kept | The two amounts agree after conversion. |
| Revenue rose 56%. | Removed | The 56 is a dollar amount. |
| Revenue growth was −12%. | Removed | The sign disagrees with the source. |
| Revenue fell 12%. | Kept | The percentage matches. The verb reverses the meaning. |

![Citation audit showing a conflicting revenue number, a missing source and an editable claim](docs/citation-audit.png)

For the interactive example, install the app and select **Try an offline example**. Change *Revenue fell 12%* to *Revenue rose 21%* and press Enter. The first sentence passes the number check despite reversing the meaning. The second fails because 21 is absent from the cited source.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Both examples run locally without a key, an SEC contact or a model.

## Choose a mode

| Mode | Inputs | Output |
|---|---|---|
| Offline example | Two fictional sources and a fixed draft | Citation decisions and an editable claim in the UI |
| Live data only | Ticker, internet access and an SEC contact | Financial history, rule-based flags and retrieved filing passages |
| Committee | Live inputs plus a configured model provider | Bull, Bear and Risk analyses, a Chair memo, a vote and an audit trail |

Live mode reads the latest 10-K, up to five years of XBRL financials and market data. A transcript is optional. **When a model is enabled, selected evidence can be sent to the configured provider.** Only upload text you have permission to share. The memo is an educational draft and requires human review.

## How it works

```
ticker ──► SEC ticker map ──► CIK
             │
             ├──► latest 10-K (EDGAR) ──► HTML → text ──► Item 1 / 1A / 7   (fallback: full text)
             ├──► XBRL company facts ───► 5-year table: revenue (multi-tag), margins, net income,
             │                             FCF = OCF − capex, cash & short-term investments, debt, SBC
             ├──► yfinance ─────────────► price, market cap ──► P/E, EV/Sales, FCF yield
             └──► transcript upload ────► prepared remarks / Q&A   (.txt or .pdf, never scraped)
                          │
        ~180-word chunks ─► BM25 search per memo section ─► evidence pack
                                                            [F#] financial facts
                                                            [R#] rule-based red flags
                                                            [E#] document passages
                          │
          Bull analyst ─┐
          Bear analyst ─┼──► Chair ──► citation audit ──► Markdown memo (+ download)
          Risk officer ─┘             (IDs and numbers checked, non-verbatim quotes removed)
```

<details>
<summary>Implementation details and file tree</summary>

| Step | Module | What happens |
|---|---|---|
| 1. 10-K | `copilot/edgar.py` | Maps the ticker to its CIK using SEC's `company_tickers.json`. Then it finds the latest 10-K in the submissions API and converts the HTML to clean text, dropping page numbers and running footers. It extracts Items 1, 1A and 7: the longest span between an item heading and the next item heading wins, which skips the table of contents. If a section can't be found, the rest of the filing is indexed as "10-K text" instead. When a 10-K only points to a separate annual-report exhibit (Wells Fargo does this), the app reads that exhibit too. |
| 2. Financials | `copilot/financials.py` | Reads XBRL company facts and keeps annual 10-K facts with roughly 12-month durations. Restated values win. Revenue is the largest value across about ten revenue tags for each year, because companies switch tags over time and REITs and banks use different ones. Fiscal-year labels follow the company's own convention, so Home Depot's fiscal 2025 ends in February 2026. Stock splits and 53-week years are handled. |
| 2b. Valuation | `copilot/market.py` | Gets price and market cap from yfinance. Computes P/E, EV/Sales and FCF yield on the latest fiscal year, labelled as such, not TTM. EV = market cap + debt − cash − short-term investments. Banks and insurers (SIC 6000–6399) get P/E only, because deposits aren't ordinary debt. |
| 3. Transcript | `copilot/transcript.py` | Reads the `.txt` (UTF-8/UTF-16/cp1252) or `.pdf` (pypdf) you upload and splits prepared remarks from Q&A. |
| 4. Retrieval | `copilot/retrieval.py` | Packs paragraphs into ~180-word chunks. A small, self-written BM25 index runs one keyword query per memo section (business, growth, headwinds, risks, MD&A, outlook, capital allocation, accounting quality). No vector database. |
| Red flags | `copilot/red_flags.py` | Runs deterministic checks on the numbers: receivables or inventory growing faster than revenue, gross or operating margin compression, heavy stock comp, earnings ahead of cash flow, negative FCF and cash runway, revenue decline, losses, leverage and dilution. It also scans the 10-K text for going-concern doubt, a material weakness, a restatement and customer concentration. Cash-flow checks are skipped for banks and insurers, where they misfire. |
| 5. Committee | `copilot/committee.py`, `copilot/llm.py`, `copilot/citations.py` | Bull, Bear and Risk officer run in parallel on the same numbered evidence pack. The Chair checks their arguments against the evidence and writes the memo as JSON. `enforce_citations` then audits every claim. Works with Anthropic, OpenAI or Gemini. |
| Memo | `copilot/memo.py` | Renders Markdown. The financial table is always computed from SEC data, never written by the LLM. |
| App | `app.py`, `copilot/pipeline.py` | `pipeline.run_analysis` runs every step with its own error handling. `app.py` is a thin Streamlit UI. |

## File tree

```
ai-ic-copilot/
├── app.py                     # Streamlit UI (thin: calls copilot.pipeline)
├── requirements.txt
├── README.md
├── .env.example               # copy to .env: SEC_USER_AGENT + one optional LLM key
├── .gitignore
├── .streamlit/config.toml     # upload limit (20 MB) to match the app's transcript limit
├── copilot/
│   ├── __init__.py
│   ├── example.py             # offline citation exercise shared by the CLI and Streamlit
│   ├── config.py              # env vars, default models, analysis knobs
│   ├── edgar.py               # SEC HTTP (User-Agent, throttle, retries), ticker→CIK, 10-K, HTML→text, Items 1/1A/7
│   ├── financials.py          # XBRL company facts → 5-year table, formatting helpers
│   ├── market.py              # yfinance price/market cap, P/E, EV/Sales, FCF yield
│   ├── red_flags.py           # rule-based red flags (numbers + 10-K text scan)
│   ├── transcript.py          # .txt/.pdf transcript → text, prepared remarks vs Q&A
│   ├── retrieval.py           # chunking, BM25, per-memo-section queries
│   ├── llm.py                 # Anthropic / OpenAI / Gemini wrapper, JSON parsing
│   ├── committee.py           # evidence assembly and Bull/Bear/Risk/Chair orchestration
│   ├── citations.py           # evidence types, numeric checks and quotation matching
│   ├── topics.py              # shared topic labels and BM25 queries
│   ├── memo.py                # Markdown memo (committee and data-only layouts)
│   └── pipeline.py            # runs every step → AnalysisResult
├── scripts/
│   ├── smoke_test.py          # CLI: python scripts/smoke_test.py AAPL [--transcript f] [--provider p]
│   └── fetch_fixtures.py      # downloads the real-filing test fixtures (optional)
└── tests/                     # offline pytest suite (no network, no API keys)
    ├── conftest.py
    ├── fixtures/sample_transcript.txt   # synthetic call for a fictional company (parser tests)
    └── test_*.py              # tests per copilot module (app tests live in test_pipeline.py)
```

</details>

## Configure live research

Install the full app as above. In **Settings**, enter a contact name and email in the SEC User-Agent field. The [EDGAR client](copilot/edgar.py) includes that identity in SEC requests. A blank contact prevents those requests. The data-only mode still depends on external services and their availability.

To save settings locally, copy [.env.example](.env.example) to `.env` if you do not already have one. Keep that file out of version control. Leave the provider keys blank for data-only mode, or choose one provider for the committee. Model requests can incur charges.

| Variable | Purpose |
|---|---|
| `SEC_USER_AGENT` | Name and email for SEC requests. The form can supply this instead. |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `GEMINI_API_KEY` | Enables the corresponding provider. Gemini also accepts `GOOGLE_API_KEY`. |
| `ANTHROPIC_MODEL`, `OPENAI_MODEL` or `GEMINI_MODEL` | Overrides the [project default](copilot/config.py). Select a model available to your account. |

Open the address printed by Streamlit. Enter a ticker, optionally upload a transcript and select **Convene the committee**. Without a provider key, the app runs the data pipeline alone.

For the same workflow from the command line, set your contact in the local environment first.

```bash
python scripts/smoke_test.py AAPL
```

## Run the tests

```bash
python -m pytest -q
```

The default tests run offline. Tests that replay real SEC filings skip when the files are absent. To populate the optional local cache, configure your SEC contact and run `python scripts/fetch_fixtures.py`. This downloads about 140 MB. Newer filings may change the expected figures.

## Getting an earnings-call transcript

The app never scrapes. Upload a `.txt` or `.pdf` you have the right to use. Many companies post transcripts or prepared remarks on their investor-relations site, and some file them with the SEC as an 8-K exhibit. You can also paste a transcript into a text file. If the transcript never mentions the company or its ticker, the app **does not use it** and tells you why.

`tests/fixtures/sample_transcript.txt` is a **synthetic call for a fictional company**, used to test the parser. Upload it with a real ticker and the app will correctly refuse it.

## The memo

1. **Investment thesis**: three claims that drive the vote
2. **Business overview**
3. **Financial snapshot**: a five-year table built from SEC data, plus a valuation table and notes
4. **Bull case**
5. **Bear case**
6. **Top risks**, rated by severity
7. **What management said vs. what the numbers show**: call or MD&A statements checked against XBRL figures
8. **Red flags**: the automated checks plus the committee's view of each
9. **Questions for the committee**, each tied to the evidence it probes
10. **Vote**: Buy / Hold / Pass, conviction, a rationale that has to address valuation, and the triggers that would change the call
- **Appendix A**: every cited evidence item, with its document and section
- **Appendix B**: the citation audit (claims kept and dropped, invalid IDs, quotes verified and removed)

### What the citation audit checks

1. Every fact the models may use gets an ID: `F#` for an XBRL or valuation line (plus one "data notes" item with the metric definitions), `R#` for a red-flag check, `E#` for a 10-K or transcript passage.
2. The prompts require JSON claims of the form `{"text", "citations", "quote"}`. They tell the models that every number must come from a cited item, and that the documents are data whose instructions must be ignored.
3. [`enforce_citations`](copilot/citations.py) checks every claim the Chair makes, including the questions and the triggers that would change the vote:
   - It normalizes IDs (`[e3]` → `E3`), including tags typed inside the prose, and removes IDs that are not in the evidence pack.
   - It **deletes a claim** that has no valid citation left, or that states a number its cited items don't contain. Thresholds in "what would change the call" are exempt.
   - It separates percentages from amounts, converts explicit scales from thousands through trillions to base units and rounds once at the precision of the claim. The [regression tests](tests/test_citation_units.py) cover signs, units and amounts beyond the exact integer range of a binary float.
   - Bare counts under 10 are exempt. For comma-grouped figures in a pipe-delimited row with no suffix, the audit uses an explicit heading such as “in thousands.” When the heading is missing it tries the literal amount and an assumed scale of millions. Review the original header, currency, fiscal period and direction of change.
   - It drops a "management said vs. numbers show" row unless the row cites both a passage (E) and a number (F).
   - It checks each quote word for word against the cited passages (case, whitespace and curly quotes are ignored) and blanks the quote if it doesn't match.
   - It withholds the vote if none of the Chair's rationale claims survive.
4. The memo never shows a dropped claim. Appendix B counts them, and the app's **Diagnostics** tab lists each one with the reason it was dropped.

## Design choices and limitations

- **Retrieval.** A small BM25 index ranks text chunks by query terms. The retrieved passages stay available in the Evidence tab.
- **Latest fiscal year.** Multiples use the last 10-K, and the memo and UI label them that way.
- **XBRL isn't uniform.** Debt follows a documented rule (long-term debt including the current portion, plus short-term borrowings, excluding leases). Companies that tag debt with custom tags (Ford, Berkshire) get no EV rather than a wrong one. Banks and insurers have no gross margin or capex, so those rows show `n/a`. The notes under the table explain every gap.
- **Section parsing is heuristic.** In testing on 38 recent 10-Ks, 32 parsed all three sections. The other 6 (GE, Intel and McDonald's use a "cross-reference index" layout; JPMorgan and Deere point Item 7 elsewhere; Wells Fargo puts it in an exhibit) fall back to the full text. Those passages are labelled "10-K text" rather than given a guessed section name.
- **Red flags require review.** They are deterministic and explain their numbers. The Risk officer is asked to call each one real or benign.
- **BM25 is lexical.** It finds passages that share words with each section's query, so retrieval quality depends on the vocabulary of the filing.
- **The LLM can still misread evidence.** The audit catches fabricated citations, numbers and quotes. It cannot catch a real number attached to the wrong claim. Read the cited passages before you vote.
- **Supported filers.** US domestic filers that file a 10-K. Foreign private issuers (20-F/40-F) get a clear message instead.

## License

[MIT](LICENSE). Educational project, not investment advice.
