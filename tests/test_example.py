"""The public demo should run without filings, credentials or a language model."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from copilot import pipeline
from copilot.example import check_revenue, example_draft, main, run_example

ROOT = Path(__file__).resolve().parents[1]


def test_example_uses_the_real_audit():
    memo, audit = run_example()
    assert (audit.claims_total, audit.claims_kept) == (5, 3)
    assert audit.invalid_ids == ["E9"]
    assert (audit.quotes_verified, audit.quotes_removed) == (1, 1)
    assert [claim["text"] for claim in memo["thesis"]] == [
        "Revenue rose 12%.", "The largest customer delayed an order.", "The order moved to June."
    ]
    assert memo["thesis"][1]["quote"] == ""
    assert memo["thesis"][2]["quote"] == "postponed an order until June"
    assert example_draft()["thesis"][3]["quote"] == "We had a delay in shipments."


def test_cli_explains_the_limit(capsys):
    main()
    output = capsys.readouterr().out
    assert "Fictional evidence" in output and "Kept 3 of 5" in output
    assert "Quotes verified: 1. Quotes removed: 1." in output
    assert '"Revenue fell 12%." passed the check' in output


@pytest.mark.parametrize("text,passes", [
    ("Revenue rose 12%.", True),
    ("Revenue rose 21%.", False),
    ("Revenue fell 12%.", True),  # number matches, semantics do not
    ("", False),
])
def test_interactive_check(text, passes):
    assert check_revenue(text) is passes


def test_offline_example_does_not_run_live_research(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Demo invoked the live pipeline")

    monkeypatch.setattr(pipeline, "run_analysis", unexpected)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.button(key="offline_example").click().run()
    assert not app.exception
    assert any(metric.label == "Claims kept" and metric.value == "3 of 5" for metric in app.metric)
    assert any("Passed the citation" in notice.value for notice in app.info)


def test_cli_without_site_packages():
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-E", "-S", "-m", "copilot.example"],
                            cwd=ROOT, capture_output=True, text=True, check=True)
    assert "Kept 3 of 5" in result.stdout
    assert '"Revenue rose 56%." failed' in result.stdout
    assert '"Revenue growth was -12%." failed' in result.stdout
    assert '"Revenue fell 12%." passed' in result.stdout
