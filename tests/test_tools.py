"""Offline unit tests for tool logic (no network, no API key needed)."""

import datetime as dt

import numpy as np
import pandas as pd

from advisor.tools import career, common, finance, legal, health


def test_calculator_basic_and_safe():
    assert "= 7" in common.calculator.invoke({"expression": "1 + 2 * 3"})
    assert "= 3" in common.calculator.invoke({"expression": "max(1, 3)"})
    assert "failed" in common.calculator.invoke({"expression": "__import__('os').system('ls')"})


def test_resume_match_scores_overlap():
    jd = ("We need a data analyst with SQL, Python, Tableau and stakeholder management. "
          "You will write SQL daily, build Tableau dashboards and present insights to leadership.")
    cv = "Accountant skilled in Excel, SQL and stakeholder management."
    out = career.match_resume_to_job.invoke({"resume_text": cv, "job_description": jd})
    assert "Keyword match score" in out
    assert "sql" in out.split("Covered")[1].split("\n")[0]
    assert "python" in out.split("Missing")[1]


def test_indicators_on_synthetic_uptrend():
    idx = pd.bdate_range("2024-01-01", periods=300)
    close = pd.Series(100 * np.exp(np.linspace(0, 0.5, 300)), index=idx)
    m = finance.compute_indicators(close)
    assert m["total_return"] > 0.6
    assert m["max_drawdown"] == 0
    assert m["trend"].startswith("uptrend")
    assert m["rsi14"] > 70


def test_investment_projection_matches_formula():
    p = finance.project_investment(1000, 100, 12, 1, inflation_pct=0)
    expected = 1000 * 1.01 ** 12 + 100 * ((1.01 ** 12 - 1) / 0.01)
    assert abs(p["future_value"] - expected) < 1e-6
    assert p["contributed"] == 2200


def test_us_holidays_2026():
    h = legal.us_federal_holidays(2026)
    assert dt.date(2026, 11, 26) in h          # Thanksgiving
    assert dt.date(2026, 7, 3) in h            # July 4 is Saturday → observed Friday


def test_deadline_rolls_past_weekend_and_holiday():
    # Served Fri 2026-12-04 + 21 days = Fri 12-25 (Christmas) → Mon 12-28
    due, notes = legal.compute_deadline(dt.date(2026, 12, 4), 21, business_days=False)
    assert due == dt.date(2026, 12, 28)
    assert any("Christmas" in n for n in notes)


def test_bmi():
    out = health.health_metrics_calculator.invoke(
        {"weight_kg": 82, "height_cm": 175, "age": 45, "sex": "male"})
    assert "BMI: 26.8" in out and "overweight" in out and "BMR" in out


def test_tool_argument_validation():
    assert "failed" in finance.get_stock_quote.invoke({"ticker": "AAPL; rm -rf /"})
    assert "failed" in legal.calculate_legal_deadline.invoke({"start_date": "15/12/2026", "days": 21})
    assert "failed" in legal.calculate_legal_deadline.invoke({"start_date": "2026-12-15", "days": 99999})
    assert "failed" in health.lookup_drug_label.invoke({"drug_name": "<script>"})
    assert "failed" in health.health_metrics_calculator.invoke({"weight_kg": 900, "height_cm": 175})
