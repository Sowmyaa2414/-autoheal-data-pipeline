"""
Edge Case Tests (Rec #12)
==========================
Tests for empty DataFrames, single-row data, all-null columns,
string-only datasets, and extreme outliers.
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd

from core.quality_engine import QualityEngine
from core.healing_engine import HealingEngine
from core.policy_engine import PolicyEngine
from core.learning_engine import LearningEngine


def _pass(name: str):
    print(f"  PASS  {name}")


def _fail(name: str, detail: str):
    print(f"  FAIL  {name}: {detail}")


def test_empty_dataframe():
    """Engine should handle a zero-row DataFrame gracefully."""
    df = pd.DataFrame({"A": pd.Series(dtype="float64"), "B": pd.Series(dtype="str")})
    qe = QualityEngine()
    report = qe.analyze(df, "empty_test")
    assert report["quality_score"] >= 0, "Score should be non-negative"
    assert report["total_records"] == 0
    _pass("Empty DataFrame")


def test_single_row():
    """Single-row data should not crash outlier detection (needs >= 10 rows)."""
    df = pd.DataFrame({"X": [42], "Y": ["hello"]})
    qe = QualityEngine()
    report = qe.analyze(df, "single_row")
    assert report["quality_score"] > 0
    assert len(report.get("issues", [])) == 0  # no issues for 1 clean row
    _pass("Single Row")


def test_all_null_column():
    """A column that is 100% null should be detected as an issue, not crash."""
    df = pd.DataFrame({
        "ok": [1, 2, 3, 4, 5],
        "all_null": [None, None, None, None, None],
    })
    qe = QualityEngine()
    report = qe.analyze(df, "all_null")
    null_issues = [i for i in report["issues"] if i["type"] == "NULL_VALUES" and i["column"] == "all_null"]
    assert len(null_issues) == 1
    assert null_issues[0]["affected_rows"] == 5
    _pass("All-Null Column")


def test_string_only_dataset():
    """No numeric columns — outlier detection should not crash."""
    df = pd.DataFrame({
        "Name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
        "City": ["NYC", "LA", "CHI", "NYC", "LA"],
    })
    qe = QualityEngine()
    report = qe.analyze(df, "string_only")
    assert report["quality_score"] >= 0
    outlier_issues = [i for i in report["issues"] if i["type"] == "OUTLIERS"]
    assert len(outlier_issues) == 0  # no numeric columns to check
    _pass("String-Only Dataset")


def test_extreme_outliers():
    """Very large outliers should not cause overflow."""
    data = list(range(100))
    data[50] = 1e15  # extreme outlier
    data[51] = -1e15
    df = pd.DataFrame({"val": data})
    qe = QualityEngine()
    report = qe.analyze(df, "extreme")
    assert report["quality_score"] >= 0
    outlier_issues = [i for i in report["issues"] if i["type"] == "OUTLIERS"]
    assert len(outlier_issues) > 0
    _pass("Extreme Outliers")


def test_healing_empty_dataframe():
    """HealingEngine should handle an empty DataFrame without errors."""
    df = pd.DataFrame({"A": pd.Series(dtype="float64")})
    le = LearningEngine(persist_path=os.devnull)
    qe = QualityEngine()
    he = HealingEngine(learning_engine=le)
    report = he.run_reflection_loop(df, lambda d: qe.analyze(d, "empty"))
    assert report.final_quality_score >= 0
    assert report.convergence_status in ("fully_converged", "converged", "max_iterations_reached")
    _pass("Healing Empty DataFrame")


def test_healing_single_issue():
    """Test healing a DataFrame with only one issue type."""
    df = pd.DataFrame({"val": [1, 2, None, 4, None, 6, 7, 8, 9, 10]})
    le = LearningEngine(persist_path=os.devnull)
    qe = QualityEngine()
    he = HealingEngine(learning_engine=le)
    report = he.run_reflection_loop(df, lambda d: qe.analyze(d, "single_issue"))
    assert report.healed_df["val"].isnull().sum() == 0
    _pass("Single Issue Healing")


def test_policy_no_numeric():
    """PolicyEngine with sales preset should not crash on non-numeric data."""
    df = pd.DataFrame({"Name": ["A", "B"], "Type": ["X", "Y"]})
    pe = PolicyEngine(dataset_type="sales")
    violations = pe.check_violations(df)
    assert len(violations) == 0
    _pass("Policy No Numeric Columns")


def test_all_duplicates():
    """DataFrame where every row is identical."""
    df = pd.DataFrame({"A": [1, 1, 1, 1, 1], "B": ["x", "x", "x", "x", "x"]})
    qe = QualityEngine()
    report = qe.analyze(df, "all_dupes")
    dup_issues = [i for i in report["issues"] if i["type"] == "DUPLICATES"]
    assert len(dup_issues) == 1
    assert dup_issues[0]["affected_rows"] == 4  # 4 duplicates of the first
    _pass("All Duplicates")


def test_datetime_anomalies():
    """Verify future and ancient dates are detected."""
    df = pd.DataFrame({
        "event_date": pd.to_datetime([
            "2025-01-01", "1800-01-01", "2099-12-31", "2024-06-15",
        ])
    })
    qe = QualityEngine()
    report = qe.analyze(df, "dates")
    date_issues = [i for i in report["issues"] if i["type"] == "DATE_ANOMALY"]
    subtypes = {i["subtype"] for i in date_issues}
    assert "future_date" in subtypes, "Should detect future dates"
    assert "ancient_date" in subtypes, "Should detect ancient dates"
    _pass("Datetime Anomalies")


if __name__ == "__main__":
    print("=" * 60)
    print("  Edge Case Tests (Rec #12)")
    print("=" * 60)
    print()

    tests = [
        test_empty_dataframe,
        test_single_row,
        test_all_null_column,
        test_string_only_dataset,
        test_extreme_outliers,
        test_healing_empty_dataframe,
        test_healing_single_issue,
        test_policy_no_numeric,
        test_all_duplicates,
        test_datetime_anomalies,
    ]

    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            _fail(t.__name__, str(e))
            failed += 1

    print()
    print(f"  Results: {passed} passed, {failed} failed out of {len(tests)}")
    print("=" * 60)
