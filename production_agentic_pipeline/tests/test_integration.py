"""
Integration test for the refactored AutoHeal framework.

Run with:  python tests/test_integration.py
"""

import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import numpy as np


def make_dirty_df() -> pd.DataFrame:
    """Create a sample DataFrame with intentional quality issues."""
    np.random.seed(42)
    n = 200
    df = pd.DataFrame({
        "OrderID": range(1, n + 1),
        "Quantity": [
            None if i % 20 == 0 else (0 if i % 30 == 0 else np.random.randint(1, 100))
            for i in range(n)
        ],
        "UnitPrice": [
            -round(np.random.uniform(5, 50), 2) if i % 25 == 0
            else round(np.random.uniform(5, 500), 2)
            for i in range(n)
        ],
        "Region": [
            None if i % 15 == 0 else np.random.choice(["North", "South", "East"])
            for i in range(n)
        ],
    })
    # Add duplicates
    df = pd.concat([df, df.head(5)], ignore_index=True)
    return df


def test_imports():
    """Verify all modules import without circular-dependency errors."""
    print("1. Testing imports...")
    from core.quality_engine import QualityEngine
    from core.healing_engine import HealingEngine
    from core.policy_engine import PolicyEngine
    from core.learning_engine import LearningEngine
    from storage.database import ProductionDatabase
    from config import Config
    print("   OK - all imports succeed\n")


def test_policy_engine():
    """PolicyEngine detects violations for sales-type data."""
    print("2. Testing PolicyEngine...")
    from core.policy_engine import PolicyEngine

    pe = PolicyEngine(dataset_type="sales")
    rules = pe.get_policies()
    assert len(rules) > 0, "Expected at least one policy rule for 'sales'"

    df = make_dirty_df()
    violations = pe.check_violations(df)
    print(f"   Violations found: {len(violations)}")
    assert len(violations) > 0, "Expected policy violations in dirty data"

    healed = pe.heal_violations(df, violations)
    remaining = pe.check_violations(healed)
    print(f"   Violations after healing: {len(remaining)}")
    assert len(remaining) < len(violations), "Healing should reduce violations"
    print("   OK\n")


def test_quality_engine():
    """QualityEngine produces a weighted quality report."""
    print("3. Testing QualityEngine...")
    from core.quality_engine import QualityEngine
    from core.policy_engine import PolicyEngine

    pe = PolicyEngine("sales")
    qe = QualityEngine(policy_engine=pe)

    df = make_dirty_df()
    report = qe.analyze(df, "test_dataset")

    assert "quality_score" in report, "Report must have quality_score"
    assert "dimension_scores" in report, "Report must have dimension_scores"
    assert "issues" in report, "Report must have issues"
    assert len(report["issues"]) > 0, "Dirty data should have issues"
    assert 0 <= report["quality_score"] <= 100, "Score must be 0-100"

    print(f"   Quality score: {report['quality_score']:.1f}")
    print(f"   Issues: {len(report['issues'])}")
    print(f"   Dimensions: {report['dimension_scores']}")
    print("   OK\n")


def test_learning_engine():
    """LearningEngine tracks strategies and produces rankings."""
    print("4. Testing LearningEngine...")
    from core.learning_engine import LearningEngine

    le = LearningEngine()
    le.log_strategy_result("NULL_VALUES", "fill_median", 5.0, True)
    le.log_strategy_result("NULL_VALUES", "fill_mean", 3.0, True)
    le.log_strategy_result("NULL_VALUES", "fill_ffill", 1.0, True)
    le.log_strategy_result("NULL_VALUES", "fill_mode", -1.0, False)

    ranked = le.get_ranked_strategies("NULL_VALUES")
    assert len(ranked) == 4, f"Expected 4 strategies, got {len(ranked)}"

    best = le.get_preferred_strategy("NULL_VALUES")
    assert best == "fill_median", f"Expected fill_median as best, got {best}"

    summary = le.get_summary()
    assert summary["total_strategies_tracked"] == 4
    assert summary["total_actions_logged"] == 4
    print(f"   Best strategy for NULL_VALUES: {best}")
    print("   OK\n")


def test_healing_engine():
    """HealingEngine runs the full reflection loop and converges."""
    print("5. Testing HealingEngine (reflection loop)...")
    from core.quality_engine import QualityEngine
    from core.healing_engine import HealingEngine
    from core.policy_engine import PolicyEngine
    from core.learning_engine import LearningEngine

    pe = PolicyEngine("sales")
    qe = QualityEngine(policy_engine=pe)
    le = LearningEngine()
    he = HealingEngine(
        learning_engine=le, policy_engine=pe,
        max_iterations=10, min_improvement=0.3, convergence_patience=2,
    )

    df = make_dirty_df()
    initial_report = qe.analyze(df, "test")
    print(f"   Initial score: {initial_report['quality_score']:.1f}, issues: {len(initial_report['issues'])}")

    report = he.run_reflection_loop(df, lambda d: qe.analyze(d, "test"), "test")

    print(f"   Final score:   {report.final_quality_score:.1f}")
    print(f"   Confidence:    {report.confidence_score:.0%}")
    print(f"   Convergence:   {report.convergence_status}")
    print(f"   Iterations:    {len(report.iterations)}")
    print(f"   Issues fixed:  {report.total_issues_fixed}")

    assert report.final_quality_score >= initial_report["quality_score"], \
        "Quality should not decrease after healing"
    assert report.confidence_score >= 0.0, "Confidence must be >= 0"
    assert len(report.iterations) >= 1, "Must have at least one iteration"
    assert report.convergence_status in (
        "fully_converged", "converged", "max_iterations_reached"
    )
    print("   OK\n")


def test_database():
    """ProductionDatabase stores and retrieves data correctly."""
    print("6. Testing ProductionDatabase...")
    from storage.database import ProductionDatabase

    db = ProductionDatabase()
    did = db.store_dataset("test_ds", pd.DataFrame({"a": [1, 2, 3]}))
    assert did == 1

    db.update_dataset_quality_score(did, 95.0, status="COMPLETED")
    summary = db.get_dataset_summary()
    assert len(summary) == 1
    assert summary.iloc[0]["DataQualityScore"] == 95.0

    aid = db.log_agent_action(did, "TestAgent", "TEST", "test action", "COMPLETED")
    actions = db.get_agent_actions(did)
    assert len(actions) == 1

    db.log_strategy("NULL_VALUES", "fill_median", 5.0, True)
    sh = db.get_strategy_history()
    assert len(sh) == 1

    db.log_iteration(did, 1, {"score_before": 80, "score_after": 95})
    il = db.get_iteration_logs(did)
    assert len(il) == 1
    print("   OK\n")


def main():
    print("=" * 60)
    print("AutoHeal Framework — Integration Test Suite")
    print("=" * 60 + "\n")

    test_imports()
    test_policy_engine()
    test_quality_engine()
    test_learning_engine()
    test_healing_engine()
    test_database()

    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
