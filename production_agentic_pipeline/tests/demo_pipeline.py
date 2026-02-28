"""
Full end-to-end demo of the AutoHeal pipeline.
Simulates exactly what the Streamlit UI does, printing every step.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import numpy as np
from config import Config
from core.quality_engine import QualityEngine
from core.healing_engine import HealingEngine
from core.policy_engine import PolicyEngine
from core.learning_engine import LearningEngine
from storage.database import ProductionDatabase


def main():
    print("=" * 70)
    print("  AutoHeal v2.0 — Full End-to-End Pipeline Demo")
    print("=" * 70)

    # ── Step 1: Generate dirty sales data ──────────────────────────────
    print("\n[1] GENERATING SAMPLE SALES DATA WITH QUALITY ISSUES...")
    np.random.seed(42)
    n = 500
    df = pd.DataFrame({
        "OrderID": range(1, n + 1),
        "CustomerID": [f"CUST_{i:04d}" for i in range(1, n + 1)],
        "Quantity": [
            None if i % 25 == 0 else (0 if i % 15 == 0 else i % 50 + 1)
            for i in range(n)
        ],
        "UnitPrice": [
            round(abs(i * 0.99 + 10), 2) if i % 30 != 0
            else -round(abs(i * 0.99 + 10), 2)
            for i in range(n)
        ],
        "Region": [
            None if i % 20 == 0 else ["North", "South", "East", "West"][i % 4]
            for i in range(n)
        ],
    })
    df = pd.concat([df, df.head(10)], ignore_index=True)  # add duplicates

    print(f"    Records:  {len(df)}")
    print(f"    Columns:  {len(df.columns)}")
    print(f"    Nulls:    {df.isnull().sum().sum()}")
    print(f"    Dupes:    {df.duplicated().sum()}")

    # ── Step 2: Initialise engines ─────────────────────────────────────
    print("\n[2] INITIALISING ENGINES...")
    db = ProductionDatabase()
    learning = LearningEngine()
    policy = PolicyEngine(dataset_type="sales")
    quality = QualityEngine(
        weights=Config.QUALITY_WEIGHTS,
        outlier_std_threshold=Config.QUALITY_RULES["outlier_std_threshold"],
        policy_engine=policy,
    )
    healer = HealingEngine(
        learning_engine=learning,
        policy_engine=policy,
        max_iterations=Config.REFLECTION_LOOP["max_iterations"],
        min_improvement=Config.REFLECTION_LOOP["min_improvement_threshold"],
        convergence_patience=Config.REFLECTION_LOOP["convergence_patience"],
    )
    print("    PolicyEngine  -> sales preset ({} rules)".format(len(policy.get_policies())))
    print("    QualityEngine -> weights:", Config.QUALITY_WEIGHTS)
    print("    HealingEngine -> max_iter={}, patience={}".format(
        Config.REFLECTION_LOOP["max_iterations"],
        Config.REFLECTION_LOOP["convergence_patience"],
    ))

    # ── Step 3: Initial quality analysis ───────────────────────────────
    print("\n[3] INITIAL QUALITY ANALYSIS...")
    initial_report = quality.analyze(df, "Sales_Sample")
    print(f"    Quality Score: {initial_report['quality_score']:.1f} / 100")
    print(f"    Issues Found:  {len(initial_report['issues'])}")
    print(f"    Dimension Scores:")
    for dim, score in initial_report["dimension_scores"].items():
        weight = Config.QUALITY_WEIGHTS.get(dim, 0)
        print(f"      {dim:20s} -> {score:6.1f}  (weight {weight:.0%})")

    print(f"\n    Issue Breakdown:")
    for issue in initial_report["issues"]:
        col = issue.get("column", "—")
        print(f"      {issue['type']:20s}  col={col:15s}  "
              f"rows={issue['affected_rows']:5d}  "
              f"{issue['percentage']:5.1f}%  {issue['severity']}")

    # ── Step 4: Policy violations ──────────────────────────────────────
    print("\n[4] POLICY VIOLATION CHECK (sales rules)...")
    violations = policy.check_violations(df)
    print(f"    Violations: {len(violations)}")
    for v in violations:
        print(f"      Rule '{v.rule_name}' -> col={v.column}  "
              f"rows={v.affected_rows}  {v.percentage}%  [{v.severity}]")

    # ── Step 5: Reflection loop healing ────────────────────────────────
    print("\n[5] RUNNING REFLECTION LOOP (Detect -> Plan -> Execute -> Validate -> Reflect)...")
    report = healer.run_reflection_loop(
        df,
        quality_fn=lambda d: quality.analyze(d, "Sales_Sample"),
        dataset_name="Sales_Sample",
    )

    print(f"\n    Iterations used:   {len(report.iterations)}")
    for it in report.iterations:
        print(f"      Iter {it.iteration}: issues {it.issues_before}->{it.issues_after}  "
              f"score {it.score_before:.1f}->{it.score_after:.1f}  "
              f"(+{it.improvement:.1f})  actions={len(it.actions_taken)}")

    # ── Step 6: Strategy decisions ─────────────────────────────────────
    print(f"\n[6] STRATEGY DECISIONS...")
    for action in report.strategy_log:
        print(f"      {action['issue_type']:20s}  col={action['column']:15s}  "
              f"strategy={action['strategy']:20s}  delta={action['quality_delta']:+.1f}")

    # ── Step 7: Confidence & convergence ───────────────────────────────
    print(f"\n[7] FINAL RESULTS")
    print(f"    Initial Score:     {report.initial_quality_score:.1f}")
    print(f"    Final Score:       {report.final_quality_score:.1f}")
    print(f"    Improvement:       +{report.final_quality_score - report.initial_quality_score:.1f}")
    print(f"    Issues Fixed:      {report.total_issues_fixed}")
    print(f"    Confidence:        {report.confidence_score:.0%}")
    print(f"    Convergence:       {report.convergence_status}")
    print(f"    Iterations Used:   {len(report.iterations)}")

    # ── Step 8: Learning engine state ──────────────────────────────────
    print(f"\n[8] LEARNING ENGINE STATE")
    summary = learning.get_summary()
    print(f"    Strategies tracked: {summary['total_strategies_tracked']}")
    print(f"    Actions logged:     {summary['total_actions_logged']}")
    for itype, strats in summary["strategies_by_issue"].items():
        print(f"    {itype}:")
        for s in sorted(strats, key=lambda x: x["success_rate"], reverse=True):
            print(f"      {s['strategy']:20s}  success={s['success_rate']:.0%}  "
                  f"avg_delta={s['avg_quality_delta']:+.1f}  reward={s['reward_score']:.2f}")

    # ── Step 9: Database state ─────────────────────────────────────────
    print(f"\n[9] DATABASE STATE")
    dataset_id = db.store_dataset("Sales_Sample", df, report.healed_df, report.final_quality_score)
    db.update_dataset_quality_score(dataset_id, report.final_quality_score, status="COMPLETED")
    ds_summary = db.get_dataset_summary()
    print(f"    Datasets: {len(ds_summary)}")
    print(ds_summary.to_string(index=False))

    # ── Step 10: Healed data sample ────────────────────────────────────
    print(f"\n[10] HEALED DATA SAMPLE (first 5 rows)")
    healed = report.healed_df
    print(f"    Shape: {healed.shape}")
    print(f"    Remaining nulls:  {healed.isnull().sum().sum()}")
    print(f"    Remaining dupes:  {healed.duplicated().sum()}")
    print(healed.head().to_string(index=False))

    # ── Final ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE — All systems operational")
    print("=" * 70)


if __name__ == "__main__":
    main()
