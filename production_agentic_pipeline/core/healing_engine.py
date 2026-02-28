"""
Healing Engine
==============
Multi-strategy adaptive healing with trial-and-select logic.

For each detected issue the engine tries every candidate strategy on a
*copy* of the data, measures the quality-score improvement, and picks the
best-performing strategy.  Results are logged to the
:class:`~core.learning_engine.LearningEngine` so future runs can
prioritise historically successful strategies.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.learning_engine import LearningEngine
from core.policy_engine import PolicyEngine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Strategy catalogue
# ---------------------------------------------------------------------------

NULL_STRATEGIES: List[str] = ["fill_median", "fill_mean", "fill_ffill", "fill_mode"]
DUPLICATE_STRATEGIES: List[str] = ["keep_first", "keep_last"]
OUTLIER_STRATEGIES: List[str] = ["iqr_cap", "zscore_cap", "winsorize"]
POLICY_STRATEGIES: List[str] = ["clamp_to_range", "replace_with_median"]


# ---------------------------------------------------------------------------
# Iteration metadata
# ---------------------------------------------------------------------------

@dataclass
class IterationResult:
    """Record of a single reflection-loop iteration."""

    iteration: int
    issues_before: int
    issues_after: int
    score_before: float
    score_after: float
    actions_taken: List[Dict[str, Any]] = field(default_factory=list)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()

    @property
    def improvement(self) -> float:
        return round(self.score_after - self.score_before, 2)


@dataclass
class HealingReport:
    """Final report produced by the healing pipeline."""

    healed_df: Any                  # pd.DataFrame, typed as Any to avoid issues
    iterations: List[IterationResult] = field(default_factory=list)
    confidence_score: float = 0.0
    convergence_status: str = "unknown"
    total_issues_fixed: int = 0
    final_quality_score: float = 0.0
    initial_quality_score: float = 0.0
    strategy_log: List[Dict[str, Any]] = field(default_factory=list)
    iteration_snapshots: List[Any] = field(default_factory=list)  # for undo/rollback


# ---------------------------------------------------------------------------
# HealingEngine
# ---------------------------------------------------------------------------

class HealingEngine:
    """Adaptive healing with multi-strategy trial, learning integration,
    and closed-loop reflection.

    Parameters
    ----------
    learning_engine : LearningEngine | None
        For strategy ranking and logging.
    policy_engine : PolicyEngine | None
        For policy-violation healing.
    outlier_std_threshold : float
        Z-score threshold used by outlier-capping strategies.
    max_iterations : int
        Safety cap on reflection-loop iterations.
    min_improvement : float
        Minimum quality-score improvement per iteration to keep going.
    convergence_patience : int
        Stop if no improvement for this many consecutive iterations.
    """

    def __init__(
        self,
        learning_engine: Optional[LearningEngine] = None,
        policy_engine: Optional[PolicyEngine] = None,
        outlier_std_threshold: float = 3.0,
        max_iterations: int = 15,
        min_improvement: float = 0.5,
        convergence_patience: int = 3,
    ) -> None:
        self.learning = learning_engine or LearningEngine()
        self.policy_engine = policy_engine
        self.outlier_std_threshold = outlier_std_threshold
        self.max_iterations = max_iterations
        self.min_improvement = min_improvement
        self.convergence_patience = convergence_patience

    # ------------------------------------------------------------------
    # Core reflection loop
    # ------------------------------------------------------------------

    def run_reflection_loop(
        self,
        df: pd.DataFrame,
        quality_fn,
        dataset_name: str = "unnamed",
        progress_callback=None,
    ) -> HealingReport:
        """Execute the full Detect → Plan → Execute → Validate → Reflect cycle.

        Parameters
        ----------
        df : DataFrame
            The raw dataset.
        quality_fn : callable
            ``quality_fn(df) -> dict`` — must return a quality report with
            keys ``quality_score`` (float) and ``issues`` (list of dicts).
        dataset_name : str
            Label for logging.

        Returns
        -------
        HealingReport
        """
        current_df = df.copy()
        iterations: List[IterationResult] = []
        strategy_log: List[Dict[str, Any]] = []
        snapshots: List[Any] = []  # for undo/rollback
        stale_count = 0

        # Initial assessment
        initial_report = quality_fn(current_df)
        initial_score = initial_report["quality_score"]
        prev_score = initial_score
        snapshots.append(current_df.copy())  # snapshot 0 = original

        for iteration in range(1, self.max_iterations + 1):
            report = quality_fn(current_df)
            score_before = report["quality_score"]
            issues = report.get("issues", [])

            if len(issues) == 0:
                logger.info("Iteration %d — zero issues, stopping.", iteration)
                iterations.append(IterationResult(
                    iteration=iteration,
                    issues_before=0, issues_after=0,
                    score_before=score_before, score_after=score_before,
                ))
                break

            if progress_callback:
                progress_callback(
                    iteration=iteration,
                    total=self.max_iterations,
                    agent="HealingEngine",
                    status=f"Iteration {iteration}: healing {len(issues)} issue(s)...",
                )

            # Plan & execute best strategies
            actions_taken: List[Dict[str, Any]] = []
            current_df, iter_actions = self._heal_all_issues(current_df, issues, quality_fn)
            actions_taken.extend(iter_actions)
            strategy_log.extend(iter_actions)

            # Heal policy violations if engine is available
            if self.policy_engine is not None:
                current_df = self.policy_engine.heal_violations(current_df)

            # Validate
            post_report = quality_fn(current_df)
            score_after = post_report["quality_score"]
            issues_after = len(post_report.get("issues", []))

            iter_result = IterationResult(
                iteration=iteration,
                issues_before=len(issues),
                issues_after=issues_after,
                score_before=score_before,
                score_after=score_after,
                actions_taken=actions_taken,
            )
            iterations.append(iter_result)
            snapshots.append(current_df.copy())  # snapshot after each iteration

            logger.info(
                "Iteration %d — issues %d→%d  score %.1f→%.1f",
                iteration, len(issues), issues_after, score_before, score_after,
            )

            # Reflect — convergence check
            improvement = score_after - prev_score
            if improvement < self.min_improvement:
                stale_count += 1
            else:
                stale_count = 0

            if stale_count >= self.convergence_patience:
                logger.info("Converged after %d stale iterations.", stale_count)
                break

            if issues_after == 0:
                break

            prev_score = score_after

        # Final report
        final_report = quality_fn(current_df)
        final_score = final_report["quality_score"]
        final_issues = len(final_report.get("issues", []))

        confidence = self._compute_confidence(
            initial_score, final_score, len(iterations), final_issues
        )
        convergence = (
            "fully_converged" if final_issues == 0
            else "converged" if stale_count >= self.convergence_patience
            else "max_iterations_reached"
        )

        return HealingReport(
            healed_df=current_df,
            iterations=iterations,
            confidence_score=confidence,
            convergence_status=convergence,
            total_issues_fixed=max(0, len(initial_report.get("issues", [])) - final_issues),
            final_quality_score=final_score,
            initial_quality_score=initial_score,
            strategy_log=strategy_log,
            iteration_snapshots=snapshots,
        )

    # ------------------------------------------------------------------
    # Heal all issues in one pass (trial-and-select)
    # ------------------------------------------------------------------

    def _heal_all_issues(
        self,
        df: pd.DataFrame,
        issues: List[Dict[str, Any]],
        quality_fn,
    ) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
        """Apply best strategy for each issue in *issues*."""
        current = df.copy()
        actions: List[Dict[str, Any]] = []

        # Group by issue type
        issue_groups: Dict[str, List[Dict[str, Any]]] = {}
        for issue in issues:
            issue_groups.setdefault(issue["type"], []).append(issue)

        # Deterministic execution order
        exec_order = ["NULL_VALUES", "DUPLICATES", "OUTLIERS", "POLICY_VIOLATION"]
        for itype in exec_order:
            group = issue_groups.get(itype, [])
            if not group:
                continue

            strategies = self._strategies_for(itype)

            # Re-order by learning preference
            preferred = self.learning.get_preferred_strategy(itype)
            if preferred and preferred in strategies:
                strategies.remove(preferred)
                strategies.insert(0, preferred)

            # Cache baseline score once per issue group (Rec #1: perf)
            base_score = quality_fn(current)["quality_score"]

            for issue in group:
                best_df, best_strat, best_delta = current, None, -999.0

                for strat in strategies:
                    try:
                        trial_df = self._apply_strategy(current.copy(), issue, strat)
                        trial_score = quality_fn(trial_df)["quality_score"]
                        delta = trial_score - base_score

                        if delta > best_delta:
                            best_delta = delta
                            best_strat = strat
                            best_df = trial_df
                    except Exception as exc:
                        logger.debug("Strategy %s failed on %s: %s", strat, itype, exc)
                        self.learning.log_strategy_result(itype, strat, 0.0, False)

                if best_strat is not None:
                    current = best_df
                    base_score = base_score + best_delta  # update for next issue
                    self.learning.log_strategy_result(itype, best_strat, best_delta, True)
                    actions.append({
                        "issue_type": itype,
                        "column": issue.get("column", "N/A"),
                        "strategy": best_strat,
                        "quality_delta": round(best_delta, 2),
                        "affected_rows": issue.get("affected_rows", 0),
                    })

        return current, actions

    # ------------------------------------------------------------------
    # Strategy application
    # ------------------------------------------------------------------

    def _strategies_for(self, issue_type: str) -> List[str]:
        mapping = {
            "NULL_VALUES": list(NULL_STRATEGIES),
            "DUPLICATES": list(DUPLICATE_STRATEGIES),
            "OUTLIERS": list(OUTLIER_STRATEGIES),
            "POLICY_VIOLATION": list(POLICY_STRATEGIES),
        }
        return mapping.get(issue_type, [])

    def _apply_strategy(
        self, df: pd.DataFrame, issue: Dict[str, Any], strategy: str
    ) -> pd.DataFrame:
        """Apply a single *strategy* to address *issue* in *df* (in-place on the copy)."""
        itype = issue["type"]
        col = issue.get("column")

        # === NULL strategies ===
        if itype == "NULL_VALUES" and col:
            if strategy == "fill_median":
                if df[col].dtype in ("int64", "float64"):
                    df[col] = df[col].fillna(df[col].median())
                else:
                    df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown")
            elif strategy == "fill_mean":
                if df[col].dtype in ("int64", "float64"):
                    df[col] = df[col].fillna(df[col].mean())
                else:
                    df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown")
            elif strategy == "fill_ffill":
                df[col] = df[col].ffill().bfill()
            elif strategy == "fill_mode":
                mode_val = df[col].mode()
                if not mode_val.empty:
                    df[col] = df[col].fillna(mode_val.iloc[0])

        # === DUPLICATE strategies ===
        elif itype == "DUPLICATES":
            if strategy == "keep_first":
                df = df.drop_duplicates(keep="first").reset_index(drop=True)
            elif strategy == "keep_last":
                df = df.drop_duplicates(keep="last").reset_index(drop=True)

        # === OUTLIER strategies ===
        elif itype == "OUTLIERS" and col:
            series = df[col].dropna()
            if strategy == "iqr_cap":
                q1, q3 = series.quantile(0.25), series.quantile(0.75)
                iqr = q3 - q1
                lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                df[col] = df[col].clip(lower=lo, upper=hi)
            elif strategy == "zscore_cap":
                mean, std = series.mean(), series.std()
                if std > 0:
                    lo = mean - self.outlier_std_threshold * std
                    hi = mean + self.outlier_std_threshold * std
                    df[col] = df[col].clip(lower=lo, upper=hi)
            elif strategy == "winsorize":
                p1, p99 = series.quantile(0.01), series.quantile(0.99)
                df[col] = df[col].clip(lower=p1, upper=p99)

        # === POLICY strategies ===
        elif itype == "POLICY_VIOLATION" and col:
            if strategy == "clamp_to_range":
                if self.policy_engine is not None:
                    df = self.policy_engine.heal_violations(df)
            elif strategy == "replace_with_median":
                median_val = df[col][df[col] > 0].median() if (df[col] > 0).any() else 0
                df.loc[df[col] <= 0, col] = median_val

        return df

    # ------------------------------------------------------------------
    # Confidence scoring
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_confidence(
        initial_score: float,
        final_score: float,
        num_iterations: int,
        remaining_issues: int,
    ) -> float:
        """Produce a 0–1 confidence score for the healing outcome."""
        # Base: how much of the gap to 100 was closed
        gap = 100.0 - initial_score
        closed = final_score - initial_score
        gap_ratio = (closed / gap) if gap > 0 else 1.0

        # Penalty for remaining issues
        issue_penalty = min(remaining_issues * 0.05, 0.4)

        # Bonus for fewer iterations (efficient convergence)
        iter_bonus = max(0.0, 0.1 * (1 - num_iterations / 15))

        confidence = max(0.0, min(1.0, gap_ratio - issue_penalty + iter_bonus))
        return round(confidence, 2)

    # ------------------------------------------------------------------
    # Chunked processing for large files
    # ------------------------------------------------------------------

    def heal_chunked(
        self,
        df: pd.DataFrame,
        quality_fn,
        chunk_size: int = 1000,
        dataset_name: str = "unnamed",
        progress_callback=None,
    ) -> HealingReport:
        """Process a large DataFrame in chunks, then merge."""
        total_rows = len(df)
        if total_rows <= chunk_size:
            return self.run_reflection_loop(df, quality_fn, dataset_name, progress_callback)

        chunks = [df.iloc[i:i + chunk_size].copy() for i in range(0, total_rows, chunk_size)]
        healed_chunks = []
        all_strategies = []
        all_iterations = []

        for idx, chunk in enumerate(chunks):
            if progress_callback:
                progress_callback(
                    iteration=idx + 1,
                    total=len(chunks),
                    agent="HealingEngine",
                    status=f"Processing chunk {idx + 1}/{len(chunks)} ({len(chunk)} rows)",
                )
            report = self.run_reflection_loop(chunk, quality_fn, f"{dataset_name}_chunk_{idx}")
            healed_chunks.append(report.healed_df)
            all_strategies.extend(report.strategy_log)
            all_iterations.extend(report.iterations)

        merged_df = pd.concat(healed_chunks, ignore_index=True)
        final_report = quality_fn(merged_df)

        return HealingReport(
            healed_df=merged_df,
            iterations=all_iterations,
            confidence_score=self._compute_confidence(
                quality_fn(df)["quality_score"],
                final_report["quality_score"],
                len(all_iterations),
                len(final_report.get("issues", [])),
            ),
            convergence_status="fully_converged" if not final_report.get("issues") else "converged",
            total_issues_fixed=0,
            final_quality_score=final_report["quality_score"],
            initial_quality_score=quality_fn(df)["quality_score"],
            strategy_log=all_strategies,
        )
