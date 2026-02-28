"""
Drift Engine
=============
Compare two quality snapshots or DataFrames to detect distribution drift,
null-rate changes, and outlier-count shifts.

Returns a structured drift report with per-column deltas and an overall
drift score (0 = identical, 100 = completely different).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ColumnDrift:
    """Per-column drift summary."""
    column: str
    drift_score: float  # 0–100
    null_rate_before: float
    null_rate_after: float
    mean_before: Optional[float] = None
    mean_after: Optional[float] = None
    std_before: Optional[float] = None
    std_after: Optional[float] = None
    unique_before: int = 0
    unique_after: int = 0
    significant: bool = False


@dataclass
class DriftReport:
    """Full drift report between two snapshots."""
    overall_drift: float = 0.0
    column_drifts: List[ColumnDrift] = field(default_factory=list)
    total_columns: int = 0
    significant_columns: int = 0
    summary: str = ""


class DriftEngine:
    """Detect data drift between two DataFrames or quality reports.

    Parameters
    ----------
    significance_threshold : float
        Drift above this percentage is flagged as significant (default 10%).
    """

    def __init__(self, significance_threshold: float = 10.0) -> None:
        self.significance_threshold = significance_threshold

    def compare(
        self,
        df_before: pd.DataFrame,
        df_after: pd.DataFrame,
        name_before: str = "Before",
        name_after: str = "After",
    ) -> DriftReport:
        """Compare two DataFrames and return a :class:`DriftReport`."""
        common_cols = [c for c in df_before.columns if c in df_after.columns]
        report = DriftReport(total_columns=len(common_cols))
        drifts: List[float] = []

        for col in common_cols:
            cd = self._compare_column(df_before[col], df_after[col], col)
            cd.significant = cd.drift_score >= self.significance_threshold
            report.column_drifts.append(cd)
            drifts.append(cd.drift_score)
            if cd.significant:
                report.significant_columns += 1

        report.overall_drift = float(np.mean(drifts)) if drifts else 0.0
        sig = report.significant_columns
        report.summary = (
            f"Overall drift: {report.overall_drift:.1f}% across {len(common_cols)} columns. "
            f"{sig} column{'s' if sig != 1 else ''} show{'s' if sig == 1 else ''} significant shift (>{self.significance_threshold}%)."
        )
        return report

    def compare_quality_reports(
        self,
        report_a: Dict[str, Any],
        report_b: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Compare two quality engine reports (dimension-level)."""
        dims_a = report_a.get("dimension_scores", {})
        dims_b = report_b.get("dimension_scores", {})
        all_dims = set(dims_a) | set(dims_b)
        deltas = {}
        for dim in all_dims:
            sa = dims_a.get(dim, 100)
            sb = dims_b.get(dim, 100)
            deltas[dim] = {"before": sa, "after": sb, "delta": sb - sa}
        return {
            "score_before": report_a.get("quality_score", 0),
            "score_after": report_b.get("quality_score", 0),
            "dimension_deltas": deltas,
        }

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _compare_column(
        self, series_a: pd.Series, series_b: pd.Series, col: str
    ) -> ColumnDrift:
        null_a = series_a.isna().mean()
        null_b = series_b.isna().mean()

        cd = ColumnDrift(
            column=col,
            drift_score=0.0,
            null_rate_before=null_a,
            null_rate_after=null_b,
            unique_before=series_a.nunique(),
            unique_after=series_b.nunique(),
        )

        scores: List[float] = []
        # Null-rate drift
        scores.append(abs(null_b - null_a) * 100)

        if pd.api.types.is_numeric_dtype(series_a) and pd.api.types.is_numeric_dtype(series_b):
            a_clean = series_a.dropna()
            b_clean = series_b.dropna()
            if len(a_clean) > 0 and len(b_clean) > 0:
                cd.mean_before = float(a_clean.mean())
                cd.mean_after = float(b_clean.mean())
                cd.std_before = float(a_clean.std())
                cd.std_after = float(b_clean.std())

                # Mean drift (normalised by std)
                pooled_std = max((cd.std_before + cd.std_after) / 2, 1e-9)
                mean_drift = abs(cd.mean_after - cd.mean_before) / pooled_std * 10
                scores.append(min(mean_drift, 100))

                # Std drift
                std_ratio = max(cd.std_after, 1e-9) / max(cd.std_before, 1e-9)
                std_drift = abs(std_ratio - 1) * 50
                scores.append(min(std_drift, 100))
        else:
            # Categorical: compare unique-value overlap
            ua = set(series_a.dropna().astype(str).unique())
            ub = set(series_b.dropna().astype(str).unique())
            if ua or ub:
                overlap = len(ua & ub) / max(len(ua | ub), 1)
                scores.append((1 - overlap) * 100)

        cd.drift_score = float(np.mean(scores)) if scores else 0.0
        return cd
