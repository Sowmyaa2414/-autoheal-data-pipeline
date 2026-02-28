"""
Quality Engine
==============
Weighted data-quality scoring with Z-score and IQR outlier detection,
null / duplicate analysis, and policy-violation integration.

All detection methods are deterministic and operate without external API
calls so they can run inside the reflection loop at high frequency.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from core.policy_engine import PolicyEngine

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default configurable weights (must sum to 1.0)
# ---------------------------------------------------------------------------
DEFAULT_QUALITY_WEIGHTS: Dict[str, float] = {
    "nulls": 0.30,
    "duplicates": 0.25,
    "outliers": 0.25,
    "policy_violations": 0.20,
}


class QualityEngine:
    """Analyse a DataFrame and produce a weighted quality report.

    Parameters
    ----------
    weights : dict | None
        Override the default quality-dimension weights.
    outlier_std_threshold : float
        Z-score threshold for outlier detection (default 3.0).
    policy_engine : PolicyEngine | None
        Optional policy engine; if ``None`` no policy checks are run.
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        outlier_std_threshold: float = 3.0,
        policy_engine: Optional[PolicyEngine] = None,
    ) -> None:
        self.weights = weights or dict(DEFAULT_QUALITY_WEIGHTS)
        self.outlier_std_threshold = outlier_std_threshold
        self.policy_engine = policy_engine

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(
        self,
        df: pd.DataFrame,
        dataset_name: str = "unnamed",
    ) -> Dict[str, Any]:
        """Run the full quality analysis and return a structured report.

        Returns
        -------
        dict
            Keys: ``dataset_name``, ``total_records``, ``total_columns``,
            ``issues``, ``quality_score``, ``dimension_scores``,
            ``weight_config``.
        """
        report: Dict[str, Any] = {
            "dataset_name": dataset_name,
            "total_records": len(df),
            "total_columns": len(df.columns),
            "issues": [],
            "quality_score": 0.0,
            "dimension_scores": {},
            "weight_config": dict(self.weights),
        }

        try:
            issues: List[Dict[str, Any]] = []

            # 1. Nulls
            null_issues = self._detect_nulls(df)
            issues.extend(null_issues)

            # 2. Duplicates
            dup_issues = self._detect_duplicates(df)
            issues.extend(dup_issues)

            # 3. Outliers (Z-score + IQR)
            outlier_issues = self._detect_outliers(df)
            issues.extend(outlier_issues)

            # 4. Policy violations
            policy_issues: List[Dict[str, Any]] = []
            if self.policy_engine is not None:
                policy_issues = self._detect_policy_violations(df)
                issues.extend(policy_issues)

            # 5. Datetime anomalies (Rec #6)
            date_issues = self._detect_date_anomalies(df)
            issues.extend(date_issues)

            report["issues"] = issues

            # 6. Weighted quality score
            dim_scores = self._dimension_scores(df, null_issues, dup_issues, outlier_issues, policy_issues)
            report["dimension_scores"] = dim_scores
            report["quality_score"] = self._weighted_score(dim_scores)

        except Exception as exc:
            logger.error("Quality analysis failed: %s", exc, exc_info=True)
            report["error"] = str(exc)

        return report

    def recalculate_score(self, df: pd.DataFrame) -> float:
        """Lightweight score recalculation (no full report)."""
        null_issues = self._detect_nulls(df)
        dup_issues = self._detect_duplicates(df)
        outlier_issues = self._detect_outliers(df)
        policy_issues = self._detect_policy_violations(df) if self.policy_engine else []
        dim = self._dimension_scores(df, null_issues, dup_issues, outlier_issues, policy_issues)
        return self._weighted_score(dim)

    # ------------------------------------------------------------------
    # Null detection
    # ------------------------------------------------------------------

    def _detect_nulls(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        issues: List[Dict[str, Any]] = []
        null_counts = df.isnull().sum()
        for col, count in null_counts.items():
            if count > 0:
                pct = round((count / len(df)) * 100, 2)
                severity = "HIGH" if pct > 15 else "MEDIUM" if pct > 5 else "LOW"
                issues.append({
                    "type": "NULL_VALUES",
                    "column": col,
                    "affected_rows": int(count),
                    "percentage": pct,
                    "severity": severity,
                })
        return issues

    # ------------------------------------------------------------------
    # Duplicate detection
    # ------------------------------------------------------------------

    def _detect_duplicates(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        issues: List[Dict[str, Any]] = []
        dup_count = int(df.duplicated().sum())
        if dup_count > 0:
            pct = round((dup_count / len(df)) * 100, 2)
            severity = "HIGH" if pct > 10 else "MEDIUM" if pct > 2 else "LOW"
            issues.append({
                "type": "DUPLICATES",
                "affected_rows": dup_count,
                "percentage": pct,
                "severity": severity,
            })
        return issues

    # ------------------------------------------------------------------
    # Outlier detection (dual-method: Z-score + IQR)
    # ------------------------------------------------------------------

    def _detect_outliers(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        issues: List[Dict[str, Any]] = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) < 10:
                continue

            # Z-score method
            z_count = self._outliers_zscore(series)
            # IQR method
            iqr_count = self._outliers_iqr(series)

            # Take the *union* count (conservative: max of both)
            outlier_count = max(z_count, iqr_count)
            if outlier_count > 0:
                pct = round((outlier_count / len(df)) * 100, 2)
                severity = "HIGH" if pct > 10 else "MEDIUM" if pct > 3 else "LOW"
                issues.append({
                    "type": "OUTLIERS",
                    "column": col,
                    "affected_rows": int(outlier_count),
                    "percentage": pct,
                    "severity": severity,
                    "detection_methods": {
                        "zscore_count": int(z_count),
                        "iqr_count": int(iqr_count),
                    },
                })
        return issues

    def _outliers_zscore(self, series: pd.Series) -> int:
        """Count outliers using Z-score > threshold."""
        std = series.std()
        if std == 0:
            return 0
        z = np.abs((series - series.mean()) / std)
        return int((z > self.outlier_std_threshold).sum())

    def _outliers_iqr(self, series: pd.Series) -> int:
        """Count outliers outside 1.5 × IQR fences."""
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            return 0
        lo = q1 - 1.5 * iqr
        hi = q3 + 1.5 * iqr
        return int(((series < lo) | (series > hi)).sum())

    # ------------------------------------------------------------------
    # Policy violations
    # ------------------------------------------------------------------

    def _detect_policy_violations(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        if self.policy_engine is None:
            return []
        violations = self.policy_engine.check_violations(df)
        return [
            {
                "type": "POLICY_VIOLATION",
                "column": v.column,
                "affected_rows": v.affected_rows,
                "percentage": v.percentage,
                "severity": v.severity,
                "rule_name": v.rule_name,
                "description": v.description,
            }
            for v in violations
        ]

    # ------------------------------------------------------------------
    # Datetime anomaly detection (Rec #6)
    # ------------------------------------------------------------------

    def _detect_date_anomalies(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Check datetime columns for future dates, ancient dates, and nulls."""
        issues: List[Dict[str, Any]] = []
        now = pd.Timestamp.now()
        min_date = pd.Timestamp("1900-01-01")

        dt_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns
        for col in dt_cols:
            series = df[col]
            future_count = int((series.dropna() > now).sum())
            ancient_count = int((series.dropna() < min_date).sum())

            if future_count > 0:
                pct = round((future_count / len(df)) * 100, 2)
                issues.append({
                    "type": "DATE_ANOMALY",
                    "column": col,
                    "subtype": "future_date",
                    "affected_rows": future_count,
                    "percentage": pct,
                    "severity": "MEDIUM",
                })
            if ancient_count > 0:
                pct = round((ancient_count / len(df)) * 100, 2)
                issues.append({
                    "type": "DATE_ANOMALY",
                    "column": col,
                    "subtype": "ancient_date",
                    "affected_rows": ancient_count,
                    "percentage": pct,
                    "severity": "LOW",
                })

        return issues

    # ------------------------------------------------------------------
    # Scoring helpers
    # ------------------------------------------------------------------

    def _dimension_scores(
        self,
        df: pd.DataFrame,
        null_issues: List[Dict],
        dup_issues: List[Dict],
        outlier_issues: List[Dict],
        policy_issues: List[Dict],
    ) -> Dict[str, float]:
        """Compute per-dimension scores (0–100, higher is better)."""
        n = max(len(df), 1)

        null_rows = sum(i["affected_rows"] for i in null_issues)
        null_score = max(0.0, 100.0 - (null_rows / n) * 100.0)

        dup_rows = sum(i["affected_rows"] for i in dup_issues)
        dup_score = max(0.0, 100.0 - (dup_rows / n) * 100.0)

        out_rows = sum(i["affected_rows"] for i in outlier_issues)
        out_score = max(0.0, 100.0 - (out_rows / n) * 100.0)

        pol_rows = sum(i["affected_rows"] for i in policy_issues)
        pol_score = max(0.0, 100.0 - (pol_rows / n) * 100.0)

        return {
            "nulls": round(null_score, 2),
            "duplicates": round(dup_score, 2),
            "outliers": round(out_score, 2),
            "policy_violations": round(pol_score, 2),
        }

    def _weighted_score(self, dim_scores: Dict[str, float]) -> float:
        total = 0.0
        for dim, weight in self.weights.items():
            total += dim_scores.get(dim, 100.0) * weight
        return round(total, 2)
