"""
Policy Engine
=============
Dataset-type-specific validation rules for data quality enforcement.

Supports built-in presets for financial, healthcare, sales, and general data.
Custom policies can be added at runtime.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Policy rule data model
# ---------------------------------------------------------------------------

@dataclass
class PolicyRule:
    """A single data-quality policy rule."""

    name: str
    column_pattern: str          # column name or '*' for all numeric
    rule_type: str               # 'range', 'positive', 'non_negative', 'custom'
    params: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    severity: str = "HIGH"       # HIGH / MEDIUM / LOW

    def applies_to(self, column: str) -> bool:
        """Check whether this rule applies to *column*."""
        if self.column_pattern == "*":
            return True
        return self.column_pattern.lower() in column.lower()


# ---------------------------------------------------------------------------
# Built-in policy presets
# ---------------------------------------------------------------------------

_FINANCIAL_POLICIES: List[PolicyRule] = [
    PolicyRule(
        name="no_negative_balances",
        column_pattern="balance",
        rule_type="non_negative",
        description="Financial balances must not be negative.",
    ),
    PolicyRule(
        name="positive_amounts",
        column_pattern="amount",
        rule_type="positive",
        description="Transaction amounts must be positive.",
    ),
    PolicyRule(
        name="positive_price",
        column_pattern="price",
        rule_type="positive",
        description="Prices must be positive.",
    ),
    PolicyRule(
        name="positive_revenue",
        column_pattern="revenue",
        rule_type="positive",
        description="Revenue must be positive.",
    ),
]

_HEALTHCARE_POLICIES: List[PolicyRule] = [
    PolicyRule(
        name="valid_age",
        column_pattern="age",
        rule_type="range",
        params={"min": 0, "max": 120},
        description="Age must be between 0 and 120.",
    ),
    PolicyRule(
        name="non_negative_vitals",
        column_pattern="*",
        rule_type="non_negative",
        description="Vital-sign measurements must not be negative.",
        severity="MEDIUM",
    ),
    PolicyRule(
        name="valid_heart_rate",
        column_pattern="heart_rate",
        rule_type="range",
        params={"min": 20, "max": 300},
        description="Heart rate must be 20–300 bpm.",
    ),
]

_SALES_POLICIES: List[PolicyRule] = [
    PolicyRule(
        name="positive_quantity",
        column_pattern="quantity",
        rule_type="positive",
        description="Quantity must be greater than 0.",
    ),
    PolicyRule(
        name="positive_price",
        column_pattern="price",
        rule_type="positive",
        description="Unit price must be positive.",
    ),
    PolicyRule(
        name="non_negative_total",
        column_pattern="total",
        rule_type="non_negative",
        description="Total value must not be negative.",
    ),
]

_GENERAL_POLICIES: List[PolicyRule] = [
    PolicyRule(
        name="no_negative_numeric",
        column_pattern="*",
        rule_type="non_negative",
        description="Numeric values should not be negative (general sanity check).",
        severity="LOW",
    ),
]

POLICY_PRESETS: Dict[str, List[PolicyRule]] = {
    "financial": _FINANCIAL_POLICIES,
    "healthcare": _HEALTHCARE_POLICIES,
    "sales": _SALES_POLICIES,
    "general": _GENERAL_POLICIES,
}


# ---------------------------------------------------------------------------
# Violation record
# ---------------------------------------------------------------------------

@dataclass
class PolicyViolation:
    """Record of a single policy violation."""

    rule_name: str
    column: str
    affected_rows: int
    percentage: float
    severity: str
    description: str
    params: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# PolicyEngine
# ---------------------------------------------------------------------------

class PolicyEngine:
    """Evaluate and heal dataset-type-specific policy rules.

    Parameters
    ----------
    dataset_type : str
        One of ``'financial'``, ``'healthcare'``, ``'sales'``, ``'general'``.
    custom_rules : list[PolicyRule] | None
        Additional rules appended to the preset.
    """

    def __init__(
        self,
        dataset_type: str = "general",
        custom_rules: Optional[List[PolicyRule]] = None,
    ) -> None:
        self.dataset_type = dataset_type.lower()
        self.policies = list(POLICY_PRESETS.get(self.dataset_type, _GENERAL_POLICIES))
        if custom_rules:
            self.policies.extend(custom_rules)
        logger.info(
            "PolicyEngine initialised  type=%s  rules=%d",
            self.dataset_type,
            len(self.policies),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_policies(self) -> List[PolicyRule]:
        """Return the active policy rules."""
        return list(self.policies)

    def check_violations(self, df: pd.DataFrame) -> List[PolicyViolation]:
        """Scan *df* and return a list of :class:`PolicyViolation` records."""
        violations: List[PolicyViolation] = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        for rule in self.policies:
            matching_cols = [
                c for c in numeric_cols if rule.applies_to(c)
            ]
            for col in matching_cols:
                try:
                    v = self._check_column(df, col, rule)
                    if v is not None:
                        violations.append(v)
                except Exception as exc:  # pragma: no cover
                    logger.warning("Policy check failed  rule=%s  col=%s  err=%s", rule.name, col, exc)

        return violations

    def heal_violations(
        self, df: pd.DataFrame, violations: Optional[List[PolicyViolation]] = None
    ) -> pd.DataFrame:
        """Clamp / fix values to satisfy all policy rules.

        If *violations* is ``None`` the method runs :meth:`check_violations`
        internally first.
        """
        if violations is None:
            violations = self.check_violations(df)

        healed = df.copy()
        for v in violations:
            if v.column not in healed.columns:
                continue
            rule = self._find_rule(v.rule_name)
            if rule is None:
                continue
            try:
                healed = self._heal_column(healed, v.column, rule)
            except Exception as exc:  # pragma: no cover
                logger.warning("Policy heal failed  rule=%s  col=%s  err=%s", rule.name, v.column, exc)

        return healed

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_column(
        self, df: pd.DataFrame, col: str, rule: PolicyRule
    ) -> Optional[PolicyViolation]:
        series = df[col].dropna()
        if series.empty:
            return None

        mask: Optional[pd.Series] = None

        if rule.rule_type == "range":
            lo = rule.params.get("min", -np.inf)
            hi = rule.params.get("max", np.inf)
            mask = (series < lo) | (series > hi)
        elif rule.rule_type == "positive":
            mask = series <= 0
        elif rule.rule_type == "non_negative":
            mask = series < 0
        else:
            return None

        count = int(mask.sum())
        if count == 0:
            return None

        return PolicyViolation(
            rule_name=rule.name,
            column=col,
            affected_rows=count,
            percentage=round((count / len(df)) * 100, 2),
            severity=rule.severity,
            description=rule.description,
            params=rule.params,
        )

    def _heal_column(
        self, df: pd.DataFrame, col: str, rule: PolicyRule
    ) -> pd.DataFrame:
        if rule.rule_type == "range":
            lo = rule.params.get("min", -np.inf)
            hi = rule.params.get("max", np.inf)
            df[col] = df[col].clip(lower=lo, upper=hi)
        elif rule.rule_type == "positive":
            df.loc[df[col] <= 0, col] = df[col][df[col] > 0].median()
        elif rule.rule_type == "non_negative":
            df.loc[df[col] < 0, col] = 0
        return df

    def _find_rule(self, name: str) -> Optional[PolicyRule]:
        for r in self.policies:
            if r.name == name:
                return r
        return None

    def add_rule(self, rule: PolicyRule) -> None:
        """Add a custom rule at runtime."""
        # Remove any existing rule with the same name first
        self.policies = [r for r in self.policies if r.name != rule.name]
        self.policies.append(rule)
        logger.info("Custom rule added: %s", rule.name)

    def remove_rule(self, rule_name: str) -> bool:
        """Remove a rule by name. Returns True if found and removed."""
        before = len(self.policies)
        self.policies = [r for r in self.policies if r.name != rule_name]
        removed = len(self.policies) < before
        if removed:
            logger.info("Rule removed: %s", rule_name)
        return removed

    def get_active_rules(self) -> List[Dict[str, Any]]:
        """Return active rules as dicts for display in the UI."""
        return [
            {
                "name": r.name,
                "column_pattern": r.column_pattern,
                "rule_type": r.rule_type,
                "params": r.params,
                "description": r.description,
                "severity": r.severity,
            }
            for r in self.policies
        ]
