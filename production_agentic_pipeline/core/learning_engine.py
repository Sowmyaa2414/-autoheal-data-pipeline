"""
Learning Engine
===============
Strategy success tracking with simple reinforcement learning.

Stores per-issue-type strategy performance history in memory and ranks
strategies by weighted success rate so the healing engine can prioritise
historically effective approaches.

Rec #4: Supports JSON persistence so data survives restarts.
Rec #11: Recency decay so recent strategies are preferred.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Strategy record
# ---------------------------------------------------------------------------

class StrategyRecord:
    """Accumulated performance record for a single strategy on an issue type."""

    __slots__ = (
        "issue_type", "strategy_name", "attempts", "successes",
        "total_quality_delta", "reward_score", "last_used",
    )

    def __init__(self, issue_type: str, strategy_name: str) -> None:
        self.issue_type: str = issue_type
        self.strategy_name: str = strategy_name
        self.attempts: int = 0
        self.successes: int = 0
        self.total_quality_delta: float = 0.0
        self.reward_score: float = 1.0          # neutral start
        self.last_used: datetime = datetime.now()

    @property
    def success_rate(self) -> float:
        return self.successes / max(self.attempts, 1)

    @property
    def avg_quality_delta(self) -> float:
        return self.total_quality_delta / max(self.attempts, 1)

    @property
    def composite_score(self) -> float:
        """Weighted composite: success-rate * reward * recency decay (Rec #11)."""
        age_hours = (datetime.now() - self.last_used).total_seconds() / 3600
        recency_bonus = max(0.5, 1.0 - age_hours / 720)  # decays over 30 days
        return self.success_rate * self.reward_score * recency_bonus

    def to_dict(self) -> Dict[str, Any]:
        return {
            "issue_type": self.issue_type,
            "strategy": self.strategy_name,
            "attempts": self.attempts,
            "successes": self.successes,
            "success_rate": round(self.success_rate, 3),
            "avg_quality_delta": round(self.avg_quality_delta, 3),
            "reward_score": round(self.reward_score, 3),
            "last_used": self.last_used.isoformat(),
        }


# ---------------------------------------------------------------------------
# LearningEngine
# ---------------------------------------------------------------------------

class LearningEngine:
    """In-memory strategy learning with simple reinforcement.

    Tracks which healing strategies work best for each issue type and
    provides ranked suggestions to the :class:`HealingEngine`.
    """

    # Reward / penalty multipliers
    REWARD_ON_SUCCESS: float = 1.10
    PENALTY_ON_FAILURE: float = 0.85
    SIGNIFICANT_IMPROVEMENT_THRESHOLD: float = 2.0  # quality-score points

    _DEFAULT_PERSIST_PATH = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "learning_state.json"
    )

    def __init__(self, persist_path: Optional[str] = None) -> None:
        self._history: Dict[str, StrategyRecord] = {}
        self._action_log: List[Dict[str, Any]] = []
        self._persist_path = persist_path or self._DEFAULT_PERSIST_PATH
        self._load_state()
        logger.info("LearningEngine initialised (persist=%s)", self._persist_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log_strategy_result(
        self,
        issue_type: str,
        strategy_name: str,
        quality_delta: float,
        success: bool,
    ) -> None:
        """Record the outcome of applying *strategy_name* to *issue_type*.

        Parameters
        ----------
        issue_type : str
            E.g. ``'NULL_VALUES'``, ``'DUPLICATES'``, ``'OUTLIERS'``.
        strategy_name : str
            E.g. ``'fill_median'``, ``'keep_first'``, ``'iqr_cap'``.
        quality_delta : float
            Change in quality score (positive = improvement).
        success : bool
            Whether the strategy execution succeeded without error.
        """
        key = f"{issue_type}::{strategy_name}"
        rec = self._history.get(key)
        if rec is None:
            rec = StrategyRecord(issue_type, strategy_name)
            self._history[key] = rec

        rec.attempts += 1
        if success:
            rec.successes += 1
        rec.total_quality_delta += quality_delta
        rec.last_used = datetime.now()

        # Simple reinforcement
        if success and quality_delta >= self.SIGNIFICANT_IMPROVEMENT_THRESHOLD:
            rec.reward_score = min(2.0, rec.reward_score * self.REWARD_ON_SUCCESS)
        elif not success:
            rec.reward_score = max(0.1, rec.reward_score * self.PENALTY_ON_FAILURE)

        # Append to flat log
        self._action_log.append({
            "timestamp": datetime.now().isoformat(),
            "issue_type": issue_type,
            "strategy": strategy_name,
            "quality_delta": quality_delta,
            "success": success,
        })

        self._save_state()

    def get_ranked_strategies(self, issue_type: str) -> List[Dict[str, Any]]:
        """Return strategies for *issue_type* ranked by composite score (best first)."""
        relevant = [
            r for r in self._history.values()
            if r.issue_type == issue_type and r.attempts > 0
        ]
        relevant.sort(key=lambda r: r.composite_score, reverse=True)
        return [r.to_dict() for r in relevant]

    def get_preferred_strategy(self, issue_type: str) -> Optional[str]:
        """Return the single best strategy name, or ``None`` if no history."""
        ranked = self.get_ranked_strategies(issue_type)
        if ranked:
            return ranked[0]["strategy"]
        return None

    def reinforce(
        self, issue_type: str, strategy_name: str, reward: float
    ) -> None:
        """Manually adjust reward score for a strategy.

        Parameters
        ----------
        reward : float
            Multiplier applied to the existing reward score (>1 = boost,
            <1 = penalise).
        """
        key = f"{issue_type}::{strategy_name}"
        rec = self._history.get(key)
        if rec is not None:
            rec.reward_score = max(0.1, min(2.0, rec.reward_score * reward))

    def get_summary(self) -> Dict[str, Any]:
        """Return an overview of all tracked strategies."""
        by_issue: Dict[str, List[Dict[str, Any]]] = {}
        for rec in self._history.values():
            by_issue.setdefault(rec.issue_type, []).append(rec.to_dict())
        return {
            "total_strategies_tracked": len(self._history),
            "total_actions_logged": len(self._action_log),
            "strategies_by_issue": by_issue,
        }

    def get_action_log(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return the most recent action-log entries."""
        return self._action_log[-limit:]

    # ------------------------------------------------------------------
    # Persistence (Rec #4)
    # ------------------------------------------------------------------

    def _save_state(self) -> None:
        """Persist strategy history and action log to JSON."""
        try:
            data = {
                "history": {k: v.to_dict() for k, v in self._history.items()},
                "action_log": self._action_log[-500:],  # keep last 500
            }
            os.makedirs(os.path.dirname(os.path.abspath(self._persist_path)), exist_ok=True)
            with open(self._persist_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=str)
        except Exception as exc:
            logger.warning("Failed to save learning state: %s", exc)

    def _load_state(self) -> None:
        """Load strategy history from JSON if the file exists."""
        if not os.path.exists(self._persist_path):
            return
        try:
            with open(self._persist_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for key, rec_dict in data.get("history", {}).items():
                rec = StrategyRecord(rec_dict["issue_type"], rec_dict["strategy"])
                rec.attempts = rec_dict.get("attempts", 0)
                rec.successes = rec_dict.get("successes", 0)
                rec.total_quality_delta = rec_dict.get("avg_quality_delta", 0) * rec.attempts
                rec.reward_score = rec_dict.get("reward_score", 1.0)
                try:
                    rec.last_used = datetime.fromisoformat(rec_dict.get("last_used", ""))
                except (ValueError, TypeError):
                    rec.last_used = datetime.now()
                self._history[key] = rec

            self._action_log = data.get("action_log", [])
            logger.info("Loaded %d strategies from %s", len(self._history), self._persist_path)
        except Exception as exc:
            logger.warning("Failed to load learning state: %s", exc)
