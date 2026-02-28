"""
Production Database (Storage Layer)
====================================
Dual-mode storage: **SQLite** (persistent, default) or **in-memory**.

The public API is unchanged — callers never need to know which backend
is active.  Switch via ``Config.STORAGE_MODE`` (``"sqlite"`` | ``"memory"``).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _df_to_json(df: Any) -> Optional[str]:
    """Serialise a DataFrame to JSON for storage."""
    if df is None:
        return None
    if isinstance(df, pd.DataFrame):
        return df.to_json(orient="split", date_format="iso")
    return None


def _json_to_df(blob: Optional[str]) -> Optional[pd.DataFrame]:
    """Deserialise a JSON blob back to a DataFrame."""
    if blob is None:
        return None
    try:
        return pd.read_json(blob, orient="split")
    except Exception:
        return None


# =========================================================================
# ProductionDatabase
# =========================================================================

class ProductionDatabase:
    """Dual-mode database with identical public API.

    Parameters
    ----------
    mode : str
        ``"sqlite"`` for persistent storage, ``"memory"`` for in-process only.
    db_path : str
        Path to the SQLite file (ignored when *mode* is ``"memory"``).
    """

    def __init__(self, mode: str = "sqlite", db_path: str = "autoheal.db") -> None:
        self.mode = mode
        self.db_path = db_path

        if mode == "sqlite":
            self._conn = sqlite3.connect(db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._create_tables()
            logger.info("ProductionDatabase initialised (SQLite: %s)", db_path)
        else:
            self._conn = None
            logger.info("ProductionDatabase initialised (in-memory mode)")

        # In-memory fallback stores (always populated for fast reads)
        self.datasets: Dict[int, Dict[str, Any]] = {}
        self.actions: List[Dict[str, Any]] = []
        self.issues: List[Dict[str, Any]] = []
        self.strategy_history: List[Dict[str, Any]] = []
        self.iteration_logs: List[Dict[str, Any]] = []

        # Hydrate in-memory caches from SQLite if available
        if self._conn:
            self._hydrate_cache()

    # ------------------------------------------------------------------
    # SQLite schema
    # ------------------------------------------------------------------

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.executescript("""
        CREATE TABLE IF NOT EXISTS datasets (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT NOT NULL,
            original    TEXT,
            processed   TEXT,
            quality     REAL DEFAULT 0.0,
            issues      INTEGER DEFAULT 0,
            status      TEXT DEFAULT 'PROCESSING',
            created_at  TEXT
        );
        CREATE TABLE IF NOT EXISTS agent_actions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id  INTEGER,
            agent       TEXT,
            action_type TEXT,
            details     TEXT,
            status      TEXT DEFAULT 'PENDING',
            created_at  TEXT
        );
        CREATE TABLE IF NOT EXISTS quality_issues (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id  INTEGER,
            issue_type  TEXT,
            description TEXT,
            affected    INTEGER,
            severity    TEXT,
            created_at  TEXT
        );
        CREATE TABLE IF NOT EXISTS strategies (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            issue_type  TEXT,
            strategy    TEXT,
            delta       REAL,
            success     INTEGER,
            created_at  TEXT
        );
        CREATE TABLE IF NOT EXISTS iterations (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id  INTEGER,
            iteration   INTEGER,
            data        TEXT,
            created_at  TEXT
        );
        """)
        self._conn.commit()

    def _hydrate_cache(self) -> None:
        """Load SQLite rows into in-memory dicts for fast access."""
        cur = self._conn.cursor()
        for row in cur.execute("SELECT * FROM datasets"):
            d = dict(row)
            self.datasets[d["id"]] = {
                "DatasetName": d["name"],
                "OriginalData": _json_to_df(d["original"]),
                "ProcessedData": _json_to_df(d["processed"]),
                "DataQualityScore": d["quality"],
                "IssuesFound": d["issues"],
                "Status": d["status"],
                "ProcessingTimestamp": datetime.fromisoformat(d["created_at"]) if d["created_at"] else datetime.now(),
            }
        for row in cur.execute("SELECT * FROM agent_actions ORDER BY id"):
            d = dict(row)
            self.actions.append({
                "ID": d["id"],
                "DatasetID": d["dataset_id"],
                "AgentName": d["agent"],
                "ActionType": d["action_type"],
                "ActionDetails": d["details"],
                "ExecutionStatus": d["status"],
                "ActionTimestamp": datetime.fromisoformat(d["created_at"]) if d["created_at"] else datetime.now(),
            })
        for row in cur.execute("SELECT * FROM strategies ORDER BY id"):
            d = dict(row)
            self.strategy_history.append({
                "IssueType": d["issue_type"],
                "Strategy": d["strategy"],
                "QualityDelta": d["delta"],
                "Success": bool(d["success"]),
                "Timestamp": datetime.fromisoformat(d["created_at"]) if d["created_at"] else datetime.now(),
            })
        for row in cur.execute("SELECT * FROM iterations ORDER BY id"):
            d = dict(row)
            data = json.loads(d["data"]) if d["data"] else {}
            self.iteration_logs.append({
                "DatasetID": d["dataset_id"],
                "Iteration": d["iteration"],
                **data,
                "Timestamp": datetime.fromisoformat(d["created_at"]) if d["created_at"] else datetime.now(),
            })

    # ==================================================================
    # Dataset handling
    # ==================================================================

    def store_dataset(
        self,
        dataset_name: str,
        original_data: Any,
        processed_data: Any = None,
        quality_score: float = 0.0,
    ) -> int:
        """Store a dataset and return its integer ID."""
        now = datetime.now()

        if self._conn:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT INTO datasets (name, original, processed, quality, issues, status, created_at) VALUES (?,?,?,?,?,?,?)",
                (dataset_name, _df_to_json(original_data), _df_to_json(processed_data),
                 quality_score, 0, "PROCESSING", now.isoformat()),
            )
            self._conn.commit()
            dataset_id = cur.lastrowid
        else:
            dataset_id = len(self.datasets) + 1

        self.datasets[dataset_id] = {
            "DatasetName": dataset_name,
            "OriginalData": original_data,
            "ProcessedData": processed_data,
            "DataQualityScore": quality_score,
            "IssuesFound": 0,
            "Status": "PROCESSING",
            "ProcessingTimestamp": now,
        }
        return dataset_id

    def update_dataset_quality_score(
        self,
        dataset_id: int,
        quality_score: float,
        processed_data: Any = None,
        status: str = "COMPLETED",
    ) -> None:
        """Update quality score (and optionally processed data & status)."""
        ds = self.datasets.get(dataset_id)
        if ds is not None:
            ds["DataQualityScore"] = quality_score
            if processed_data is not None:
                ds["ProcessedData"] = processed_data
            ds["Status"] = status

        if self._conn:
            self._conn.execute(
                "UPDATE datasets SET quality=?, processed=?, status=? WHERE id=?",
                (quality_score, _df_to_json(processed_data), status, dataset_id),
            )
            self._conn.commit()

    def get_processed_data(self, dataset_id: int) -> Optional[Any]:
        ds = self.datasets.get(dataset_id)
        return ds.get("ProcessedData") if ds else None

    def get_original_data(self, dataset_id: int) -> Optional[Any]:
        ds = self.datasets.get(dataset_id)
        return ds.get("OriginalData") if ds else None

    def get_dataset_summary(self) -> pd.DataFrame:
        rows = []
        for did, data in self.datasets.items():
            rows.append({
                "ID": did,
                "DatasetName": data["DatasetName"],
                "DataQualityScore": data["DataQualityScore"],
                "IssuesFound": data.get("IssuesFound", 0),
                "Status": data["Status"],
                "ProcessingTimestamp": data["ProcessingTimestamp"],
            })
        return pd.DataFrame(rows)

    # ==================================================================
    # Quality issues
    # ==================================================================

    def log_quality_issue(
        self,
        dataset_id: int,
        issue_type: str,
        description: str,
        affected_rows: int,
        severity: str,
    ) -> None:
        now = datetime.now()
        self.issues.append({
            "DatasetID": dataset_id,
            "IssueType": issue_type,
            "IssueDescription": description,
            "AffectedRows": affected_rows,
            "Severity": severity,
            "DetectedTimestamp": now,
        })
        if self._conn:
            self._conn.execute(
                "INSERT INTO quality_issues (dataset_id, issue_type, description, affected, severity, created_at) VALUES (?,?,?,?,?,?)",
                (dataset_id, issue_type, description, affected_rows, severity, now.isoformat()),
            )
            self._conn.commit()

    def get_quality_issues(self, dataset_id: int) -> pd.DataFrame:
        rows = [i for i in self.issues if i["DatasetID"] == dataset_id]
        return pd.DataFrame(rows)

    # ==================================================================
    # Agent actions
    # ==================================================================

    def log_agent_action(
        self,
        dataset_id: int,
        agent_name: str,
        action_type: str,
        action_details: str,
        execution_status: str = "PENDING",
    ) -> int:
        now = datetime.now()
        action_id = len(self.actions) + 1

        self.actions.append({
            "ID": action_id,
            "DatasetID": dataset_id,
            "AgentName": agent_name,
            "ActionType": action_type,
            "ActionDetails": action_details,
            "ExecutionStatus": execution_status,
            "ActionTimestamp": now,
        })

        if self._conn:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT INTO agent_actions (dataset_id, agent, action_type, details, status, created_at) VALUES (?,?,?,?,?,?)",
                (dataset_id, agent_name, action_type, action_details, execution_status, now.isoformat()),
            )
            self._conn.commit()
            action_id = cur.lastrowid
            self.actions[-1]["ID"] = action_id

        return action_id

    def batch_log_agent_actions(self, actions_list: List[Dict[str, Any]]) -> List[int]:
        ids: List[int] = []
        for a in actions_list:
            ids.append(
                self.log_agent_action(
                    a.get("dataset_id", 0),
                    a.get("agent_name", ""),
                    a.get("action_type", ""),
                    a.get("action_details", ""),
                    a.get("execution_status", "PENDING"),
                )
            )
        return ids

    def update_agent_action(
        self, action_id: int, execution_status: str, human_approval: Optional[str] = None
    ) -> None:
        for action in self.actions:
            if action["ID"] == action_id:
                action["ExecutionStatus"] = execution_status
                break
        if self._conn:
            self._conn.execute(
                "UPDATE agent_actions SET status=? WHERE id=?",
                (execution_status, action_id),
            )
            self._conn.commit()

    def get_agent_actions(
        self, dataset_id: Optional[int] = None, limit: int = 50
    ) -> pd.DataFrame:
        if dataset_id is not None:
            filtered = [a for a in self.actions if a["DatasetID"] == dataset_id]
        else:
            filtered = self.actions
        return pd.DataFrame(filtered[-limit:])

    # ==================================================================
    # Strategy history
    # ==================================================================

    def log_strategy(
        self,
        issue_type: str,
        strategy_name: str,
        quality_delta: float,
        success: bool,
    ) -> None:
        now = datetime.now()
        self.strategy_history.append({
            "IssueType": issue_type,
            "Strategy": strategy_name,
            "QualityDelta": quality_delta,
            "Success": success,
            "Timestamp": now,
        })
        if self._conn:
            self._conn.execute(
                "INSERT INTO strategies (issue_type, strategy, delta, success, created_at) VALUES (?,?,?,?,?)",
                (issue_type, strategy_name, quality_delta, int(success), now.isoformat()),
            )
            self._conn.commit()

    def get_strategy_history(
        self, issue_type: Optional[str] = None, limit: int = 100
    ) -> pd.DataFrame:
        rows = self.strategy_history
        if issue_type:
            rows = [r for r in rows if r["IssueType"] == issue_type]
        return pd.DataFrame(rows[-limit:])

    # ==================================================================
    # Iteration logs
    # ==================================================================

    def log_iteration(
        self, dataset_id: int, iteration: int, data: Dict[str, Any]
    ) -> None:
        now = datetime.now()
        self.iteration_logs.append({
            "DatasetID": dataset_id,
            "Iteration": iteration,
            **data,
            "Timestamp": now,
        })
        if self._conn:
            self._conn.execute(
                "INSERT INTO iterations (dataset_id, iteration, data, created_at) VALUES (?,?,?,?)",
                (dataset_id, iteration, json.dumps(data, default=str), now.isoformat()),
            )
            self._conn.commit()

    def get_iteration_logs(self, dataset_id: int) -> pd.DataFrame:
        rows = [r for r in self.iteration_logs if r["DatasetID"] == dataset_id]
        return pd.DataFrame(rows)

    # ==================================================================
    # Reports
    # ==================================================================

    def generate_processing_report(self, dataset_id: int) -> Dict[str, Any]:
        ds = self.datasets.get(dataset_id, {})
        return {
            "dataset_id": dataset_id,
            "dataset_info": ds,
            "quality_analysis": self.get_quality_issues(dataset_id).to_dict("records"),
            "agent_actions": self.get_agent_actions(dataset_id).to_dict("records"),
            "generated_at": datetime.now().isoformat(),
        }
