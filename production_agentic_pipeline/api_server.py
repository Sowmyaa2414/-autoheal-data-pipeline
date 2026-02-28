"""
AutoHeal REST API
=================
FastAPI server exposing the healing pipeline as HTTP endpoints.

Start with::

    uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import io
import os
import sys
from datetime import datetime
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

import pandas as pd

# Ensure project root is on path
_project_root = os.path.abspath(os.path.dirname(__file__))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from config import Config
from core.quality_engine import QualityEngine
from core.healing_engine import HealingEngine
from core.policy_engine import PolicyEngine
from core.learning_engine import LearningEngine
from core.drift_engine import DriftEngine
from storage.database import ProductionDatabase

# ---------------------------------------------------------------------------
# App init
# ---------------------------------------------------------------------------

app = FastAPI(
    title="AutoHeal API",
    description="Self-healing data quality REST API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared resources
Config.validate_config()
db = ProductionDatabase(mode=Config.STORAGE_MODE, db_path=Config.SQLITE_DB_PATH)
learning_engine = LearningEngine()
drift_engine = DriftEngine()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health_check():
    """System health status."""
    return {
        "status": "healthy",
        "storage_mode": Config.STORAGE_MODE,
        "datasets_stored": len(db.datasets),
        "actions_logged": len(db.actions),
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/api/heal")
async def heal_dataset(
    file: UploadFile = File(...),
    dataset_name: Optional[str] = Query(None),
    dataset_type: str = Query("general"),
):
    """Upload a CSV/Excel and receive the healed version + quality report."""
    # Read uploaded file
    try:
        content = await file.read()
        ext = file.filename.lower().rsplit(".", 1)[-1] if file.filename else "csv"

        if ext == "csv":
            df = pd.read_csv(io.BytesIO(content))
        elif ext in ("xlsx", "xlsm"):
            df = pd.read_excel(io.BytesIO(content), engine="openpyxl")
        elif ext == "json":
            df = pd.read_json(io.BytesIO(content))
        else:
            raise HTTPException(400, f"Unsupported file format: {ext}")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, f"Failed to load file: {exc}")

    ds_name = dataset_name or (file.filename.rsplit(".", 1)[0] if file.filename else "uploaded")

    # Build engines
    policy = PolicyEngine(dataset_type=dataset_type)
    quality = QualityEngine(
        weights=Config.QUALITY_WEIGHTS,
        outlier_std_threshold=Config.QUALITY_RULES["outlier_std_threshold"],
        policy_engine=policy,
    )
    healer = HealingEngine(
        learning_engine=learning_engine,
        policy_engine=policy,
        outlier_std_threshold=Config.QUALITY_RULES["outlier_std_threshold"],
        max_iterations=Config.REFLECTION_LOOP["max_iterations"],
        min_improvement=Config.REFLECTION_LOOP["min_improvement_threshold"],
        convergence_patience=Config.REFLECTION_LOOP["convergence_patience"],
    )

    # Store & heal
    dataset_id = db.store_dataset(ds_name, df)
    report = healer.run_reflection_loop(
        df,
        quality_fn=lambda d: quality.analyze(d, ds_name),
        dataset_name=ds_name,
    )

    db.update_dataset_quality_score(
        dataset_id, report.final_quality_score,
        processed_data=report.healed_df, status="COMPLETED",
    )

    # Build response
    return {
        "dataset_id": dataset_id,
        "dataset_name": ds_name,
        "initial_score": round(report.initial_quality_score, 2),
        "final_score": round(report.final_quality_score, 2),
        "issues_fixed": report.total_issues_fixed,
        "iterations": len(report.iterations),
        "confidence": round(report.confidence_score, 2),
        "convergence": report.convergence_status,
        "strategies_used": report.strategy_log,
        "rows_before": len(df),
        "rows_after": len(report.healed_df),
    }


@app.get("/api/heal/{dataset_id}/download")
async def download_healed(dataset_id: int, format: str = Query("csv")):
    """Download the healed dataset."""
    data = db.get_processed_data(dataset_id)
    if data is None:
        raise HTTPException(404, "Dataset not found or not yet processed")

    if format == "csv":
        buf = io.StringIO()
        data.to_csv(buf, index=False)
        return StreamingResponse(
            io.BytesIO(buf.getvalue().encode()),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=healed_{dataset_id}.csv"},
        )
    elif format == "json":
        return JSONResponse(data.to_dict(orient="records"))
    else:
        raise HTTPException(400, "Supported formats: csv, json")


@app.get("/api/datasets")
async def list_datasets():
    """List all processed datasets."""
    summary = db.get_dataset_summary()
    if summary.empty:
        return []
    return summary.to_dict(orient="records")


@app.get("/api/datasets/{dataset_id}")
async def get_dataset(dataset_id: int):
    """Get details for a specific dataset."""
    return db.generate_processing_report(dataset_id)


@app.get("/api/actions")
async def list_actions(limit: int = Query(50)):
    """List recent agent actions."""
    actions = db.get_agent_actions(limit=limit)
    if actions.empty:
        return []
    # Convert timestamps to strings for JSON
    result = actions.copy()
    for col in result.columns:
        if result[col].dtype == "datetime64[ns]":
            result[col] = result[col].astype(str)
    return result.to_dict(orient="records")
