import pandas as pd
from datetime import datetime

class ProductionDatabase:
    """
    DEMO MODE DATABASE
    ------------------
    No real database. In-memory storage only.
    """

    def __init__(self):
        print("WARNING: Running in DEMO MODE (No real database connection)")
        self.datasets = {}
        self.actions = []
        self.issues = []

    # ==============================
    # Dataset Handling
    # ==============================

    def store_dataset(self, dataset_name, original_data, processed_data=None, quality_score=0):
        dataset_id = len(self.datasets) + 1
        self.datasets[dataset_id] = {
            "DatasetName": dataset_name,
            "OriginalData": original_data,
            "ProcessedData": processed_data,
            "DataQualityScore": quality_score,
            "IssuesFound": 0,
            "Status": "PROCESSING",
            "ProcessingTimestamp": datetime.now()
        }
        return dataset_id

    def update_dataset_quality_score(self, dataset_id, quality_score, processed_data=None, status="COMPLETED"):
        if dataset_id in self.datasets:
            self.datasets[dataset_id]["DataQualityScore"] = quality_score
            self.datasets[dataset_id]["ProcessedData"] = processed_data
            self.datasets[dataset_id]["Status"] = status

    def get_processed_data(self, dataset_id):
        if dataset_id in self.datasets:
            return self.datasets[dataset_id].get("ProcessedData")
        return None

    def get_original_data(self, dataset_id):
        if dataset_id in self.datasets:
            return self.datasets[dataset_id].get("OriginalData")
        return None

    def get_dataset_summary(self):
        summary = []
        for dataset_id, data in self.datasets.items():
            summary.append({
                "ID": dataset_id,
                "DatasetName": data["DatasetName"],
                "DataQualityScore": data["DataQualityScore"],
                "IssuesFound": data.get("IssuesFound", 0),
                "Status": data["Status"],
                "ProcessingTimestamp": data["ProcessingTimestamp"]
            })
        return pd.DataFrame(summary)

    # ==============================
    # Quality Issues
    # ==============================

    def log_quality_issue(self, dataset_id, issue_type, description, affected_rows, severity):
        self.issues.append({
            "DatasetID": dataset_id,
            "IssueType": issue_type,
            "IssueDescription": description,
            "AffectedRows": affected_rows,
            "Severity": severity,
            "DetectedTimestamp": datetime.now()
        })

    def get_quality_issues(self, dataset_id):
        issues = [i for i in self.issues if i["DatasetID"] == dataset_id]
        return pd.DataFrame(issues)

    # ==============================
    # Agent Actions
    # ==============================

    def log_agent_action(self, dataset_id, agent_name, action_type, action_details, execution_status="PENDING"):
        action_id = len(self.actions) + 1
        self.actions.append({
            "ID": action_id,
            "DatasetID": dataset_id,
            "AgentName": agent_name,
            "ActionType": action_type,
            "ActionDetails": action_details,
            "ExecutionStatus": execution_status,
            "ActionTimestamp": datetime.now()
        })
        return action_id

    def batch_log_agent_actions(self, actions_list):
        """
        Batch logging (required by Streamlit app)
        """
        action_ids = []
        for action in actions_list:
            action_id = len(self.actions) + 1
            self.actions.append({
                "ID": action_id,
                "DatasetID": action.get("dataset_id"),
                "AgentName": action.get("agent_name"),
                "ActionType": action.get("action_type"),
                "ActionDetails": action.get("action_details"),
                "ExecutionStatus": action.get("execution_status"),
                "ActionTimestamp": datetime.now()
            })
            action_ids.append(action_id)

        return action_ids

    def update_agent_action(self, action_id, execution_status, human_approval=None):
        for action in self.actions:
            if action["ID"] == action_id:
                action["ExecutionStatus"] = execution_status

    def get_agent_actions(self, dataset_id=None, limit=50):
        if dataset_id:
            actions = [a for a in self.actions if a["DatasetID"] == dataset_id]
        else:
            actions = self.actions
        return pd.DataFrame(actions[-limit:])

    # ==============================
    # Reports
    # ==============================

    def generate_processing_report(self, dataset_id):
        dataset = self.datasets.get(dataset_id, {})
        issues = self.get_quality_issues(dataset_id)
        actions = self.get_agent_actions(dataset_id)

        return {
            "dataset_id": dataset_id,
            "dataset_info": dataset,
            "quality_analysis": issues.to_dict("records"),
            "agent_actions": actions.to_dict("records"),
            "generated_at": datetime.now().isoformat()
        }