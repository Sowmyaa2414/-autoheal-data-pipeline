"""
Agent Learning System - Enables AI agents to learn from their actions and improve over time
Uses in-memory storage (no external database required).
"""
import json
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional


class AgentLearningSystem:
    """
    Core learning engine that enables agents to learn from their actions,
    successes, failures, and human feedback to continuously improve performance.
    All data is stored in-memory (demo mode).
    """

    def __init__(self, db=None):
        # db parameter kept for backward compatibility but not used for queries
        self._actions: List[Dict] = []
        self._patterns: Dict[str, Dict] = {}
        self._feedback: List[Dict] = []
        self.learning_data: Dict[str, Dict] = {}
        print("AgentLearningSystem initialized (in-memory mode)")

    # ------------------------------------------------------------------
    # Action logging
    # ------------------------------------------------------------------

    def log_agent_action(self, agent_name: str, action_type: str, context: str,
                         input_data: Dict, output_data: Dict, success: bool,
                         execution_time: float = 0.0, error_message: str = None):
        """Log an agent action for learning analysis"""
        try:
            outcome = "SUCCESS" if success else "FAILED"
            success_score = 1.0 if success else 0.0

            self._actions.append({
                "AgentName": agent_name,
                "ActionType": action_type,
                "Context": context,
                "InputData": input_data,
                "OutputData": output_data,
                "Outcome": outcome,
                "SuccessScore": success_score,
                "ExecutionTime": execution_time,
                "ErrorMessage": error_message,
                "LearningTimestamp": datetime.now(),
            })

            self.update_learning_patterns(agent_name, action_type, success, context)
        except Exception as e:
            print(f"Error logging agent action: {e}")

    # ------------------------------------------------------------------
    # Pattern tracking
    # ------------------------------------------------------------------

    def update_learning_patterns(self, agent_name: str, action_type: str, success: bool, context: str):
        """Update learning patterns based on action outcomes"""
        try:
            pattern_key = f"{agent_name}::{action_type}_{context}"

            if pattern_key in self._patterns:
                p = self._patterns[pattern_key]
                p["total_attempts"] += 1
                if success:
                    p["successful_attempts"] += 1
                p["success_rate"] = p["successful_attempts"] / p["total_attempts"]
                p["confidence"] = min(p["total_attempts"] / 10.0, 1.0)
                p["last_updated"] = datetime.now()
            else:
                self._patterns[pattern_key] = {
                    "agent_name": agent_name,
                    "pattern_type": f"{action_type}_{context}",
                    "total_attempts": 1,
                    "successful_attempts": 1 if success else 0,
                    "success_rate": 1.0 if success else 0.0,
                    "confidence": 0.1,
                    "context": context,
                    "action_type": action_type,
                    "last_updated": datetime.now(),
                }
        except Exception as e:
            print(f"Error updating learning patterns: {e}")

    # ------------------------------------------------------------------
    # Recommendations
    # ------------------------------------------------------------------

    def get_agent_recommendations(self, agent_name: str, context: str = None) -> Dict[str, Any]:
        """Get learned recommendations for an agent based on historical performance"""
        try:
            # Filter patterns for this agent with reasonable confidence
            relevant = [
                p for p in self._patterns.values()
                if p["agent_name"] == agent_name and p["confidence"] > 0.3
            ]
            relevant.sort(key=lambda p: (p["success_rate"], p["confidence"]), reverse=True)

            recommendations: Dict[str, Any] = {
                "agent_name": agent_name,
                "context": context,
                "confidence_level": "learning",
                "recommendations": {},
                "learned_preferences": {},
            }

            if relevant:
                total_confidence = sum(p["confidence"] for p in relevant)
                successful_patterns = [
                    {
                        "pattern": p["pattern_type"],
                        "success_rate": p["success_rate"],
                        "confidence": p["confidence"],
                        "data": {
                            "total_attempts": p["total_attempts"],
                            "successful_attempts": p["successful_attempts"],
                            "context": p["context"],
                            "action_type": p["action_type"],
                        },
                    }
                    for p in relevant
                    if p["success_rate"] > 0.7
                ]

                if agent_name == "DataQualityAgent":
                    recommendations.update(self._generate_quality_recommendations(successful_patterns))
                elif agent_name == "DataHealingAgent":
                    recommendations.update(self._generate_healing_recommendations(successful_patterns))
                elif agent_name == "PipelineOrchestrator":
                    recommendations.update(self._generate_orchestrator_recommendations(successful_patterns))

                recommendations["overall_confidence"] = min(total_confidence / max(len(relevant), 1), 1.0)
                recommendations["learned_patterns_count"] = len(successful_patterns)

            # Human feedback insights
            feedback_insights = self.analyze_human_feedback(agent_name)
            if feedback_insights:
                recommendations["human_feedback_insights"] = feedback_insights

            # Rejection pattern insights
            rejection_insights = self.analyze_rejection_patterns(agent_name)
            if rejection_insights:
                recommendations["rejection_pattern_insights"] = rejection_insights
                if agent_name == "DataHealingAgent" and rejection_insights.get("preferred_alternatives"):
                    recommendations["human_preferred_alternatives"] = rejection_insights["preferred_alternatives"]

            return recommendations

        except Exception as e:
            print(f"Error getting agent recommendations: {e}")
            return {"agent_name": agent_name, "context": context, "error": str(e)}

    # ------------------------------------------------------------------
    # Recommendation generators (unchanged logic)
    # ------------------------------------------------------------------

    def _generate_quality_recommendations(self, patterns: List[Dict]) -> Dict[str, Any]:
        recommendations = {
            "severity_thresholds": {"null_high": 15, "null_medium": 8, "duplicate_high": 10, "duplicate_medium": 5,
                                    "outlier_high": 5, "outlier_medium": 2},
            "focus_areas": ["completeness", "consistency", "validity"],
            "quality_weights": {"completeness": 0.4, "consistency": 0.3, "uniqueness": 0.3},
        }
        for pattern in patterns:
            if "null_handling" in pattern["pattern"] and pattern["success_rate"] > 0.8:
                recommendations["severity_thresholds"]["null_high"] = min(
                    20, recommendations["severity_thresholds"]["null_high"] + 2
                )
            if "quality_analysis" in pattern["pattern"]:
                if pattern["data"].get("context") == "financial_data":
                    recommendations["focus_areas"].append("accuracy")
        return recommendations

    def _generate_healing_recommendations(self, patterns: List[Dict]) -> Dict[str, Any]:
        recommendations = {
            "preferred_methods": {
                "null_handling": {"numeric": "FILL_MEDIAN", "categorical": "FILL_MODE"},
                "duplicate_handling": "KEEP_FIRST",
                "outlier_handling": "CAP_OUTLIERS",
            },
            "execution_order": ["HANDLE_NULLS", "REMOVE_DUPLICATES", "HANDLE_OUTLIERS"],
        }
        for pattern in patterns:
            if "FILL_MEDIAN" in pattern["pattern"] and pattern["success_rate"] > 0.9:
                recommendations["preferred_methods"]["null_handling"]["numeric"] = "FILL_MEDIAN"
            elif "FILL_MEAN" in pattern["pattern"] and pattern["success_rate"] > 0.85:
                recommendations["preferred_methods"]["null_handling"]["numeric"] = "FILL_MEAN"
        return recommendations

    def _generate_orchestrator_recommendations(self, patterns: List[Dict]) -> Dict[str, Any]:
        recommendations = {
            "auto_approval_threshold": 0.1,
            "quality_score_threshold": 85.0,
            "safe_actions": ["HANDLE_NULLS", "REMOVE_DUPLICATES"],
            "human_approval_needed": ["HANDLE_OUTLIERS", "DELETE_COLUMNS"],
        }
        for pattern in patterns:
            if "auto_approved" in pattern["pattern"] and pattern["success_rate"] > 0.95:
                recommendations["auto_approval_threshold"] = min(
                    0.15, recommendations["auto_approval_threshold"] + 0.02
                )
        return recommendations

    # ------------------------------------------------------------------
    # Human feedback
    # ------------------------------------------------------------------

    def store_human_feedback(self, agent_name: str, action_id: int = None,
                             feedback_type: str = "general", feedback_text: str = "",
                             rating: int = 3, context: str = ""):
        """Store human feedback for agent learning"""
        try:
            self._feedback.append({
                "AgentName": agent_name,
                "ActionID": action_id,
                "FeedbackType": feedback_type,
                "FeedbackText": feedback_text,
                "Rating": rating,
                "Context": context,
                "FeedbackTimestamp": datetime.now(),
            })
            print(f"Human feedback stored for {agent_name}")
            self.update_patterns_from_feedback(agent_name, rating, feedback_text, context)
        except Exception as e:
            print(f"Error storing human feedback: {e}")

    def parse_and_store_nlp_feedback(self, agent_name: str, feedback_text: str,
                                     rating: int = 3, context: str = "", action_id: int = None):
        """Parse free-text human feedback into structured signals"""
        try:
            raw_text = feedback_text or ""
            text = raw_text.lower()

            parsed = {
                "suggested_method": None,
                "target": None,
                "severity_hint": None,
                "notes": raw_text,
            }

            if "median" in text:
                parsed["suggested_method"] = "FILL_MEDIAN"
            elif "mean" in text or "average" in text:
                parsed["suggested_method"] = "FILL_MEAN"
            elif "mode" in text or "most common" in text:
                parsed["suggested_method"] = "FILL_MODE"

            if "duplicate" in text:
                parsed["target"] = "duplicates"
            if "null" in text or "missing" in text or "nan" in text:
                parsed["target"] = "nulls"
            if "outlier" in text or "cap" in text:
                parsed["target"] = "outliers"

            if "high" in text or "severe" in text:
                parsed["severity_hint"] = "HIGH"
            elif "low" in text or "minor" in text:
                parsed["severity_hint"] = "LOW"

            self.store_human_feedback(
                agent_name=agent_name, action_id=action_id,
                feedback_type="nlp_parsed", feedback_text=raw_text,
                rating=rating, context=context,
            )

            try:
                if parsed["suggested_method"]:
                    self.update_method_preference(agent_name, parsed["suggested_method"], True)
                if rating >= 4:
                    self.reinforce_patterns(agent_name, context or parsed.get("target", ""), 1.05)
                elif rating <= 2:
                    self.reinforce_patterns(agent_name, context or parsed.get("target", ""), 0.9)
            except Exception as e:
                print(f"Error applying parsed feedback signals: {e}")

            return parsed
        except Exception as e:
            print(f"Error parsing/storing NLP feedback: {e}")
            return None

    def update_patterns_from_feedback(self, agent_name: str, rating: int, feedback_text: str, context: str):
        """Update learning patterns based on human feedback"""
        try:
            if rating >= 4:
                self.reinforce_patterns(agent_name, context, 1.1)
            elif rating <= 2:
                self.reinforce_patterns(agent_name, context, 0.9)

            if "median" in feedback_text.lower():
                self.update_method_preference(agent_name, "median_preferred", True)
            elif "mean" in feedback_text.lower() and rating <= 2:
                self.update_method_preference(agent_name, "mean_preferred", False)
        except Exception as e:
            print(f"Error updating patterns from feedback: {e}")

    def reinforce_patterns(self, agent_name: str, context: str, multiplier: float):
        """Reinforce or penalize patterns based on feedback"""
        try:
            for key, p in self._patterns.items():
                if p["agent_name"] == agent_name and context in key:
                    p["success_rate"] = min(1.0, p["success_rate"] * multiplier)
                    p["confidence"] = min(1.0, p["confidence"] * multiplier)
                    p["last_updated"] = datetime.now()
        except Exception as e:
            print(f"Error reinforcing patterns: {e}")

    def update_method_preference(self, agent_name: str, preference: str, value: bool):
        """Update method preferences based on feedback (placeholder)"""
        pass

    # ------------------------------------------------------------------
    # Analysis helpers
    # ------------------------------------------------------------------

    def analyze_human_feedback(self, agent_name: str) -> Dict[str, Any]:
        """Analyze human feedback patterns for an agent"""
        try:
            cutoff = datetime.now() - timedelta(days=30)
            recent = [
                f for f in self._feedback
                if f["AgentName"] == agent_name and f["FeedbackTimestamp"] >= cutoff
            ]

            analysis: Dict[str, Any] = {
                "overall_satisfaction": 0.0,
                "feedback_count": 0,
                "common_suggestions": [],
                "improvement_areas": [],
            }

            if recent:
                # Group by feedback type
                by_type: Dict[str, List[Dict]] = {}
                for fb in recent:
                    by_type.setdefault(fb["FeedbackType"], []).append(fb)

                total_rating = 0
                total_count = 0
                for ftype, items in by_type.items():
                    avg_rating = sum(i["Rating"] for i in items) / len(items)
                    total_rating += avg_rating * len(items)
                    total_count += len(items)
                    if avg_rating < 3.0:
                        analysis["improvement_areas"].append(ftype)

                if total_count > 0:
                    analysis["overall_satisfaction"] = total_rating / total_count
                    analysis["feedback_count"] = total_count

            return analysis
        except Exception as e:
            print(f"Error analyzing human feedback: {e}")
            return {}

    def analyze_rejection_patterns(self, agent_name: str) -> Dict[str, Any]:
        """Analyze patterns in human rejections (returns empty in demo mode)"""
        return {
            "total_rejections": 0,
            "rejection_patterns": {},
            "preferred_alternatives": {},
            "common_rejection_reasons": [],
            "learning_insights": [],
        }

    def load_learning_history(self):
        """Load existing learning data (no-op in demo mode)"""
        print("Learning history: in-memory mode, no history to load")

    # ------------------------------------------------------------------
    # Stats helpers (kept for compatibility)
    # ------------------------------------------------------------------

    def get_success_rate(self, agent_name: str, days_back: int = 30) -> float:
        cutoff = datetime.now() - timedelta(days=days_back)
        relevant = [
            a for a in self._actions
            if a["AgentName"] == agent_name and a["LearningTimestamp"] >= cutoff
        ]
        if not relevant:
            return 100.0
        return (sum(a["SuccessScore"] for a in relevant) / len(relevant)) * 100.0

    def get_total_actions_count(self, agent_name: str, days_back: int = 30) -> int:
        cutoff = datetime.now() - timedelta(days=days_back)
        return len([
            a for a in self._actions
            if a["AgentName"] == agent_name and a["LearningTimestamp"] >= cutoff
        ])

    def analyze_success_failure_patterns(self, agent_name: str) -> Dict[str, List[str]]:
        patterns: Dict[str, List[str]] = {"successful_patterns": [], "failure_patterns": []}
        cutoff = datetime.now() - timedelta(days=60)
        relevant = [
            a for a in self._actions
            if a["AgentName"] == agent_name and a["LearningTimestamp"] >= cutoff
        ]
        # Group by action type
        by_type: Dict[str, List[Dict]] = {}
        for a in relevant:
            by_type.setdefault(a["ActionType"], []).append(a)
        for atype, items in by_type.items():
            if len(items) >= 3:
                avg = sum(i["SuccessScore"] for i in items) / len(items)
                desc = f"{atype} (Success: {avg * 100:.1f}%, Count: {len(items)})"
                if avg >= 0.8:
                    patterns["successful_patterns"].append(desc)
                elif avg <= 0.4:
                    patterns["failure_patterns"].append(desc)
        return patterns

    def generate_learning_summary(self, agent_name: str) -> Dict[str, Any]:
        try:
            summary: Dict[str, Any] = {
                "agent_name": agent_name,
                "total_actions": self.get_total_actions_count(agent_name, 90),
                "success_rate": self.get_success_rate(agent_name, 90),
                "learning_confidence": "low",
                "recent_improvements": [],
                "recommended_focus_areas": [],
            }
            if summary["total_actions"] > 50:
                summary["learning_confidence"] = "high"
            elif summary["total_actions"] > 20:
                summary["learning_confidence"] = "medium"

            pats = self.analyze_success_failure_patterns(agent_name)
            summary["successful_patterns"] = pats["successful_patterns"]
            summary["failure_patterns"] = pats["failure_patterns"]

            fb = self.analyze_human_feedback(agent_name)
            if fb:
                summary["human_satisfaction"] = fb.get("overall_satisfaction", 3.0)
                summary["feedback_count"] = fb.get("feedback_count", 0)
                summary["improvement_areas"] = fb.get("improvement_areas", [])

            return summary
        except Exception as e:
            print(f"Error generating learning summary: {e}")
            return {"agent_name": agent_name, "error": str(e)}
