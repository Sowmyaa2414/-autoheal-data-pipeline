import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import io
import json
import time

from config import Config
from database import ProductionDatabase
from agents import PipelineOrchestratorAgent, DataHealingAgent, DataQualityAgent

# --- Robust file loader for uploads ---
def load_uploaded_file(uploaded_file):
    """Robust file loader that handles different formats"""
    try:
        file_extension = uploaded_file.name.lower().split('.')[-1]
        if file_extension == 'csv':
            try:
                df = pd.read_csv(uploaded_file, encoding='utf-8')
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding='latin-1')
        elif file_extension in ['xlsx', 'xlsm']:
            df = pd.read_excel(uploaded_file, engine='openpyxl')
        elif file_extension == 'xls':
            df = pd.read_excel(uploaded_file, engine='xlrd')
        elif file_extension == 'json':
            df = pd.read_json(uploaded_file)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
        # Basic validation
        if df.empty:
            raise ValueError("File appears to be empty")
        if len(df.columns) == 0:
            raise ValueError("No columns found in file")
        return df, None
    except Exception as e:
        return None, str(e)

# Page configuration
st.set_page_config(
    page_title="AutoHeal Data Pipeline",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize components
@st.cache_resource
def init_components():
    Config.validate_config()
    db = ProductionDatabase()
    orchestrator = PipelineOrchestratorAgent(db=db)
    healing_agent = DataHealingAgent(db=db)
    quality_agent = DataQualityAgent(db=db)
    
    # Auto-start the real-time monitor for API fetching
    
    return db, orchestrator, healing_agent, quality_agent

db, orchestrator, healing_agent, quality_agent = init_components()

# Real-time notifications
# Show notifications

# Sidebar
st.sidebar.title(" AutoHeal Data Pipeline")
st.sidebar.markdown("**Automated Monitoring & Self-Healing for Data**")

page = st.sidebar.selectbox(
    "Navigate", 
    [" Upload & Process Data", "️ Settings & Health"]
)

if page == " Upload & Process Data":
    st.title(" AutoHeal Data Pipeline: Upload & Process")
    
    # Add refresh button at the top
    col1, col2 = st.columns([6, 1])
    with col1:
        st.markdown("""
        Welcome to **AutoHeal** – the automated, self-healing data pipeline.
        
        **How it works:**
        1. Upload your dataset (CSV, Excel, or JSON)
        2. The pipeline automatically detects and reports data quality issues
        3. AI proposes fixes (self-healing actions)
        4. You approve or reject each fix
        5. All actions and results are monitored and logged
        
        **Key Features:**
        - Automated data quality monitoring
        - AI-powered self-healing suggestions
        - Human-in-the-loop approvals
        - Full audit trail and monitoring
        """)
    
    with col2:
        st.write("")  # Add some spacing
        st.write("")
        
        # Show session status
        if any(key in st.session_state for key in ['uploaded_data', 'sample_data', 'processing_result']):
            st.info(" **Session Active**\nData loaded")
            
            # Show what data is currently loaded
            if 'processing_result' in st.session_state:
                st.caption(" Processing complete")
            elif 'uploaded_data' in st.session_state:
                st.caption(f" File: {st.session_state.get('file_dataset_name', 'Unknown')}")
            elif 'sample_data' in st.session_state:
                st.caption(f" Sample: {st.session_state.get('dataset_name', 'Unknown')}")
        else:
            st.success(" **Clean Session**\nReady for new data")
        
        # Simple refresh button
        if st.button(" Clear Session", help="Clear all data and start fresh"):
            # Clear all session state related to data processing
            keys_to_clear = [
                'uploaded_data', 'sample_data', 'file_dataset_name', 'dataset_name',
                'processing_result', 'current_dataset_id', 'current_df', 
                'execution_logs', 'confirm_refresh', 'approval_decisions'
            ]
            for key in keys_to_clear:
                if key in st.session_state:
                    del st.session_state[key]
            
            st.success(" Session cleared! You can now upload fresh data.")
            st.rerun()
    
    # Data Upload Section
    st.subheader(" Upload Your Data File")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Choose your data file",
            type=['csv', 'xlsx', 'json'],
            help="Upload CSV, Excel, or JSON files up to 100MB"
        )
        
        dataset_name = st.text_input(
            "Dataset Name", 
            placeholder="e.g., Sales_Q3_2025, Customer_Database, etc."
        )
    
    with col2:
        st.markdown("**Or try a sample dataset:**")
        if st.button(" Load Sales Sample"):
            # Generate sample sales data with intentional issues
            sample_data = pd.DataFrame({
                'OrderID': range(1, 501),
                'CustomerID': [f'CUST_{i:04d}' for i in range(1, 501)],
                'ProductID': [f'PROD_{i%20:03d}' for i in range(1, 501)],
                'OrderDate': pd.date_range('2025-01-01', periods=500, freq='D'),
                'Quantity': [None if i % 25 == 0 else (0 if i % 15 == 0 else i % 50 + 1) for i in range(500)],  # 4% NULL, some zeros
                'UnitPrice': [round(abs(i * 0.99 + 10), 2) if i % 30 != 0 else -round(abs(i * 0.99 + 10), 2) for i in range(500)],  # Some negative values
                'Region': [None if i % 20 == 0 else ['North', 'South', 'East', 'West'][i % 4] for i in range(500)]  # 5% NULL values
            })
            
            # Add some duplicate rows to trigger duplicate detection
            sample_data = pd.concat([sample_data, sample_data.head(10)], ignore_index=True)
            
            st.session_state.sample_data = sample_data
            st.session_state.dataset_name = "Sales_Sample_Data_With_Issues"
            st.success(" Sample data loaded with intentional quality issues! Click 'Auto-Heal Data' below to see the pipeline in action.")
            st.info(f" Sample contains: {len(sample_data)} records, {sample_data.isnull().sum().sum()} missing values, {sample_data.duplicated().sum()} duplicates")
    
    # Process uploaded file or sample data
    if uploaded_file is not None:
        with st.spinner(" Loading your data..."):
            df, error = load_uploaded_file(uploaded_file)
            if df is not None:
                st.session_state.uploaded_data = df
                st.session_state.file_dataset_name = dataset_name if dataset_name else uploaded_file.name.split('.')[0]
                st.success(f"""
                [SUCCESS] **File loaded successfully!**
                - **Rows:** {len(df):,}
                - **Columns:** {len(df.columns)}
                - **File:** {uploaded_file.name}
                - **Size:** {uploaded_file.size / 1024:.1f} KB
                """)
            else:
                st.error(f"[ERROR] **Failed to load file:** {error}")
                with st.expander("️ Need Help?"):
                    st.markdown(f"""
                    **File:** `{uploaded_file.name}`
                    **Type:** `{uploaded_file.type}`
                    **Size:** `{uploaded_file.size / 1024:.1f} KB`
                    
                    **Common Solutions:**
                    - **For Excel files:** Make sure the file isn't password protected
                    - **For CSV files:** Try saving with UTF-8 encoding
                    - **Large files:** Break into smaller chunks if over 50MB
                    - **Corrupted files:** Try opening in Excel/LibreOffice first
                    
                    **Supported Formats:** CSV, XLSX, XLS, JSON
                    """)
    
    # Display data preview
    if any(k in st.session_state for k in ['uploaded_data', 'sample_data', 'current_df']):
        # Prioritize: current_df (healed) > uploaded_data (user file) > sample_data
        if 'current_df' in st.session_state:
            df = st.session_state['current_df']
        elif 'uploaded_data' in st.session_state:
            df = st.session_state['uploaded_data']
        else:
            df = st.session_state.get('sample_data')
        current_dataset_name = st.session_state.get('file_dataset_name', st.session_state.get('dataset_name', 'Unknown'))
        
        st.subheader(" Data Preview & Quality Snapshot")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Records", len(df))
        with col2:
            st.metric("Columns", len(df.columns))
        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())
        with col4:
            st.metric("Duplicates", df.duplicated().sum())
        
        # Show data sample
        st.dataframe(df, width="stretch", height=400)
        
        # Process Dataset Button
        if st.button(" Auto-Heal Data", type="primary"):
            # Create progress tracking containers
            progress_container = st.container()
            status_container = st.container()
            
            with progress_container:
                progress_bar = st.progress(0)
                progress_text = st.empty()
            
            with status_container:
                status_text = st.empty()
            
            try:
                # Step 1: Dataset Storage (10%)
                progress_text.text(" Storing dataset in database...")
                progress_bar.progress(10)
                status_text.info(" Step 1/6: Dataset Storage - Saving your data securely...")
                
                # Step 2: Quality Analysis (30%)
                progress_text.text(" Analyzing data quality...")
                progress_bar.progress(30)
                status_text.info(" Step 2/6: Quality Analysis - Scanning for issues...")
                
                # Step 3: Healing Plan Generation (50%)
                progress_text.text(" Generating healing plan with AI...")
                progress_bar.progress(50)
                status_text.info(" Step 3/6: AI Planning - Creating intelligent healing strategies...")
                
                # Step 4: Auto-Execution (70%)
                progress_text.text("� Auto-executing high-confidence actions...")
                progress_bar.progress(70)
                status_text.info(" Step 4/6: Auto-Healing - Applying safe, automated fixes...")
                
                # Step 5: Approval Preparation (90%)
                progress_text.text(" Preparing actions for approval...")
                progress_bar.progress(90)
                status_text.info(" Step 5/6: Review Preparation - Setting up human oversight...")
                
                # Step 6: Final Summary (100%)
                progress_text.text(" Generating executive summary...")
                progress_bar.progress(100)
                status_text.info(" Step 6/6: Final Summary - Creating business impact assessment...")
                
                # Actually run the processing
                processing_result, dataset_id = orchestrator.process_dataset(df, current_dataset_name)
                
                # Clear progress indicators
                progress_container.empty()
                status_container.empty()
                
                st.session_state.processing_result = processing_result
                st.session_state.current_dataset_id = dataset_id
                # Store the dataframe WITH auto-executed changes
                st.session_state.current_df = processing_result.get('current_df', df)
                
                # Show summary of auto-executed actions
                auto_count = len(processing_result.get('auto_executed_actions', []))
                if auto_count > 0:
                    st.success(f"[SUCCESS] Auto-healing complete! {auto_count} action(s) auto-executed autonomously.")
                else:
                    st.success("[SUCCESS] Auto-healing analysis complete!")
                st.rerun()
                
            except Exception as e:
                # Clear progress indicators on error
                progress_container.empty()
                status_container.empty()
                st.error(f"Processing error: {str(e)}")

    # Display Processing Results
    if 'processing_result' in st.session_state:
        result = st.session_state.processing_result
        
        st.subheader(" Self-Healing & Monitoring Results")
        
        # Executive Summary
        if 'ai_executive_summary' in result:
            st.markdown("###  Pipeline Executive Summary")

            # Function to highlight quality score and issues in the summary
            def highlight_summary_metrics(summary_text, quality_score, issues_count):
                # Highlight quality score with color based on value
                if quality_score >= 80:
                    score_color = "#10b981"  # green-500
                elif quality_score >= 60:
                    score_color = "#f59e0b"  # amber-500
                else:
                    score_color = "#ef4444"  # red-500

                # Highlight issues count
                issues_color = "#f97316"  # orange-500

                # Replace quality score mentions
                import re
                summary_text = re.sub(
                    r'(\d+(?:\.\d+)?)/100',
                    f'<span style="color: {score_color}; font-weight: bold;">\\1/100</span>',
                    summary_text
                )

                # Replace issues count mentions
                summary_text = re.sub(
                    r'(\d+)\s*(?:issues?|problems?)',
                    f'<span style="color: {issues_color}; font-weight: bold;">\\1 issues</span>',
                    summary_text,
                    flags=re.IGNORECASE
                )

                return summary_text

            highlighted_summary = highlight_summary_metrics(
                result['ai_executive_summary'],
                result['quality_report']['quality_score'],
                len(result['quality_report']['issues'])
            )

            st.markdown(
                f'<div style="background-color: rgba(59, 130, 246, 0.1); border-left: 4px solid #3b82f6; padding: 12px; border-radius: 4px;">{highlighted_summary}</div>',
                unsafe_allow_html=True
            )
        
        # ========== AUTO-EXECUTED ACTIONS SECTION ==========
        if result.get('auto_executed_actions'):
            st.markdown("### [SUCCESS] Auto-Executed Actions (High Confidence)")
            st.success(f"Agent autonomously executed {len(result['auto_executed_actions'])} high-confidence healing actions")
            
            for i, auto_action in enumerate(result['auto_executed_actions']):
                action = auto_action['action']
                exec_log = auto_action['execution_log']
                confidence = auto_action['confidence']
                
                with st.expander(f"[SUCCESS] {action['type'].replace('_', ' ').title()} - {confidence:.0%} Confidence (Auto-Executed)", expanded=False):
                    # Show confidence and risk
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Confidence", f"{confidence:.0%}")
                    with col2:
                        st.metric("Risk Level", action.get('risk_level', 'LOW'))
                    with col3:
                        st.metric("Affected Rows", action.get('affected_rows', 0))
                    with col4:
                        status_icon = "[SUCCESS]" if exec_log['success'] else "[FAILED]"
                        st.metric("Status", f"{status_icon} {'Success' if exec_log['success'] else 'Failed'}")
                    
                    # Show reasoning (chain of thought)
                    if 'reasoning' in action:
                        st.markdown("** Agent Reasoning:**")
                        reasoning = action['reasoning']
                        
                        st.write("**Thought Process:**")
                        for thought in reasoning.get('thought_process', []):
                            st.write(f"• {thought}")
                        
                        if reasoning.get('alternatives'):
                            st.write("**Alternatives Considered:**")
                            for alt in reasoning['alternatives']:
                                st.write(f"  - {alt}")
                        
                        if reasoning.get('risks'):
                            st.warning("**Risks Identified:**")
                            for risk in reasoning['risks']:
                                st.write(f"  WARNING: {risk}")
                    
                    # Show execution details
                    st.markdown("** Execution Details:**")
                    st.write(f"**Method Used:** {action.get('recommended_method', 'N/A').replace('_', ' ').title()}")
                    st.write(f"**Column:** {action.get('column', 'Multiple')}")
                    st.write(f"**Original Shape:** {exec_log.get('original_shape', 'N/A')}")
                    st.write(f"**Final Shape:** {exec_log.get('final_shape', 'N/A')}")
                    st.write(f"**Records Modified:** {exec_log.get('records_affected', 0)}")
                    st.info(f"ℹ️ {exec_log.get('message', 'Action executed successfully')}")
        
        # ========== PENDING APPROVAL ACTIONS SECTION ==========
        if result.get('pending_approval_actions'):
            st.markdown("### ⏳ Actions Pending Your Approval")
            st.warning(f"**{len(result['pending_approval_actions'])} action(s)** need your review before execution. These have lower confidence or higher risk.")
            
            # Initialize approval tracking in session state
            if 'approval_decisions' not in st.session_state:
                st.session_state.approval_decisions = {}
            
            # Bulk action buttons
            bulk_col1, bulk_col2, bulk_col3 = st.columns([1, 1, 4])
            with bulk_col1:
                if st.button("✅ Approve All", key="approve_all_pending", type="primary"):
                    for idx, action in enumerate(result['pending_approval_actions']):
                        action_key = f"pending_{idx}"
                        if action_key not in st.session_state.approval_decisions:
                            method = action.get('recommended_method')
                            healed_df, exec_log = healing_agent.execute_healing_action(
                                st.session_state.current_df, action, method
                            )
                            st.session_state.current_df = healed_df
                            st.session_state.approval_decisions[action_key] = {
                                'status': 'APPROVED',
                                'method': method,
                                'execution_log': exec_log
                            }
                            # Log to database
                            db.log_agent_action(
                                st.session_state.get('current_dataset_id', 0),
                                "DataHealingAgent",
                                f"HUMAN_APPROVED_{action['type']}",
                                f"User approved {action['type']} for column '{action.get('column', 'multiple')}' using {method}",
                                "COMPLETED"
                            )
                    st.success("✅ All pending actions approved and executed!")
                    st.rerun()
            
            with bulk_col2:
                if st.button("❌ Reject All", key="reject_all_pending"):
                    for idx, action in enumerate(result['pending_approval_actions']):
                        action_key = f"pending_{idx}"
                        if action_key not in st.session_state.approval_decisions:
                            st.session_state.approval_decisions[action_key] = {
                                'status': 'REJECTED'
                            }
                            # Log to database
                            db.log_agent_action(
                                st.session_state.get('current_dataset_id', 0),
                                "DataHealingAgent",
                                f"HUMAN_REJECTED_{action['type']}",
                                f"User rejected {action['type']} for column '{action.get('column', 'multiple')}'",
                                "REJECTED"
                            )
                    st.info("❌ All pending actions rejected.")
                    st.rerun()
            
            # Individual action cards
            for i, action in enumerate(result['pending_approval_actions']):
                action_key = f"pending_{i}"
                confidence = action.get('confidence', 0.0)
                risk_level = action.get('risk_level', 'MEDIUM')
                
                # Check if already decided
                decision = st.session_state.approval_decisions.get(action_key)
                
                if decision:
                    # Show decision status
                    if decision['status'] == 'APPROVED':
                        st.success(f"✅ **{action['type'].replace('_', ' ').title()}** — Approved & Executed ({action.get('column', 'multiple')})")
                    else:
                        st.error(f"❌ **{action['type'].replace('_', ' ').title()}** — Rejected ({action.get('column', 'multiple')})")
                else:
                    # Show action for review
                    risk_icon = "🔴" if risk_level == 'HIGH' else "🟡" if risk_level == 'MEDIUM' else "🟢"
                    expander_label = f"{risk_icon} {action['type'].replace('_', ' ').title()} — {action.get('column', 'Multiple')} ({confidence:.0%} confidence, {risk_level} risk)"
                    
                    with st.expander(expander_label, expanded=True):
                        # Metrics row
                        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                        with m_col1:
                            st.metric("Confidence", f"{confidence:.0%}")
                        with m_col2:
                            st.metric("Risk Level", risk_level)
                        with m_col3:
                            st.metric("Affected Rows", action.get('affected_rows', 0))
                        with m_col4:
                            st.metric("Severity", action.get('severity', 'MEDIUM'))
                        
                        # Show reasoning (chain of thought)
                        if 'reasoning' in action:
                            reasoning = action['reasoning']
                            st.markdown("**🧠 Agent Reasoning:**")
                            for thought in reasoning.get('thought_process', []):
                                st.write(f"• {thought}")
                            
                            if reasoning.get('alternatives'):
                                st.write("**Alternatives Considered:**")
                                for alt in reasoning['alternatives']:
                                    st.write(f"  - {alt}")
                            
                            if reasoning.get('risks'):
                                st.warning("**⚠️ Risks Identified:**")
                                for risk in reasoning['risks']:
                                    st.write(f"  ⚠ {risk}")
                        
                        # Method selector
                        options = action.get('options', [])
                        if options:
                            option_labels = [f"{opt['method']} — {opt['description']}" for opt in options]
                            recommended_idx = 0
                            for idx, opt in enumerate(options):
                                if opt['method'] == action.get('recommended_method'):
                                    recommended_idx = idx
                                    break
                            
                            selected_option = st.selectbox(
                                "Choose healing method:",
                                option_labels,
                                index=recommended_idx,
                                key=f"method_select_{i}"
                            )
                            selected_method = options[option_labels.index(selected_option)]['method']
                        else:
                            selected_method = action.get('recommended_method', 'DELETE_ROWS')
                        
                        # Approve / Reject buttons
                        btn_col1, btn_col2 = st.columns(2)
                        with btn_col1:
                            if st.button(f"✅ Approve", key=f"approve_{i}", type="primary"):
                                healed_df, exec_log = healing_agent.execute_healing_action(
                                    st.session_state.current_df, action, selected_method
                                )
                                st.session_state.current_df = healed_df
                                st.session_state.approval_decisions[action_key] = {
                                    'status': 'APPROVED',
                                    'method': selected_method,
                                    'execution_log': exec_log
                                }
                                # Log approval
                                db.log_agent_action(
                                    st.session_state.get('current_dataset_id', 0),
                                    "DataHealingAgent",
                                    f"HUMAN_APPROVED_{action['type']}",
                                    f"User approved {action['type']} for column '{action.get('column', 'multiple')}' using method '{selected_method}' - {exec_log.get('message', '')}",
                                    "COMPLETED"
                                )
                                st.success(f"✅ Action approved and executed! {exec_log.get('message', '')}")
                                st.rerun()
                        
                        with btn_col2:
                            if st.button(f"❌ Reject", key=f"reject_{i}"):
                                st.session_state.approval_decisions[action_key] = {
                                    'status': 'REJECTED'
                                }
                                # Log rejection
                                db.log_agent_action(
                                    st.session_state.get('current_dataset_id', 0),
                                    "DataHealingAgent",
                                    f"HUMAN_REJECTED_{action['type']}",
                                    f"User rejected {action['type']} for column '{action.get('column', 'multiple')}'. Action skipped.",
                                    "REJECTED"
                                )
                                st.info(f"❌ Action rejected and skipped.")
                                st.rerun()
            
            # Show updated quality score if any approvals were made
            if st.session_state.approval_decisions:
                approved_count = sum(1 for d in st.session_state.approval_decisions.values() if d['status'] == 'APPROVED')
                rejected_count = sum(1 for d in st.session_state.approval_decisions.values() if d['status'] == 'REJECTED')
                total_pending = len(result['pending_approval_actions'])
                
                if approved_count + rejected_count > 0:
                    st.markdown("---")
                    st.markdown("#### 📊 Human Review Summary")
                    summary_col1, summary_col2, summary_col3 = st.columns(3)
                    with summary_col1:
                        st.metric("Approved", f"{approved_count}/{total_pending}")
                    with summary_col2:
                        st.metric("Rejected", f"{rejected_count}/{total_pending}")
                    with summary_col3:
                        remaining = total_pending - approved_count - rejected_count
                        st.metric("Remaining", remaining)
        

        quality_score = result['quality_report']['quality_score']
        col1, col2 = st.columns([1, 2])
        with col1:
            # Quality score gauge
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = quality_score,
                title = {'text': "Health Score"},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "yellow"},
                        {'range': [80, 100], 'color': "green"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            fig_gauge.update_layout(height=300)
            st.plotly_chart(fig_gauge, width="stretch")
        
        with col2:
            # Issues breakdown
            if result['quality_report']['issues']:
                issues_df = pd.DataFrame(result['quality_report']['issues'])
                
                fig_bar = px.bar(
                    issues_df, 
                    x='type', 
                    y='affected_rows',
                    color='severity',
                    title="Detected Issues by Type"
                )
                st.plotly_chart(fig_bar, width="stretch")
            else:
                st.success("No significant data quality issues found! Your data is healthy.")
        
        # Detailed Issues
        if result['quality_report']['issues']:
            st.markdown("###  Issue Details & Healing Suggestions")
            
            for i, issue in enumerate(result['quality_report']['issues']):
                with st.expander(f"{issue['type'].replace('_', ' ').title()} - {issue['severity']} Priority"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Affected Rows", issue['affected_rows'])
                    with col2:
                        st.metric("Percentage", f"{issue['percentage']}%")
                    with col3:
                        st.metric("Severity", issue['severity'])
                    
                    if 'column' in issue:
                        st.write(f"**Column:** {issue['column']}")
        
        
    # Monitoring Dashboard - Collapsible
    st.markdown("---")
    with st.expander(" Pipeline Monitoring", expanded=False):
        # Get dataset summary
        dataset_summary = db.get_dataset_summary()
        
        if not dataset_summary.empty:
            # Overview metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Datasets", len(dataset_summary))
            with col2:
                avg_quality = dataset_summary['DataQualityScore'].mean()
                st.metric("Avg Quality Score", f"{avg_quality:.1f}/100")
            with col3:
                total_issues = dataset_summary['IssuesFound'].sum() if 'IssuesFound' in dataset_summary.columns else 0
                st.metric("Total Issues Found", total_issues)
            with col4:
                processing_count = len(dataset_summary[dataset_summary['Status'] == 'PROCESSING'])
                st.metric("Currently Processing", processing_count)
            
            # Dataset table
            st.subheader("️ Data Processing History")
            st.dataframe(dataset_summary, width="stretch")
            
            # Quality trend
            if len(dataset_summary) > 1:
                fig_trend = px.line(
                    dataset_summary.sort_values('ProcessingTimestamp'),
                    x='ProcessingTimestamp',
                    y='DataQualityScore',
                    title="Data Health Trend Over Time"
                )
                st.plotly_chart(fig_trend, width="stretch")
        else:
            st.info("No datasets processed yet. Upload and process your first dataset!")

    # Real-Time Dashboard - Collapsible
    # Action Log - Collapsible
    with st.expander(" Action Log", expanded=False):
        with st.spinner(" Loading action history..."):
            # Get agent actions
            agent_actions = db.get_agent_actions()
        
        if not agent_actions.empty:
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Actions", len(agent_actions))
            with col2:
                completed_actions = len(agent_actions[agent_actions['ExecutionStatus'] == 'COMPLETED'])
                st.metric("Completed", completed_actions)
            with col3:
                pending_actions = len(agent_actions[agent_actions['ExecutionStatus'].isin(['PENDING_APPROVAL', 'EXECUTING'])])
                st.metric("Pending", pending_actions)
            with col4:
                unique_agents = agent_actions['AgentName'].nunique()
                st.metric("Active Agents", unique_agents)
            
            # Display recent actions
            st.subheader("Recent Actions")
            
            # Show last 10 actions
            for _, action in agent_actions.head(10).iterrows():
                # Color coding based on status
                status_color = {
                    'COMPLETED': '',
                    'EXECUTING': '', 
                    'PENDING_APPROVAL': '',
                    'FAILED': '',
                    'REJECTED': '',
                    'AUTO_APPROVED': ''
                }.get(action['ExecutionStatus'], '')
                
                with st.container():
                    col1, col2, col3 = st.columns([3, 1, 2])
                    with col1:
                        st.write(f"{status_color} **{action['AgentName']}**: {action['ActionType']}")
                    with col2:
                        st.write(f"**{action['ExecutionStatus']}**")
                    with col3:
                        st.write(f"**{action['ActionTimestamp'].strftime('%H:%M:%S')}**")
                    
                    # Show details in a smaller text
                    details = str(action['ActionDetails'])
                    if len(details) > 100:
                        details = details[:100] + "..."
                    st.caption(f"Details: {details}")
                    
                    st.divider()
        else:
            st.info("No agent actions logged yet.")

    # Download Healed Data Section
    if 'processing_result' in st.session_state and 'current_df' in st.session_state:
        st.markdown("---")
        with st.expander(" Download Healed Data", expanded=False):
            st.markdown("**Download your processed and healed dataset:**")
            
            healed_df = st.session_state.current_df
            dataset_name = st.session_state.get('dataset_name', 'processed_data')
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # CSV Download
                with st.spinner(" Preparing CSV file..."):
                    csv_data = healed_df.to_csv(index=False)
                st.download_button(
                    label=" Download as CSV",
                    data=csv_data,
                    file_name=f"{dataset_name}_healed.csv",
                    mime="text/csv",
                    key="download_csv"
                )
            
            with col2:
                # Excel Download
                from io import BytesIO
                with st.spinner(" Preparing Excel file..."):
                    buffer = BytesIO()
                    healed_df.to_excel(buffer, index=False, engine='openpyxl')
                    buffer.seek(0)
                st.download_button(
                    label=" Download as Excel",
                    data=buffer,
                    file_name=f"{dataset_name}_healed.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="download_excel"
                )
            
            with col3:
                # JSON Download
                with st.spinner(" Preparing JSON file..."):
                    json_data = healed_df.to_json(orient='records', indent=2)
                st.download_button(
                    label=" Download as JSON",
                    data=json_data,
                    file_name=f"{dataset_name}_healed.json",
                    mime="application/json",
                    key="download_json"
                )
            
            # Database Save Option
            st.markdown("###  Database Operations")
            col_db1, col_db2 = st.columns(2)
            
            with col_db1:
                if st.button(" Save to Database", key="save_to_db"):
                    try:
                        # Save healed data to database (name, data, processed_data, quality_score)
                        db_dataset_id = db.store_dataset(
                            f"HEALED_{dataset_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                            healed_df,
                            healed_df,
                            st.session_state.processing_result.get('quality_report', {}).get('quality_score', 0)
                        )
                        st.success(f" Healed data saved to database! Dataset ID: {db_dataset_id}")
                    except Exception as e:
                        st.error(f" Failed to save to database: {str(e)}")
            
            with col_db2:
                if st.button(" View in Database Browser", key="view_in_db"):
                    st.info(" Database browser feature coming soon! For now, use the 'Database Browser' page to explore saved datasets.")
            
            # Dataset Summary
            st.markdown("###  Dataset Summary")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Records", len(healed_df))
            with col2:
                st.metric("Total Columns", len(healed_df.columns))
            with col3:
                # Use final quality score if healing is completed, otherwise use original
                quality_report = st.session_state.processing_result.get('quality_report', {})
                if quality_report.get('healing_completed', False):
                    quality_score = quality_report.get('final_quality_score', quality_report.get('quality_score', 0))
                else:
                    quality_score = quality_report.get('quality_score', 0)
                st.metric("Quality Score", f"{quality_score:.1f}%")
            with col4:
                issues_count = len(st.session_state.processing_result.get('quality_report', {}).get('issues', []))
                st.metric("Issues Resolved", issues_count)

    # Real-Time API Data Feed Section
    st.markdown("---")
elif page == "️ Settings & Health":
    st.title("️ Settings & Health")
    
    # System health indicators
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Database status check (in-memory demo mode)
        try:
            _ = db.get_dataset_summary()
            st.success(" Database: In-Memory Mode (Active)")
        except Exception:
            st.error(" Database: Error")
    
    with col2:
        # API connection test  
        try:
            test_response = orchestrator.call_groq_api("test", temperature=0)
            if "offline mode" in test_response.lower():
                st.warning(" AI API: Using Fallback (Connection Issues)")
            else:
                st.success(" AI API: Connected")
        except Exception as e:
            st.error(f" AI API: Connection Failed - {str(e)[:50]}...")
            st.info(" The system will use fallback responses when API is unavailable")
    
    with col3:
        # System status
        st.success(" System: Operational")
    
    # Configuration display
    st.subheader(" System Configuration")
    
    col1, col2 = st.columns(2)
    with col1:
        config_data = {
            "Database": "MS SQL Server",
            "AI Model": Config.GROQ_MODEL,
            "Batch Size": Config.BATCH_SIZE,
            "Max File Size": f"{Config.MAX_FILE_SIZE_MB}MB",
        }
        
        for key, value in config_data.items():
            st.write(f"**{key}:** {value}")
    
    with col2:
        st.write("**Supported Formats:**")
        st.write(", ".join(Config.SUPPORTED_FILE_TYPES))
        
        # Model selection
        st.subheader(" AI Model Selection")
        current_model = Config.GROQ_MODEL
        selected_model = st.selectbox(
            "Select AI Model:", 
            Config.AVAILABLE_GROQ_MODELS,
            index=Config.AVAILABLE_GROQ_MODELS.index(current_model) if current_model in Config.AVAILABLE_GROQ_MODELS else 0
        )
        
        if st.button(" Switch Model"):
            Config.GROQ_MODEL = selected_model
            st.success(f" Switched to model: {selected_model}")
            st.info(" New model will be used for subsequent AI operations")
            st.rerun()
    
    # Database Info
    st.subheader(" Database Info")
    st.info("Running in **Demo Mode** with in-memory storage. Data is not persisted between sessions.")
    datasets_count = len(db.datasets)
    actions_count = len(db.actions)
    st.write(f"**Datasets stored:** {datasets_count}")
    st.write(f"**Actions logged:** {actions_count}")
    
    st.markdown("---")
    
    # Troubleshooting section
    st.subheader(" Troubleshooting")
    
    if st.button(" Test AI Connection"):
        with st.spinner("Testing AI API connection..."):
            try:
                test_response = orchestrator.call_groq_api("Hello, this is a test message. Please respond briefly.", temperature=0)
                if "offline mode" in test_response.lower() or "fallback" in test_response.lower():
                    st.warning("WARNING: **API Connection Issues Detected**")
                    st.write("**Response received:**")
                    st.info(test_response)
                    
                    with st.expander("️ Troubleshooting Steps"):
                        st.markdown("""
                        **Common 400 Bad Request causes:**
                        1. **Invalid API Key** - Check your GROQ_API_KEY in .env file
                        2. **Model not available** - Try switching to a different model above
                        3. **Request format issues** - Check if the current model supports the request format
                        4. **Rate limiting** - Wait a few seconds and try again
                        5. **Account issues** - Verify your Groq account status
                        
                        **Quick fixes:**
                        - Try switching to 'llama3-70b-8192' or 'mixtral-8x7b-32768'
                        - Check if your API key is valid and has credits
                        - Verify your Groq account is active
                        """)
                else:
                    st.success(" **AI API Connection Successful!**")
                    st.write("**Response received:**")
                    st.info(test_response)
                    
            except Exception as e:
                st.error(f" **AI API Test Failed:** {str(e)}")
                
                with st.expander("️ Error Details & Solutions"):
                    st.code(str(e), language="text")
                    st.markdown("""
                    **Possible solutions:**
                    1. **Check API Key:** Verify GROQ_API_KEY is correct in your .env file
                    2. **Try Different Model:** Use the model selector above
                    3. **Network Issues:** Check your internet connection
                    4. **Account Status:** Verify your Groq account has available credits
                    5. **Firewall/Proxy:** Corporate networks may block API calls
                    """)

    # Agent Learning Insights
    st.subheader(" Agent Learning Insights")
    
    if orchestrator and hasattr(orchestrator, 'learning_system'):
        learning_system = orchestrator.learning_system
        
        # Get learning insights for each agent
        agents = ['DataQualityAgent', 'DataHealingAgent', 'PipelineOrchestrator']
        
        for agent_name in agents:
            with st.expander(f" {agent_name} Learning History", expanded=False):
                try:
                    # Get agent recommendations (includes learning insights)
                    insights = learning_system.get_agent_recommendations(agent_name)
                    
                    if insights and 'error' not in insights:
                        # Display learning metrics
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            confidence = insights.get('overall_confidence', 0)
                            st.metric("Learning Confidence", f"{confidence:.1%}")
                        
                        with col2:
                            patterns_count = insights.get('learned_patterns_count', 0)
                            st.metric("Learned Patterns", patterns_count)
                        
                        with col3:
                            feedback_count = insights.get('human_feedback_insights', {}).get('feedback_count', 0)
                            st.metric("Human Feedback", feedback_count)
                        
                        # Display rejection pattern insights
                        if 'rejection_pattern_insights' in insights:
                            rejection_data = insights['rejection_pattern_insights']
                            
                            if rejection_data.get('total_rejections', 0) > 0:
                                st.markdown("####  Rejection Patterns")
                                
                                # Most rejected actions
                                if rejection_data.get('rejection_patterns'):
                                    st.write("**Most Rejected Actions:**")
                                    for action, count in sorted(rejection_data['rejection_patterns'].items(), 
                                                              key=lambda x: x[1], reverse=True)[:3]:
                                        st.write(f"- {action.replace('_', ' ').title()}: {count} times")
                                
                                # Preferred alternatives
                                if rejection_data.get('preferred_alternatives'):
                                    st.write("**Preferred Alternatives:**")
                                    for alt, count in sorted(rejection_data['preferred_alternatives'].items(), 
                                                           key=lambda x: x[1], reverse=True)[:3]:
                                        st.write(f"- {alt}: {count} times")
                                
                                # Learning insights
                                if rejection_data.get('learning_insights'):
                                    st.write("**Key Learnings:**")
                                    for insight in rejection_data['learning_insights']:
                                        st.info(f" {insight}")
                        
                        # Display human feedback insights
                        if 'human_feedback_insights' in insights:
                            feedback_data = insights['human_feedback_insights']
                            
                            if feedback_data.get('overall_satisfaction', 0) > 0:
                                st.markdown("####  Human Feedback Summary")
                                satisfaction = feedback_data['overall_satisfaction']
                                st.metric("Average Satisfaction", f"{satisfaction:.1f}/5.0")
                                
                                if feedback_data.get('improvement_areas'):
                                    st.write("**Areas for Improvement:**")
                                    for area in feedback_data['improvement_areas']:
                                        st.write(f"- {area.replace('_', ' ').title()}")
                        
                        # Display successful patterns
                        if insights.get('learned_patterns_count', 0) > 0:
                            st.markdown("####  Successful Patterns")
                            st.write(f"Agent has learned {insights['learned_patterns_count']} successful patterns from past operations.")
                            
                            # Show preferred alternatives if available
                            if 'human_preferred_alternatives' in insights:
                                st.write("**Human-Preferred Methods:**")
                                for method, count in insights['human_preferred_alternatives'].items():
                                    st.write(f"- {method}: Preferred {count} times")
                    
                    else:
                        st.info(f"No learning data available for {agent_name} yet. The agent will start learning from your interactions.")
                        
                except Exception as e:
                    st.error(f"Error loading learning insights for {agent_name}: {str(e)}")
    
    else:
        st.warning("WARNING: Learning system not available. Agent learning features are disabled.")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("** AutoHeal v1.0**")
st.sidebar.markdown("*AI Data Pipeline*")