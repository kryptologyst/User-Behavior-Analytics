"""Streamlit demo application for User Behavior Analytics."""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from omegaconf import DictConfig, OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data import UBADataGenerator, UBADataProcessor
from src.eval import UBAEvaluator
from src.models import create_anomaly_detector
from src.utils import get_device, set_seed, setup_logging
from src.viz import UBAVisualizer


# Page configuration
st.set_page_config(
    page_title="User Behavior Analytics",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .alert-high {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
    }
    .alert-medium {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
    }
    .alert-low {
        background-color: #e8f5e8;
        border-left: 4px solid #4caf50;
    }
</style>
""", unsafe_allow_html=True)


class UBADemo:
    """Streamlit demo application for UBA."""
    
    def __init__(self):
        """Initialize the demo application."""
        self.config = self._load_config()
        self.data_generator = UBADataGenerator(self.config)
        self.data_processor = UBADataProcessor(self.config)
        self.evaluator = UBAEvaluator(self.config)
        self.visualizer = UBAVisualizer(self.config)
        
        # Initialize session state
        if 'data_generated' not in st.session_state:
            st.session_state.data_generated = False
        if 'models_trained' not in st.session_state:
            st.session_state.models_trained = False
        if 'session_data' not in st.session_state:
            st.session_state.session_data = None
        if 'models' not in st.session_state:
            st.session_state.models = {}
        if 'predictions' not in st.session_state:
            st.session_state.predictions = {}
    
    def _load_config(self) -> DictConfig:
        """Load configuration."""
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        return OmegaConf.load(config_path)
    
    def run(self):
        """Run the Streamlit demo."""
        # Header
        st.markdown('<h1 class="main-header">🔍 User Behavior Analytics</h1>', unsafe_allow_html=True)
        
        # Disclaimer
        st.warning("""
        **DISCLAIMER**: This is a defensive security research and educational project only. 
        Results may be inaccurate and should not be used for real security decisions. 
        This is NOT a SOC tool or production-ready security system.
        """)
        
        # Sidebar
        self._render_sidebar()
        
        # Main content
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 Overview", "🔍 Anomaly Detection", "👥 Peer Analysis", 
            "📈 Model Performance", "⚙️ Configuration"
        ])
        
        with tab1:
            self._render_overview()
        
        with tab2:
            self._render_anomaly_detection()
        
        with tab3:
            self._render_peer_analysis()
        
        with tab4:
            self._render_model_performance()
        
        with tab5:
            self._render_configuration()
    
    def _render_sidebar(self):
        """Render the sidebar controls."""
        st.sidebar.title("Controls")
        
        # Data generation
        if st.sidebar.button("🔄 Generate New Data", type="primary"):
            with st.spinner("Generating synthetic data..."):
                self._generate_data()
        
        # Model training
        if st.sidebar.button("🤖 Train Models"):
            if st.session_state.data_generated:
                with st.spinner("Training models..."):
                    self._train_models()
            else:
                st.sidebar.error("Please generate data first")
        
        # Parameters
        st.sidebar.subheader("Parameters")
        
        # Anomaly threshold
        threshold = st.sidebar.slider(
            "Anomaly Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01
        )
        st.session_state.threshold = threshold
        
        # Number of top anomalies to show
        top_k = st.sidebar.slider(
            "Top K Anomalies",
            min_value=5,
            max_value=100,
            value=20,
            step=5
        )
        st.session_state.top_k = top_k
        
        # Model selection
        if st.session_state.models_trained:
            selected_model = st.sidebar.selectbox(
                "Select Model",
                options=list(st.session_state.models.keys()),
                index=0
            )
            st.session_state.selected_model = selected_model
    
    def _generate_data(self):
        """Generate synthetic data."""
        set_seed(self.config.system.seed)
        
        user_profiles, session_data = self.data_generator.generate_dataset()
        processed_data = self.data_processor.prepare_features(session_data)
        
        st.session_state.user_profiles = user_profiles
        st.session_state.session_data = processed_data
        st.session_state.data_generated = True
        
        st.sidebar.success("Data generated successfully!")
    
    def _train_models(self):
        """Train anomaly detection models."""
        if not st.session_state.data_generated:
            return
        
        # Get feature columns
        feature_columns = st.session_state.session_data.select_dtypes(include=[np.number]).columns.tolist()
        feature_columns = [col for col in feature_columns if col not in ['is_anomaly']]
        
        X = st.session_state.session_data[feature_columns]
        
        # Train models
        model_names = ["kmeans", "isolation_forest", "one_class_svm", "autoencoder"]
        
        for model_name in model_names:
            try:
                model = create_anomaly_detector(model_name, self.config)
                model.fit(X)
                st.session_state.models[model_name] = model
                
                # Get predictions
                y_scores = model.predict(X)
                st.session_state.predictions[model_name] = y_scores
                
            except Exception as e:
                st.error(f"Failed to train {model_name}: {str(e)}")
        
        st.session_state.models_trained = True
        st.sidebar.success("Models trained successfully!")
    
    def _render_overview(self):
        """Render the overview tab."""
        st.header("📊 Dataset Overview")
        
        if not st.session_state.data_generated:
            st.info("Please generate data using the sidebar controls.")
            return
        
        session_data = st.session_state.session_data
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Sessions", len(session_data))
        
        with col2:
            st.metric("Total Users", session_data['user_id'].nunique())
        
        with col3:
            anomaly_rate = session_data['is_anomaly'].mean()
            st.metric("Anomaly Rate", f"{anomaly_rate:.1%}")
        
        with col4:
            avg_duration = session_data['login_duration'].mean()
            st.metric("Avg Session Duration", f"{avg_duration:.1f} min")
        
        # Data summary
        st.subheader("Data Summary")
        
        # Basic statistics
        st.dataframe(session_data.describe())
        
        # Department distribution
        col1, col2 = st.columns(2)
        
        with col1:
            dept_counts = session_data['department'].value_counts()
            fig = px.pie(
                values=dept_counts.values,
                names=dept_counts.index,
                title="Sessions by Department"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            location_counts = session_data['location'].value_counts()
            fig = px.bar(
                x=location_counts.index,
                y=location_counts.values,
                title="Sessions by Location"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Session patterns
        st.subheader("Session Patterns")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Sessions by hour
            hourly_sessions = session_data.groupby('hour_of_day').size()
            fig = px.line(
                x=hourly_sessions.index,
                y=hourly_sessions.values,
                title="Sessions by Hour of Day"
            )
            fig.update_xaxes(title="Hour of Day")
            fig.update_yaxes(title="Number of Sessions")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Sessions by day of week
            daily_sessions = session_data.groupby('day_of_week').size()
            day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            fig = px.bar(
                x=[day_names[i] for i in daily_sessions.index],
                y=daily_sessions.values,
                title="Sessions by Day of Week"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    def _render_anomaly_detection(self):
        """Render the anomaly detection tab."""
        st.header("🔍 Anomaly Detection")
        
        if not st.session_state.models_trained:
            st.info("Please train models using the sidebar controls.")
            return
        
        selected_model = st.session_state.get('selected_model', 'kmeans')
        threshold = st.session_state.get('threshold', 0.5)
        top_k = st.session_state.get('top_k', 20)
        
        # Get predictions
        y_scores = st.session_state.predictions[selected_model]
        session_data = st.session_state.session_data.copy()
        session_data['anomaly_score'] = y_scores
        
        # Anomaly distribution
        col1, col2 = st.columns(2)
        
        with col1:
            # Score distribution
            fig = px.histogram(
                session_data,
                x='anomaly_score',
                nbins=50,
                title=f"Anomaly Score Distribution ({selected_model})"
            )
            fig.add_vline(x=threshold, line_dash="dash", line_color="red", 
                         annotation_text=f"Threshold: {threshold}")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Score vs actual anomalies
            fig = px.box(
                session_data,
                x='is_anomaly',
                y='anomaly_score',
                title="Score Distribution by True Label"
            )
            fig.add_hline(y=threshold, line_dash="dash", line_color="red")
            st.plotly_chart(fig, use_container_width=True)
        
        # Top anomalies
        st.subheader(f"Top {top_k} Most Anomalous Sessions")
        
        top_anomalies = session_data.nlargest(top_k, 'anomaly_score')
        
        # Display table
        display_columns = [
            'user_id', 'timestamp', 'login_duration', 'files_accessed',
            'failed_logins', 'department', 'location', 'anomaly_score', 'is_anomaly'
        ]
        
        st.dataframe(
            top_anomalies[display_columns],
            use_container_width=True
        )
        
        # Anomaly details
        if st.checkbox("Show Anomaly Details"):
            selected_idx = st.selectbox(
                "Select Session",
                options=top_anomalies.index,
                format_func=lambda x: f"Session {x} (Score: {top_anomalies.loc[x, 'anomaly_score']:.3f})"
            )
            
            if selected_idx:
                session = top_anomalies.loc[selected_idx]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Session Information")
                    st.write(f"**User ID:** {session['user_id']}")
                    st.write(f"**Timestamp:** {session['timestamp']}")
                    st.write(f"**Department:** {session['department']}")
                    st.write(f"**Location:** {session['location']}")
                    st.write(f"**Anomaly Score:** {session['anomaly_score']:.4f}")
                    st.write(f"**Is True Anomaly:** {'Yes' if session['is_anomaly'] else 'No'}")
                
                with col2:
                    st.subheader("Activity Metrics")
                    st.write(f"**Login Duration:** {session['login_duration']:.1f} minutes")
                    st.write(f"**Files Accessed:** {session['files_accessed']}")
                    st.write(f"**Failed Logins:** {session['failed_logins']}")
                    st.write(f"**Bytes Transferred:** {session['bytes_transferred']:,}")
                    st.write(f"**Pages Viewed:** {session['pages_viewed']}")
    
    def _render_peer_analysis(self):
        """Render the peer analysis tab."""
        st.header("👥 Peer Group Analysis")
        
        if not st.session_state.data_generated:
            st.info("Please generate data using the sidebar controls.")
            return
        
        session_data = st.session_state.session_data
        
        # Peer group selection
        group_type = st.selectbox(
            "Select Peer Group Type",
            options=['department', 'location', 'role_level'],
            index=0
        )
        
        # Get anomaly scores if available
        if st.session_state.models_trained:
            selected_model = st.session_state.get('selected_model', 'kmeans')
            y_scores = st.session_state.predictions[selected_model]
            session_data = session_data.copy()
            session_data['anomaly_score'] = y_scores
            
            # Peer group analysis
            st.subheader(f"Anomaly Scores by {group_type.title()}")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Box plot
                fig = px.box(
                    session_data,
                    x=group_type,
                    y='anomaly_score',
                    title=f"Anomaly Score Distribution by {group_type.title()}"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Mean scores
                group_stats = session_data.groupby(group_type)['anomaly_score'].agg(['mean', 'std', 'count'])
                group_stats = group_stats.sort_values('mean', ascending=True)
                
                fig = px.bar(
                    x=group_stats['mean'],
                    y=group_stats.index,
                    orientation='h',
                    title=f"Mean Anomaly Score by {group_type.title()}"
                )
                fig.update_xaxes(title="Mean Anomaly Score")
                fig.update_yaxes(title=group_type.title())
                st.plotly_chart(fig, use_container_width=True)
            
            # Group statistics table
            st.subheader("Group Statistics")
            st.dataframe(group_stats, use_container_width=True)
            
            # Anomaly rate by group
            st.subheader("Anomaly Rate by Group")
            anomaly_rates = session_data.groupby(group_type)['is_anomaly'].agg(['mean', 'count'])
            anomaly_rates.columns = ['Anomaly Rate', 'Total Sessions']
            anomaly_rates['Anomaly Rate'] = anomaly_rates['Anomaly Rate'].round(3)
            
            st.dataframe(anomaly_rates, use_container_width=True)
        
        else:
            st.info("Train models to see peer group analysis with anomaly scores.")
    
    def _render_model_performance(self):
        """Render the model performance tab."""
        st.header("📈 Model Performance")
        
        if not st.session_state.models_trained:
            st.info("Please train models using the sidebar controls.")
            return
        
        session_data = st.session_state.session_data
        y_true = session_data['is_anomaly']
        
        # Calculate metrics for each model
        metrics_data = []
        
        for model_name, y_scores in st.session_state.predictions.items():
            metrics = self.evaluator.evaluate_model(y_true, y_scores)
            metrics_data.append({
                'Model': model_name,
                'AUCPR': metrics['aucpr'],
                'AUROC': metrics['auroc'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score'],
                'Accuracy': metrics['accuracy']
            })
        
        metrics_df = pd.DataFrame(metrics_data)
        
        # Performance comparison
        st.subheader("Model Performance Comparison")
        st.dataframe(metrics_df, use_container_width=True)
        
        # Performance charts
        col1, col2 = st.columns(2)
        
        with col1:
            # AUCPR comparison
            fig = px.bar(
                metrics_df,
                x='Model',
                y='AUCPR',
                title='AUCPR Comparison'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # AUROC comparison
            fig = px.bar(
                metrics_df,
                x='Model',
                y='AUROC',
                title='AUROC Comparison'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # ROC and PR curves
        st.subheader("ROC and Precision-Recall Curves")
        
        model_selection = st.selectbox(
            "Select Model for Curves",
            options=list(st.session_state.predictions.keys()),
            index=0
        )
        
        y_scores = st.session_state.predictions[model_selection]
        
        col1, col2 = st.columns(2)
        
        with col1:
            # ROC curve
            from sklearn.metrics import roc_curve, auc
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            roc_auc = auc(fpr, tpr)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                name=f'ROC curve (AUC = {roc_auc:.2f})',
                line=dict(color='darkorange', width=2)
            ))
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode='lines',
                name='Random classifier',
                line=dict(color='navy', width=2, dash='dash')
            ))
            fig.update_layout(
                title=f'ROC Curve - {model_selection}',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Precision-Recall curve
            from sklearn.metrics import precision_recall_curve, average_precision_score
            precision, recall, _ = precision_recall_curve(y_true, y_scores)
            avg_precision = average_precision_score(y_true, y_scores)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=recall, y=precision,
                mode='lines',
                name=f'PR curve (AP = {avg_precision:.2f})',
                line=dict(color='darkorange', width=2)
            ))
            fig.update_layout(
                title=f'Precision-Recall Curve - {model_selection}',
                xaxis_title='Recall',
                yaxis_title='Precision'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    def _render_configuration(self):
        """Render the configuration tab."""
        st.header("⚙️ Configuration")
        
        st.subheader("Current Configuration")
        
        # Display current config
        config_dict = OmegaConf.to_container(self.config, resolve=True)
        
        # System configuration
        st.subheader("System Configuration")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**Random Seed:** {config_dict['system']['seed']}")
            st.write(f"**Device:** {config_dict['system']['device']}")
            st.write(f"**Batch Size:** {config_dict['system']['batch_size']}")
        
        with col2:
            st.write(f"**Number of Workers:** {config_dict['system']['num_workers']}")
            st.write(f"**Logging Level:** {config_dict['logging']['level']}")
        
        # Model configuration
        st.subheader("Model Configuration")
        st.write(f"**Default Model:** {config_dict['model']['name']}")
        
        # Data configuration
        st.subheader("Data Configuration")
        data_config = config_dict['data']['synthetic_data']
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**Number of Users:** {data_config['n_users']}")
            st.write(f"**Number of Sessions:** {data_config['n_sessions']}")
        
        with col2:
            st.write(f"**Anomaly Ratio:** {data_config['anomaly_ratio']}")
            st.write(f"**Random State:** {data_config['random_state']}")
        
        # Evaluation configuration
        st.subheader("Evaluation Configuration")
        eval_config = config_dict['evaluation']
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**K Values:** {eval_config['k_values']}")
            st.write(f"**TPR Thresholds:** {eval_config['tpr_thresholds']}")
        
        with col2:
            st.write(f"**Metrics:** {eval_config['metrics']}")
        
        # Privacy configuration
        st.subheader("Privacy Configuration")
        privacy_config = config_dict['data']['privacy']
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**Hash Identifiers:** {privacy_config['hash_identifiers']}")
            st.write(f"**Anonymize IPs:** {privacy_config['anonymize_ips']}")
        
        with col2:
            st.write(f"**Remove PII:** {privacy_config['remove_pii']}")
            st.write(f"**Synthetic Only:** {privacy_config['synthetic_only']}")


def main():
    """Main entry point for the Streamlit demo."""
    demo = UBADemo()
    demo.run()


if __name__ == "__main__":
    main()
