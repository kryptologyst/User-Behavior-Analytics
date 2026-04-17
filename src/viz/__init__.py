"""Visualization utilities for User Behavior Analytics."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

from ..utils import get_current_timestamp


class UBAVisualizer:
    """Visualization utilities for User Behavior Analytics."""
    
    def __init__(self, config):
        """Initialize UBA visualizer.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_anomaly_scores(
        self,
        data: pd.DataFrame,
        score_column: str = "anomaly_score",
        label_column: str = "is_anomaly",
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot anomaly scores distribution.
        
        Args:
            data: DataFrame with anomaly scores and labels
            score_column: Column containing anomaly scores
            label_column: Column containing true labels
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Score distribution
        axes[0, 0].hist(data[score_column], bins=50, alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Anomaly Score Distribution')
        axes[0, 0].set_xlabel('Anomaly Score')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Score by label
        normal_scores = data[data[label_column] == 0][score_column]
        anomaly_scores = data[data[label_column] == 1][score_column]
        
        axes[0, 1].hist(normal_scores, bins=30, alpha=0.7, label='Normal', color='blue')
        axes[0, 1].hist(anomaly_scores, bins=30, alpha=0.7, label='Anomaly', color='red')
        axes[0, 1].set_title('Score Distribution by Label')
        axes[0, 1].set_xlabel('Anomaly Score')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Box plot
        data_box = [normal_scores, anomaly_scores]
        axes[1, 0].boxplot(data_box, labels=['Normal', 'Anomaly'])
        axes[1, 0].set_title('Score Distribution Box Plot')
        axes[1, 0].set_ylabel('Anomaly Score')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Violin plot
        sns.violinplot(data=data, x=label_column, y=score_column, ax=axes[1, 1])
        axes[1, 1].set_title('Score Distribution Violin Plot')
        axes[1, 1].set_xlabel('Is Anomaly')
        axes[1, 1].set_ylabel('Anomaly Score')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_scores: np.ndarray,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot ROC curve.
        
        Args:
            y_true: True binary labels
            y_scores: Anomaly scores
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        from sklearn.metrics import roc_curve, auc
        
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random classifier')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic (ROC) Curve')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_scores: np.ndarray,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot precision-recall curve.
        
        Args:
            y_true: True binary labels
            y_scores: Anomaly scores
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        from sklearn.metrics import precision_recall_curve, average_precision_score
        
        precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
        avg_precision = average_precision_score(y_true, y_scores)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        ax.plot(recall, precision, color='darkorange', lw=2,
                label=f'PR curve (AP = {avg_precision:.2f})')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve')
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_feature_importance(
        self,
        feature_names: List[str],
        importance_scores: np.ndarray,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot feature importance.
        
        Args:
            feature_names: List of feature names
            importance_scores: Importance scores for each feature
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        # Sort features by importance
        sorted_indices = np.argsort(importance_scores)[::-1]
        sorted_features = [feature_names[i] for i in sorted_indices]
        sorted_scores = importance_scores[sorted_indices]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        bars = ax.barh(range(len(sorted_features)), sorted_scores)
        ax.set_yticks(range(len(sorted_features)))
        ax.set_yticklabels(sorted_features)
        ax.set_xlabel('Feature Importance')
        ax.set_title('Feature Importance for Anomaly Detection')
        ax.grid(True, alpha=0.3)
        
        # Color bars by importance
        colors = plt.cm.viridis(np.linspace(0, 1, len(sorted_features)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_session_timeline(
        self,
        data: pd.DataFrame,
        user_id: str,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot session timeline for a specific user.
        
        Args:
            data: DataFrame with session data
            user_id: User ID to plot
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        user_data = data[data['user_id'] == user_id].sort_values('timestamp')
        
        fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True)
        
        # Login duration over time
        axes[0].plot(user_data['timestamp'], user_data['login_duration'], 
                    marker='o', linewidth=2, markersize=4)
        axes[0].set_ylabel('Login Duration (min)')
        axes[0].set_title(f'Session Timeline for User {user_id}')
        axes[0].grid(True, alpha=0.3)
        
        # Files accessed over time
        axes[1].plot(user_data['timestamp'], user_data['files_accessed'], 
                    marker='s', linewidth=2, markersize=4, color='green')
        axes[1].set_ylabel('Files Accessed')
        axes[1].grid(True, alpha=0.3)
        
        # Failed logins over time
        axes[2].plot(user_data['timestamp'], user_data['failed_logins'], 
                    marker='^', linewidth=2, markersize=4, color='red')
        axes[2].set_ylabel('Failed Logins')
        axes[2].set_xlabel('Timestamp')
        axes[2].grid(True, alpha=0.3)
        
        # Rotate x-axis labels
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_peer_group_analysis(
        self,
        data: pd.DataFrame,
        group_column: str,
        score_column: str,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot peer group analysis.
        
        Args:
            data: DataFrame with group and score information
            group_column: Column containing group identifiers
            score_column: Column containing anomaly scores
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Box plot by group
        sns.boxplot(data=data, x=group_column, y=score_column, ax=axes[0, 0])
        axes[0, 0].set_title('Anomaly Scores by Peer Group')
        axes[0, 0].set_xticklabels(axes[0, 0].get_xticklabels(), rotation=45)
        
        # Violin plot by group
        sns.violinplot(data=data, x=group_column, y=score_column, ax=axes[0, 1])
        axes[0, 1].set_title('Score Distribution by Peer Group')
        axes[0, 1].set_xticklabels(axes[0, 1].get_xticklabels(), rotation=45)
        
        # Group statistics
        group_stats = data.groupby(group_column)[score_column].agg(['mean', 'std', 'count'])
        
        # Mean scores by group
        axes[1, 0].bar(group_stats.index, group_stats['mean'])
        axes[1, 0].set_title('Mean Anomaly Score by Group')
        axes[1, 0].set_xlabel('Group')
        axes[1, 0].set_ylabel('Mean Score')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Group sizes
        axes[1, 1].bar(group_stats.index, group_stats['count'])
        axes[1, 1].set_title('Group Sizes')
        axes[1, 1].set_xlabel('Group')
        axes[1, 1].set_ylabel('Number of Sessions')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_interactive_dashboard(
        self,
        data: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Create interactive dashboard using Plotly.
        
        Args:
            data: DataFrame with session data
            save_path: Path to save the HTML file
            
        Returns:
            Plotly figure
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Session Duration vs Files Accessed', 
                          'Anomaly Score Distribution',
                          'Sessions Over Time',
                          'Department Analysis'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Scatter plot: Duration vs Files
        fig.add_trace(
            go.Scatter(
                x=data['login_duration'],
                y=data['files_accessed'],
                mode='markers',
                marker=dict(
                    color=data['anomaly_score'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Anomaly Score")
                ),
                text=data['user_id'],
                hovertemplate='<b>User:</b> %{text}<br>' +
                             '<b>Duration:</b> %{x:.1f} min<br>' +
                             '<b>Files:</b> %{y}<br>' +
                             '<b>Anomaly Score:</b> %{marker.color:.3f}<extra></extra>',
                name='Sessions'
            ),
            row=1, col=1
        )
        
        # Histogram: Anomaly scores
        fig.add_trace(
            go.Histogram(
                x=data['anomaly_score'],
                nbinsx=50,
                name='Score Distribution',
                marker_color='lightblue'
            ),
            row=1, col=2
        )
        
        # Line plot: Sessions over time
        daily_sessions = data.groupby(data['timestamp'].dt.date).size()
        fig.add_trace(
            go.Scatter(
                x=daily_sessions.index,
                y=daily_sessions.values,
                mode='lines+markers',
                name='Daily Sessions',
                line=dict(color='green')
            ),
            row=2, col=1
        )
        
        # Bar chart: Department analysis
        dept_stats = data.groupby('department')['anomaly_score'].mean().sort_values(ascending=True)
        fig.add_trace(
            go.Bar(
                x=dept_stats.values,
                y=dept_stats.index,
                orientation='h',
                name='Avg Anomaly Score',
                marker_color='orange'
            ),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title='User Behavior Analytics Dashboard',
            height=800,
            showlegend=False,
            template='plotly_white'
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Login Duration (min)", row=1, col=1)
        fig.update_yaxes(title_text="Files Accessed", row=1, col=1)
        fig.update_xaxes(title_text="Anomaly Score", row=1, col=2)
        fig.update_yaxes(title_text="Frequency", row=1, col=2)
        fig.update_xaxes(title_text="Date", row=2, col=1)
        fig.update_yaxes(title_text="Number of Sessions", row=2, col=1)
        fig.update_xaxes(title_text="Average Anomaly Score", row=2, col=2)
        fig.update_yaxes(title_text="Department", row=2, col=2)
        
        if save_path:
            fig.write_html(save_path)
        
        return fig
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title('Confusion Matrix')
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
