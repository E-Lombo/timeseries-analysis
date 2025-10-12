#!/usr/bin/env python3
"""
Plotting and Visualization Utilities for Time Series Analysis
============================================================

Comprehensive visualization functions for EDA, model diagnostics,
and glucose time-series analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from typing import Dict, List, Tuple, Optional, Union, Any
from scipy import stats
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class TimeSeriesPlotter:
    """
    Comprehensive plotting utilities for time series analysis.
    """
    
    def __init__(self, figsize_default: Tuple[int, int] = (12, 6)):
        """
        Initialize the plotter with default settings.
        
        Parameters:
        -----------
        figsize_default : tuple
            Default figure size
        """
        self.figsize_default = figsize_default
        self.color_palette = sns.color_palette("husl", 10)
        
    def plot_time_series(self, df: pd.DataFrame, columns: List[str], 
                        timestamp_col: str = 'Timestamp',
                        title: str = "Time Series Plot",
                        figsize: Optional[Tuple[int, int]] = None,
                        save_path: Optional[str] = None) -> None:
        """
        Plot multiple time series on the same or separate subplots.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Dataframe with time series data
        columns : List[str]
            Columns to plot
        timestamp_col : str
            Timestamp column name
        title : str
            Plot title
        figsize : tuple, optional
            Figure size
        save_path : str, optional
            Path to save figure
        """
        figsize = figsize or self.figsize_default
        
        # Ensure timestamp column is datetime
        if timestamp_col in df.columns:
            df = df.copy()
            df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        
        # Check if columns exist
        available_columns = [col for col in columns if col in df.columns]
        if not available_columns:
            print("No valid columns found for plotting")
            return
        
        # Create subplots if more than 3 columns, otherwise single plot
        if len(available_columns) > 3:
            n_rows = (len(available_columns) + 1) // 2
            fig, axes = plt.subplots(n_rows, 2, figsize=(figsize[0], figsize[1] * n_rows // 2))
            axes = axes.flatten() if n_rows > 1 else [axes]
            
            for i, col in enumerate(available_columns):
                if i < len(axes):
                    if timestamp_col in df.columns:
                        axes[i].plot(df[timestamp_col], df[col], label=col, alpha=0.7)
                    else:
                        axes[i].plot(df.index, df[col], label=col, alpha=0.7)
                    axes[i].set_title(f'{col} Over Time')
                    axes[i].set_ylabel(col)
                    axes[i].grid(True, alpha=0.3)
                    axes[i].tick_params(axis='x', rotation=45)
            
            # Hide empty subplots
            for i in range(len(available_columns), len(axes)):
                axes[i].set_visible(False)
                
        else:
            fig, ax = plt.subplots(figsize=figsize)
            
            for i, col in enumerate(available_columns):
                color = self.color_palette[i % len(self.color_palette)]
                if timestamp_col in df.columns:
                    ax.plot(df[timestamp_col], df[col], label=col, alpha=0.7, color=color)
                else:
                    ax.plot(df.index, df[col], label=col, alpha=0.7, color=color)
            
            ax.set_ylabel('Values')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis='x', rotation=45)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_glucose_meal_response(self, df: pd.DataFrame, 
                                 glucose_col: str = 'Libre GL',
                                 minutes_col: str = 'Minutes_from_meal',
                                 meal_info_cols: List[str] = None,
                                 figsize: Optional[Tuple[int, int]] = None) -> None:
        """
        Plot glucose response around meal times.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Meal window dataframe
        glucose_col : str
            Glucose column name
        minutes_col : str
            Minutes from meal column
        meal_info_cols : List[str]
            Additional meal information columns to display
        figsize : tuple, optional
            Figure size
        """
        figsize = figsize or (14, 8)
        
        if glucose_col not in df.columns or minutes_col not in df.columns:
            print(f"Required columns not found: {glucose_col}, {minutes_col}")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # Main glucose response plot
        axes[0, 0].scatter(df[minutes_col], df[glucose_col], alpha=0.6, s=20)
        axes[0, 0].axvline(x=0, color='red', linestyle='--', alpha=0.8, label='Meal Time')
        
        # Add trend line
        valid_data = df[[minutes_col, glucose_col]].dropna()
        if len(valid_data) > 10:
            z = np.polyfit(valid_data[minutes_col], valid_data[glucose_col], 2)
            p = np.poly1d(z)
            x_trend = np.linspace(valid_data[minutes_col].min(), valid_data[minutes_col].max(), 100)
            axes[0, 0].plot(x_trend, p(x_trend), 'orange', alpha=0.8, linewidth=2, label='Trend')
        
        axes[0, 0].set_xlabel('Minutes from Meal')
        axes[0, 0].set_ylabel(f'{glucose_col} (mg/dL)')
        axes[0, 0].set_title('Glucose Response to Meal')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Glucose distribution by meal phase
        df_copy = df.copy()
        df_copy['meal_phase'] = pd.cut(df_copy[minutes_col], 
                                     bins=[-np.inf, -60, 0, 60, 120, np.inf],
                                     labels=['Pre-1h', 'Pre-meal', 'Post-1h', 'Post-2h', 'Post-late'])
        
        phase_data = [df_copy[df_copy['meal_phase'] == phase][glucose_col].dropna() 
                     for phase in df_copy['meal_phase'].cat.categories]
        phase_labels = df_copy['meal_phase'].cat.categories
        
        axes[0, 1].boxplot([data.values for data in phase_data if len(data) > 0], 
                          labels=[label for i, label in enumerate(phase_labels) if len(phase_data[i]) > 0])
        axes[0, 1].set_ylabel(f'{glucose_col} (mg/dL)')
        axes[0, 1].set_title('Glucose Distribution by Meal Phase')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Rate of change analysis
        df_sorted = df.sort_values(minutes_col)
        df_sorted['glucose_rate'] = df_sorted[glucose_col].diff() / df_sorted[minutes_col].diff()
        
        axes[1, 0].scatter(df_sorted[minutes_col], df_sorted['glucose_rate'], alpha=0.6, s=20)
        axes[1, 0].axvline(x=0, color='red', linestyle='--', alpha=0.8, label='Meal Time')
        axes[1, 0].axhline(y=0, color='black', linestyle='-', alpha=0.5)
        axes[1, 0].set_xlabel('Minutes from Meal')
        axes[1, 0].set_ylabel('Glucose Rate of Change (mg/dL/min)')
        axes[1, 0].set_title('Glucose Rate of Change')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Meal composition impact (if available)
        meal_cols = [col for col in ['Meal_Calories', 'Meal_Carbs', 'Meal_Protein', 'Meal_Fat'] 
                    if col in df.columns]
        
        if meal_cols:
            # Use the first available meal column
            meal_col = meal_cols[0]
            
            # Create bins for meal sizes
            meal_bins = pd.qcut(df[meal_col].dropna(), q=3, labels=['Low', 'Medium', 'High'], duplicates='drop')
            df_with_bins = df.copy()
            df_with_bins['meal_size'] = meal_bins
            
            for size in ['Low', 'Medium', 'High']:
                size_data = df_with_bins[df_with_bins['meal_size'] == size]
                if len(size_data) > 0:
                    axes[1, 1].scatter(size_data[minutes_col], size_data[glucose_col], 
                                     label=f'{size} {meal_col.replace("Meal_", "")}', alpha=0.6, s=20)
            
            axes[1, 1].axvline(x=0, color='red', linestyle='--', alpha=0.8, label='Meal Time')
            axes[1, 1].set_xlabel('Minutes from Meal')
            axes[1, 1].set_ylabel(f'{glucose_col} (mg/dL)')
            axes[1, 1].set_title(f'Glucose Response by {meal_col.replace("Meal_", "")} Level')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'No meal composition\ndata available', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        plt.show()
    
    def plot_correlation_matrix(self, df: pd.DataFrame, 
                              columns: Optional[List[str]] = None,
                              method: str = 'pearson',
                              figsize: Optional[Tuple[int, int]] = None,
                              annot: bool = True) -> None:
        """
        Plot correlation matrix heatmap.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        columns : List[str], optional
            Specific columns to include
        method : str
            Correlation method ('pearson', 'spearman', 'kendall')
        figsize : tuple, optional
            Figure size
        annot : bool
            Whether to annotate correlation values
        """
        figsize = figsize or (10, 8)
        
        # Select columns
        if columns:
            df_corr = df[columns].select_dtypes(include=[np.number])
        else:
            df_corr = df.select_dtypes(include=[np.number])
        
        if df_corr.empty:
            print("No numeric columns found for correlation analysis")
            return
        
        # Calculate correlation matrix
        corr_matrix = df_corr.corr(method=method)
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        plt.figure(figsize=figsize)
        sns.heatmap(corr_matrix, mask=mask, annot=annot, cmap='coolwarm', center=0,
                   square=True, fmt='.2f', cbar_kws={"shrink": .8})
        plt.title(f'Correlation Matrix ({method.title()})')
        plt.tight_layout()
        plt.show()
    
    def plot_distribution_analysis(self, df: pd.DataFrame, columns: List[str],
                                 figsize: Optional[Tuple[int, int]] = None) -> None:
        """
        Plot distribution analysis for multiple columns.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        columns : List[str]
            Columns to analyze
        figsize : tuple, optional
            Figure size
        """
        available_columns = [col for col in columns if col in df.columns]
        if not available_columns:
            print("No valid columns found")
            return
        
        n_cols = min(3, len(available_columns))
        n_rows = (len(available_columns) + n_cols - 1) // n_cols
        
        figsize = figsize or (5 * n_cols, 4 * n_rows)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        
        if n_rows == 1 and n_cols == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes
        else:
            axes = axes.flatten()
        
        for i, col in enumerate(available_columns):
            if i < len(axes):
                data = df[col].dropna()
                
                if len(data) == 0:
                    axes[i].text(0.5, 0.5, f'No data for {col}', 
                               ha='center', va='center', transform=axes[i].transAxes)
                    continue
                
                # Histogram with KDE
                axes[i].hist(data, bins=30, density=True, alpha=0.7, edgecolor='black')
                
                try:
                    # Overlay normal distribution
                    mu, sigma = stats.norm.fit(data)
                    x = np.linspace(data.min(), data.max(), 100)
                    axes[i].plot(x, stats.norm.pdf(x, mu, sigma), 'r-', 
                               label=f'Normal fit (μ={mu:.2f}, σ={sigma:.2f})')
                    axes[i].legend()
                except:
                    pass
                
                axes[i].set_title(f'Distribution: {col}')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('Density')
                axes[i].grid(True, alpha=0.3)
        
        # Hide empty subplots
        for i in range(len(available_columns), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.show()
    
    def plot_acf_pacf(self, series: pd.Series, lags: int = 40, 
                     figsize: Optional[Tuple[int, int]] = None,
                     title: str = "ACF and PACF Analysis") -> None:
        """
        Plot ACF and PACF for time series analysis.
        
        Parameters:
        -----------
        series : pd.Series
            Time series data
        lags : int
            Number of lags to display
        figsize : tuple, optional
            Figure size
        title : str
            Plot title
        """
        from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
        
        figsize = figsize or (14, 6)
        series_clean = series.dropna()
        
        if len(series_clean) < 10:
            print("Insufficient data for ACF/PACF analysis")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        try:
            plot_acf(series_clean, lags=min(lags, len(series_clean)//4), ax=ax1, alpha=0.05)
            ax1.set_title('Autocorrelation Function (ACF)')
            ax1.grid(True, alpha=0.3)
            
            plot_pacf(series_clean, lags=min(lags, len(series_clean)//4), ax=ax2, alpha=0.05, method='ywm')
            ax2.set_title('Partial Autocorrelation Function (PACF)')
            ax2.grid(True, alpha=0.3)
            
        except Exception as e:
            print(f"Error plotting ACF/PACF: {e}")
            ax1.text(0.5, 0.5, 'ACF plot failed', ha='center', va='center', transform=ax1.transAxes)
            ax2.text(0.5, 0.5, 'PACF plot failed', ha='center', va='center', transform=ax2.transAxes)
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()
    
    def plot_forecast_results(self, historical_data: pd.Series, forecast_data: pd.Series,
                            confidence_intervals: Optional[pd.DataFrame] = None,
                            actual_future: Optional[pd.Series] = None,
                            model_name: str = "Model",
                            figsize: Optional[Tuple[int, int]] = None) -> None:
        """
        Plot forecast results with confidence intervals.
        
        Parameters:
        -----------
        historical_data : pd.Series
            Historical time series data
        forecast_data : pd.Series
            Forecast values
        confidence_intervals : pd.DataFrame, optional
            Confidence intervals for forecast
        actual_future : pd.Series, optional
            Actual future values for comparison
        model_name : str
            Model name for title
        figsize : tuple, optional
            Figure size
        """
        figsize = figsize or (14, 8)
        
        plt.figure(figsize=figsize)
        
        # Plot historical data (last 50 points)
        hist_recent = historical_data.tail(min(50, len(historical_data)))
        plt.plot(hist_recent.index, hist_recent.values, 'b-', label='Historical Data', alpha=0.7)
        
        # Plot forecast
        plt.plot(forecast_data.index, forecast_data.values, 'r-', 
                label='Forecast', linewidth=2, marker='o', markersize=4)
        
        # Plot confidence intervals
        if confidence_intervals is not None:
            lower_bound = confidence_intervals.iloc[:, 0]
            upper_bound = confidence_intervals.iloc[:, 1]
            plt.fill_between(forecast_data.index, lower_bound, upper_bound, 
                           alpha=0.3, color='red', label='Confidence Interval')
        
        # Plot actual future data if available
        if actual_future is not None:
            future_aligned = actual_future.loc[forecast_data.index]
            if not future_aligned.empty:
                plt.plot(future_aligned.index, future_aligned.values, 'go-', 
                        label='Actual Future', markersize=6, alpha=0.8)
        
        plt.axvline(x=forecast_data.index[0], color='gray', linestyle='--', 
                   alpha=0.7, label='Forecast Start')
        
        plt.title(f'{model_name} Forecast Results')
        plt.xlabel('Time')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_residual_analysis(self, residuals: pd.Series, fitted_values: Optional[pd.Series] = None,
                             model_name: str = "Model", figsize: Optional[Tuple[int, int]] = None) -> None:
        """
        Comprehensive residual analysis plots.
        
        Parameters:
        -----------
        residuals : pd.Series
            Model residuals
        fitted_values : pd.Series, optional
            Model fitted values
        model_name : str
            Model name for titles
        figsize : tuple, optional
            Figure size
        """
        figsize = figsize or (15, 10)
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        
        residuals_clean = residuals.dropna()
        
        # 1. Residuals over time
        axes[0, 0].plot(residuals_clean.index, residuals_clean.values, alpha=0.7)
        axes[0, 0].axhline(y=0, color='red', linestyle='--', alpha=0.8)
        axes[0, 0].set_title('Residuals Over Time')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Residuals histogram
        axes[0, 1].hist(residuals_clean, bins=30, density=True, alpha=0.7, edgecolor='black')
        
        # Overlay normal distribution
        try:
            mu, sigma = stats.norm.fit(residuals_clean)
            x = np.linspace(residuals_clean.min(), residuals_clean.max(), 100)
            axes[0, 1].plot(x, stats.norm.pdf(x, mu, sigma), 'r-', 
                           label=f'Normal (μ={mu:.3f}, σ={sigma:.3f})')
            axes[0, 1].legend()
        except:
            pass
        
        axes[0, 1].set_title('Residuals Distribution')
        axes[0, 1].set_xlabel('Residuals')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Q-Q plot
        try:
            stats.probplot(residuals_clean, dist="norm", plot=axes[0, 2])
            axes[0, 2].set_title('Q-Q Plot')
            axes[0, 2].grid(True, alpha=0.3)
        except:
            axes[0, 2].text(0.5, 0.5, 'Q-Q plot failed', ha='center', va='center', 
                           transform=axes[0, 2].transAxes)
        
        # 4. ACF of residuals
        try:
            from statsmodels.graphics.tsaplots import plot_acf
            plot_acf(residuals_clean, lags=min(40, len(residuals_clean)//4), ax=axes[1, 0], alpha=0.05)
            axes[1, 0].set_title('ACF of Residuals')
            axes[1, 0].grid(True, alpha=0.3)
        except:
            axes[1, 0].text(0.5, 0.5, 'ACF plot failed', ha='center', va='center', 
                           transform=axes[1, 0].transAxes)
        
        # 5. Residuals vs fitted values
        if fitted_values is not None:
            fitted_clean = fitted_values.dropna()
            if len(fitted_clean) == len(residuals_clean):
                axes[1, 1].scatter(fitted_clean, residuals_clean, alpha=0.6)
                axes[1, 1].axhline(y=0, color='red', linestyle='--', alpha=0.8)
                axes[1, 1].set_xlabel('Fitted Values')
                axes[1, 1].set_ylabel('Residuals')
                axes[1, 1].set_title('Residuals vs Fitted Values')
                axes[1, 1].grid(True, alpha=0.3)
            else:
                axes[1, 1].text(0.5, 0.5, 'Length mismatch', ha='center', va='center', 
                               transform=axes[1, 1].transAxes)
        else:
            axes[1, 1].text(0.5, 0.5, 'No fitted values\nprovided', ha='center', va='center', 
                           transform=axes[1, 1].transAxes)
        
        # 6. Scale-location plot
        if fitted_values is not None and len(fitted_values.dropna()) == len(residuals_clean):
            sqrt_abs_residuals = np.sqrt(np.abs(residuals_clean))
            axes[1, 2].scatter(fitted_clean, sqrt_abs_residuals, alpha=0.6)
            axes[1, 2].set_xlabel('Fitted Values')
            axes[1, 2].set_ylabel('√|Residuals|')
            axes[1, 2].set_title('Scale-Location Plot')
            axes[1, 2].grid(True, alpha=0.3)
        else:
            axes[1, 2].text(0.5, 0.5, 'Scale-location plot\nnot available', 
                           ha='center', va='center', transform=axes[1, 2].transAxes)
        
        plt.suptitle(f'{model_name} - Residual Analysis')
        plt.tight_layout()
        plt.show()
    
    def plot_feature_importance(self, importance_dict: Dict[str, float], 
                              top_k: int = 15, title: str = "Feature Importance",
                              figsize: Optional[Tuple[int, int]] = None) -> None:
        """
        Plot feature importance.
        
        Parameters:
        -----------
        importance_dict : dict
            Dictionary of feature names and importance scores
        top_k : int
            Number of top features to display
        title : str
            Plot title
        figsize : tuple, optional
            Figure size
        """
        figsize = figsize or (10, max(6, top_k * 0.3))
        
        # Sort features by importance
        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        if not sorted_features:
            print("No feature importance data provided")
            return
        
        features, importance_scores = zip(*sorted_features)
        
        plt.figure(figsize=figsize)
        bars = plt.barh(range(len(features)), importance_scores, alpha=0.8)
        
        # Color gradient
        colors = plt.cm.viridis(np.linspace(0, 1, len(bars)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        plt.yticks(range(len(features)), features)
        plt.xlabel('Importance Score')
        plt.title(title)
        plt.gca().invert_yaxis()  # Highest importance at top
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.show()
    
    def create_interactive_glucose_plot(self, df: pd.DataFrame, 
                                      glucose_col: str = 'Libre GL',
                                      timestamp_col: str = 'Timestamp') -> None:
        """
        Create interactive plotly visualization for glucose data.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Glucose data
        glucose_col : str
            Glucose column name
        timestamp_col : str
            Timestamp column name
        """
        try:
            fig = go.Figure()
            
            # Add glucose trace
            fig.add_trace(go.Scatter(
                x=df[timestamp_col],
                y=df[glucose_col],
                mode='lines+markers',
                name='Glucose Level',
                line=dict(color='blue', width=2),
                marker=dict(size=4)
            ))
            
            # Add meal markers if available
            meal_cols = [col for col in df.columns if 'Meal_' in col]
            if meal_cols and 'Minutes_from_meal' in df.columns:
                meal_times = df[df['Minutes_from_meal'] == 0]
                if not meal_times.empty:
                    fig.add_trace(go.Scatter(
                        x=meal_times[timestamp_col],
                        y=meal_times[glucose_col],
                        mode='markers',
                        name='Meal Times',
                        marker=dict(color='red', size=10, symbol='triangle-up')
                    ))
            
            fig.update_layout(
                title='Interactive Glucose Monitoring',
                xaxis_title='Time',
                yaxis_title='Glucose Level (mg/dL)',
                hovermode='x unified',
                showlegend=True
            )
            
            fig.show()
            
        except ImportError:
            print("Plotly not available. Install with: pip install plotly")
        except Exception as e:
            print(f"Error creating interactive plot: {e}")


# Example usage and testing
if __name__ == "__main__":
    # Generate sample data for testing
    np.random.seed(42)
    n = 200
    
    dates = pd.date_range('2025-01-01', periods=n, freq='15min')
    glucose = 120 + 30 * np.sin(np.arange(n) * 2 * np.pi / 96) + np.random.normal(0, 10, n)
    heart_rate = 70 + 10 * np.sin(np.arange(n) * 2 * np.pi / 48) + np.random.normal(0, 5, n)
    
    sample_df = pd.DataFrame({
        'Timestamp': dates,
        'Libre GL': glucose,
        'HR': heart_rate,
        'Minutes_from_meal': np.random.randint(-120, 180, n),
        'Meal_Calories': np.random.randint(200, 800, n),
        'Meal_Carbs': np.random.randint(20, 100, n)
    })
    
    # Test plotter
    plotter = TimeSeriesPlotter()
    
    print("Testing time series plotting...")
    plotter.plot_time_series(sample_df, ['Libre GL', 'HR'], title="Sample Health Data")
    
    print("Testing glucose meal response plotting...")
    plotter.plot_glucose_meal_response(sample_df)
    
    print("Testing correlation matrix...")
    plotter.plot_correlation_matrix(sample_df)
    
    print("Testing distribution analysis...")
    plotter.plot_distribution_analysis(sample_df, ['Libre GL', 'HR', 'Meal_Calories'])
    
    print("Testing ACF/PACF...")
    plotter.plot_acf_pacf(sample_df['Libre GL'])
    
    print("All plotting tests completed!")