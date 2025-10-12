#!/usr/bin/env python3
"""
Model Evaluation Module for Time Series Analysis
===============================================

Comprehensive model evaluation, metrics, and diagnostics
for glucose time-series prediction models.

Author: [Your Name]
Created: October 11, 2025
"""

import numpy as np
import pandas as pd
import warnings
from typing import Dict, List, Tuple, Optional, Union, Any
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Metrics imports
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error, explained_variance_score
)

class ModelEvaluator:
    """
    Comprehensive model evaluation and comparison toolkit.
    """
    
    def __init__(self):
        """Initialize the model evaluator."""
        self.evaluation_results = {}
        self.comparison_data = []
        
    def calculate_regression_metrics(self, y_true: Union[pd.Series, np.ndarray], 
                                   y_pred: Union[pd.Series, np.ndarray],
                                   model_name: str = "model") -> Dict[str, float]:
        """
        Calculate comprehensive regression metrics.
        
        Parameters:
        -----------
        y_true : array-like
            True target values
        y_pred : array-like
            Predicted values
        model_name : str
            Name of the model for identification
            
        Returns:
        --------
        dict : Dictionary of metrics
        """
        # Ensure numpy arrays and handle missing values
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        
        # Remove NaN values
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true_clean = y_true[mask]
        y_pred_clean = y_pred[mask]
        
        if len(y_true_clean) == 0:
            return {'error': 'No valid data points for evaluation'}
        
        metrics = {}
        
        try:
            # Basic metrics
            metrics['mse'] = mean_squared_error(y_true_clean, y_pred_clean)
            metrics['rmse'] = np.sqrt(metrics['mse'])
            metrics['mae'] = mean_absolute_error(y_true_clean, y_pred_clean)
            metrics['r2'] = r2_score(y_true_clean, y_pred_clean)
            metrics['explained_variance'] = explained_variance_score(y_true_clean, y_pred_clean)
            
            # Additional metrics
            metrics['mape'] = self._calculate_mape(y_true_clean, y_pred_clean)
            metrics['smape'] = self._calculate_smape(y_true_clean, y_pred_clean)
            metrics['mean_bias'] = np.mean(y_pred_clean - y_true_clean)
            metrics['std_bias'] = np.std(y_pred_clean - y_true_clean)
            
            # Percentage improvements (relative to naive forecast)
            naive_forecast = np.full_like(y_true_clean, np.mean(y_true_clean))
            naive_mse = mean_squared_error(y_true_clean, naive_forecast)
            metrics['mse_improvement'] = (naive_mse - metrics['mse']) / naive_mse * 100
            
            # Error statistics
            residuals = y_true_clean - y_pred_clean
            metrics['residual_mean'] = np.mean(residuals)
            metrics['residual_std'] = np.std(residuals)
            metrics['residual_skew'] = stats.skew(residuals)
            metrics['residual_kurtosis'] = stats.kurtosis(residuals)
            
            # Directional accuracy (for time series)
            if len(y_true_clean) > 1:
                true_direction = np.diff(y_true_clean) > 0
                pred_direction = np.diff(y_pred_clean) > 0
                metrics['directional_accuracy'] = np.mean(true_direction == pred_direction)
            else:
                metrics['directional_accuracy'] = np.nan
            
            # Theil's U statistic
            metrics['theil_u'] = self._calculate_theil_u(y_true_clean, y_pred_clean)
            
        except Exception as e:
            metrics['error'] = str(e)
            
        # Store results
        self.evaluation_results[model_name] = {
            'metrics': metrics,
            'y_true': y_true_clean,
            'y_pred': y_pred_clean,
            'n_samples': len(y_true_clean)
        }
        
        return metrics
    
    def _calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Percentage Error."""
        try:
            return mean_absolute_percentage_error(y_true, y_pred)
        except:
            # Fallback calculation avoiding division by zero
            mask = y_true != 0
            if np.sum(mask) == 0:
                return np.nan
            return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def _calculate_smape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Symmetric Mean Absolute Percentage Error."""
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        mask = denominator != 0
        if np.sum(mask) == 0:
            return np.nan
        return np.mean(np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100
    
    def _calculate_theil_u(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Theil's U statistic."""
        try:
            if len(y_true) < 2:
                return np.nan
            
            # Theil's U1
            numerator = np.sqrt(np.mean((y_pred - y_true) ** 2))
            denominator = np.sqrt(np.mean(y_true ** 2)) + np.sqrt(np.mean(y_pred ** 2))
            
            if denominator == 0:
                return np.nan
            
            return numerator / denominator
        
        except:
            return np.nan
    
    def time_series_cross_validation(self, model, X: pd.DataFrame, y: pd.Series,
                                   n_splits: int = 5, test_size_ratio: float = 0.2) -> Dict[str, Any]:
        """
        Perform time series cross-validation.
        
        Parameters:
        -----------
        model : sklearn estimator
            Model to evaluate
        X : pd.DataFrame
            Feature matrix
        y : pd.Series
            Target series
        n_splits : int
            Number of CV splits
        test_size_ratio : float
            Proportion of data for testing in each split
            
        Returns:
        --------
        dict : Cross-validation results
        """
        try:
            from sklearn.model_selection import TimeSeriesSplit
            
            tscv = TimeSeriesSplit(n_splits=n_splits, test_size=int(len(X) * test_size_ratio))
            
            cv_scores = {
                'rmse': [],
                'mae': [],
                'r2': [],
                'mape': []
            }
            
            fold_results = []
            
            for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
                # Split data
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                
                # Fit and predict
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                # Calculate metrics
                fold_metrics = self.calculate_regression_metrics(y_test, y_pred, f"fold_{fold}")
                
                # Store metrics
                if 'error' not in fold_metrics:
                    cv_scores['rmse'].append(fold_metrics['rmse'])
                    cv_scores['mae'].append(fold_metrics['mae'])
                    cv_scores['r2'].append(fold_metrics['r2'])
                    cv_scores['mape'].append(fold_metrics['mape'])
                    
                    fold_results.append({
                        'fold': fold,
                        'train_size': len(X_train),
                        'test_size': len(X_test),
                        'metrics': fold_metrics
                    })
            
            # Aggregate results
            cv_summary = {}
            for metric in cv_scores:
                if cv_scores[metric]:
                    cv_summary[f'{metric}_mean'] = np.mean(cv_scores[metric])
                    cv_summary[f'{metric}_std'] = np.std(cv_scores[metric])
                    cv_summary[f'{metric}_min'] = np.min(cv_scores[metric])
                    cv_summary[f'{metric}_max'] = np.max(cv_scores[metric])
            
            return {
                'cv_summary': cv_summary,
                'fold_results': fold_results,
                'cv_scores': cv_scores,
                'n_splits': len(fold_results)
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def forecast_accuracy_analysis(self, y_true: pd.Series, y_pred: pd.Series,
                                 forecast_horizon: List[int], model_name: str = "model") -> Dict[str, Any]:
        """
        Analyze forecast accuracy across different horizons.
        
        Parameters:
        -----------
        y_true : pd.Series
            True values
        y_pred : pd.Series
            Predicted values
        forecast_horizon : List[int]
            List of forecast horizons to analyze
        model_name : str
            Model identifier
            
        Returns:
        --------
        dict : Horizon-specific accuracy analysis
        """
        results = {'horizons': {}, 'summary': {}}
        
        # Align series
        common_index = y_true.index.intersection(y_pred.index)
        if len(common_index) == 0:
            return {'error': 'No common index between true and predicted values'}
        
        y_true_aligned = y_true.loc[common_index]
        y_pred_aligned = y_pred.loc[common_index]
        
        horizon_metrics = []
        
        for h in forecast_horizon:
            if h >= len(y_true_aligned):
                continue
                
            # Calculate metrics for this horizon
            y_true_h = y_true_aligned.iloc[h:]
            y_pred_h = y_pred_aligned.iloc[:-h] if h > 0 else y_pred_aligned
            
            if len(y_true_h) != len(y_pred_h):
                # Adjust lengths
                min_len = min(len(y_true_h), len(y_pred_h))
                y_true_h = y_true_h.iloc[:min_len]
                y_pred_h = y_pred_h.iloc[:min_len]
            
            if len(y_true_h) > 0:
                metrics = self.calculate_regression_metrics(y_true_h, y_pred_h, f"{model_name}_h{h}")
                
                results['horizons'][h] = metrics
                horizon_metrics.append({
                    'horizon': h,
                    'rmse': metrics.get('rmse', np.nan),
                    'mae': metrics.get('mae', np.nan),
                    'mape': metrics.get('mape', np.nan),
                    'r2': metrics.get('r2', np.nan)
                })
        
        # Summary analysis
        if horizon_metrics:
            horizon_df = pd.DataFrame(horizon_metrics)
            results['summary'] = {
                'best_horizon_rmse': int(horizon_df.loc[horizon_df['rmse'].idxmin(), 'horizon']),
                'worst_horizon_rmse': int(horizon_df.loc[horizon_df['rmse'].idxmax(), 'horizon']),
                'accuracy_degradation': self._calculate_accuracy_degradation(horizon_df),
                'horizon_data': horizon_df.to_dict('records')
            }
        
        return results
    
    def _calculate_accuracy_degradation(self, horizon_df: pd.DataFrame) -> Dict[str, float]:
        """Calculate how accuracy degrades with forecast horizon."""
        if len(horizon_df) < 2:
            return {'rmse_slope': np.nan, 'mae_slope': np.nan}
        
        horizons = horizon_df['horizon'].values
        rmse_values = horizon_df['rmse'].values
        mae_values = horizon_df['mae'].values
        
        # Linear regression to find degradation slope
        try:
            rmse_slope, _, _, _, _ = stats.linregress(horizons, rmse_values)
            mae_slope, _, _, _, _ = stats.linregress(horizons, mae_values)
            
            return {'rmse_slope': rmse_slope, 'mae_slope': mae_slope}
        except:
            return {'rmse_slope': np.nan, 'mae_slope': np.nan}
    
    def compare_models(self, models_dict: Dict[str, Dict], 
                      sort_by: str = 'rmse', ascending: bool = True) -> pd.DataFrame:
        """
        Compare multiple models based on evaluation metrics.
        
        Parameters:
        -----------
        models_dict : dict
            Dictionary with model names as keys and evaluation results as values
        sort_by : str
            Metric to sort by
        ascending : bool
            Sort order
            
        Returns:
        --------
        pd.DataFrame : Comparison table
        """
        comparison_data = []
        
        for model_name, results in models_dict.items():
            if isinstance(results, dict) and 'metrics' in results:
                metrics = results['metrics']
                if 'error' not in metrics:
                    comparison_data.append({
                        'Model': model_name,
                        'RMSE': metrics.get('rmse', np.nan),
                        'MAE': metrics.get('mae', np.nan),
                        'MAPE': metrics.get('mape', np.nan),
                        'R²': metrics.get('r2', np.nan),
                        'Mean_Bias': metrics.get('mean_bias', np.nan),
                        'Directional_Accuracy': metrics.get('directional_accuracy', np.nan),
                        'Theil_U': metrics.get('theil_u', np.nan),
                        'N_Samples': results.get('n_samples', np.nan)
                    })
        
        if comparison_data:
            df = pd.DataFrame(comparison_data)
            
            # Sort by specified metric
            sort_column = sort_by.upper().replace('_', '_')
            if sort_column not in df.columns:
                sort_column = 'RMSE'
            
            df = df.sort_values(by=sort_column, ascending=ascending)
            return df
        else:
            return pd.DataFrame()
    
    def plot_prediction_analysis(self, y_true: np.ndarray, y_pred: np.ndarray,
                               model_name: str = "Model", figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Create comprehensive prediction analysis plots.
        
        Parameters:
        -----------
        y_true : array-like
            True values
        y_pred : array-like
            Predicted values
        model_name : str
            Model name for titles
        figsize : tuple
            Figure size
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        
        # Remove NaN values
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true_clean = y_true[mask]
        y_pred_clean = y_pred[mask]
        
        if len(y_true_clean) == 0:
            print("No valid data for plotting")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        
        # 1. Actual vs Predicted scatter plot
        axes[0, 0].scatter(y_true_clean, y_pred_clean, alpha=0.6)
        min_val = min(y_true_clean.min(), y_pred_clean.min())
        max_val = max(y_true_clean.max(), y_pred_clean.max())
        axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
        axes[0, 0].set_xlabel('True Values')
        axes[0, 0].set_ylabel('Predicted Values')
        axes[0, 0].set_title('Predicted vs Actual')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Calculate R² for annotation
        r2 = r2_score(y_true_clean, y_pred_clean)
        axes[0, 0].text(0.05, 0.95, f'R² = {r2:.3f}', transform=axes[0, 0].transAxes, 
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 2. Residuals plot
        residuals = y_true_clean - y_pred_clean
        axes[0, 1].scatter(y_pred_clean, residuals, alpha=0.6)
        axes[0, 1].axhline(y=0, color='red', linestyle='--', alpha=0.8)
        axes[0, 1].set_xlabel('Predicted Values')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residuals vs Predicted')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Residuals histogram
        axes[0, 2].hist(residuals, bins=30, density=True, alpha=0.7, edgecolor='black')
        axes[0, 2].axvline(x=0, color='red', linestyle='--', alpha=0.8)
        axes[0, 2].set_xlabel('Residuals')
        axes[0, 2].set_ylabel('Density')
        axes[0, 2].set_title('Residuals Distribution')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Q-Q plot of residuals
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot of Residuals')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Time series plot (if enough points)
        if len(y_true_clean) > 1:
            indices = np.arange(len(y_true_clean))
            axes[1, 1].plot(indices, y_true_clean, label='True', alpha=0.7)
            axes[1, 1].plot(indices, y_pred_clean, label='Predicted', alpha=0.7)
            axes[1, 1].set_xlabel('Time Index')
            axes[1, 1].set_ylabel('Value')
            axes[1, 1].set_title('Time Series Comparison')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'Insufficient data\nfor time series plot', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
        
        # 6. Error distribution by prediction magnitude
        prediction_bins = np.linspace(y_pred_clean.min(), y_pred_clean.max(), 10)
        bin_indices = np.digitize(y_pred_clean, prediction_bins)
        
        error_by_bin = []
        bin_centers = []
        
        for i in range(1, len(prediction_bins)):
            mask = bin_indices == i
            if np.sum(mask) > 0:
                bin_errors = np.abs(residuals[mask])
                error_by_bin.append(bin_errors)
                bin_centers.append((prediction_bins[i-1] + prediction_bins[i]) / 2)
        
        if error_by_bin:
            axes[1, 2].boxplot(error_by_bin, positions=range(len(error_by_bin)))
            axes[1, 2].set_xlabel('Prediction Magnitude Bins')
            axes[1, 2].set_ylabel('Absolute Error')
            axes[1, 2].set_title('Error Distribution by Prediction Range')
            axes[1, 2].grid(True, alpha=0.3)
        else:
            axes[1, 2].text(0.5, 0.5, 'Error analysis\nnot available', 
                           ha='center', va='center', transform=axes[1, 2].transAxes)
        
        plt.suptitle(f'{model_name} - Prediction Analysis')
        plt.tight_layout()
        plt.show()
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame, 
                             figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Plot comprehensive model comparison.
        
        Parameters:
        -----------
        comparison_df : pd.DataFrame
            Model comparison dataframe from compare_models()
        figsize : tuple
            Figure size
        """
        if comparison_df.empty:
            print("No data for comparison plot")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        
        # RMSE comparison
        sns.barplot(data=comparison_df, x='Model', y='RMSE', ax=axes[0, 0])
        axes[0, 0].set_title('RMSE Comparison (Lower is Better)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # R² comparison
        sns.barplot(data=comparison_df, x='Model', y='R²', ax=axes[0, 1])
        axes[0, 1].set_title('R² Comparison (Higher is Better)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # MAE comparison
        sns.barplot(data=comparison_df, x='Model', y='MAE', ax=axes[0, 2])
        axes[0, 2].set_title('MAE Comparison (Lower is Better)')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # MAPE comparison
        sns.barplot(data=comparison_df, x='Model', y='MAPE', ax=axes[1, 0])
        axes[1, 0].set_title('MAPE Comparison (Lower is Better)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Directional Accuracy
        if 'Directional_Accuracy' in comparison_df.columns:
            sns.barplot(data=comparison_df, x='Model', y='Directional_Accuracy', ax=axes[1, 1])
            axes[1, 1].set_title('Directional Accuracy (Higher is Better)')
            axes[1, 1].tick_params(axis='x', rotation=45)
        else:
            axes[1, 1].text(0.5, 0.5, 'Directional Accuracy\nNot Available', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
        
        # Radar chart of normalized metrics
        self._create_radar_chart(comparison_df, axes[1, 2])
        
        plt.tight_layout()
        plt.show()
    
    def _create_radar_chart(self, comparison_df: pd.DataFrame, ax) -> None:
        """Create radar chart for model comparison."""
        try:
            # Select metrics for radar chart (normalize to 0-1 scale)
            metrics_for_radar = ['RMSE', 'MAE', 'MAPE', 'R²']
            available_metrics = [m for m in metrics_for_radar if m in comparison_df.columns]
            
            if len(available_metrics) < 3:
                ax.text(0.5, 0.5, 'Insufficient metrics\nfor radar chart', 
                       ha='center', va='center', transform=ax.transAxes)
                return
            
            # Normalize metrics (invert RMSE, MAE, MAPE so higher is better)
            normalized_df = comparison_df[['Model'] + available_metrics].copy()
            
            for metric in available_metrics:
                if metric in ['RMSE', 'MAE', 'MAPE']:
                    # Invert and normalize (lower is better -> higher is better)
                    max_val = normalized_df[metric].max()
                    min_val = normalized_df[metric].min()
                    if max_val != min_val:
                        normalized_df[metric] = 1 - (normalized_df[metric] - min_val) / (max_val - min_val)
                    else:
                        normalized_df[metric] = 1
                else:  # R²
                    # Normalize (higher is better)
                    max_val = normalized_df[metric].max()
                    min_val = normalized_df[metric].min()
                    if max_val != min_val:
                        normalized_df[metric] = (normalized_df[metric] - min_val) / (max_val - min_val)
                    else:
                        normalized_df[metric] = 1
            
            # Create simple bar chart instead of complex radar chart
            x_pos = range(len(available_metrics))
            width = 0.8 / len(normalized_df)
            
            for i, (_, row) in enumerate(normalized_df.iterrows()):
                x_positions = [x + i * width for x in x_pos]
                ax.bar(x_positions, row[available_metrics], width, 
                      label=row['Model'], alpha=0.7)
            
            ax.set_xlabel('Metrics')
            ax.set_ylabel('Normalized Score (Higher is Better)')
            ax.set_title('Normalized Model Performance')
            ax.set_xticks([x + width * (len(normalized_df) - 1) / 2 for x in x_pos])
            ax.set_xticklabels(available_metrics)
            ax.legend()
            ax.grid(True, alpha=0.3)
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Radar chart error:\n{str(e)}', 
                   ha='center', va='center', transform=ax.transAxes)
    
    def generate_evaluation_report(self, model_results: Dict[str, Dict]) -> str:
        """
        Generate a comprehensive evaluation report.
        
        Parameters:
        -----------
        model_results : dict
            Dictionary of model evaluation results
            
        Returns:
        --------
        str : Formatted evaluation report
        """
        report = "Model Evaluation Report\n"
        report += "=" * 50 + "\n\n"
        
        if not model_results:
            return report + "No model results available.\n"
        
        # Summary table
        comparison_df = self.compare_models(model_results)
        if not comparison_df.empty:
            report += "Model Comparison Summary:\n"
            report += "-" * 30 + "\n"
            report += comparison_df.to_string(index=False) + "\n\n"
            
            # Best performing models
            best_rmse = comparison_df.loc[comparison_df['RMSE'].idxmin()]
            best_r2 = comparison_df.loc[comparison_df['R²'].idxmax()]
            
            report += f"Best Model by RMSE: {best_rmse['Model']} (RMSE: {best_rmse['RMSE']:.4f})\n"
            report += f"Best Model by R²: {best_r2['Model']} (R²: {best_r2['R²']:.4f})\n\n"
        
        # Detailed model analysis
        report += "Detailed Model Analysis:\n"
        report += "-" * 30 + "\n"
        
        for model_name, results in model_results.items():
            if 'metrics' in results and 'error' not in results['metrics']:
                metrics = results['metrics']
                report += f"\n{model_name.upper()}:\n"
                report += f"  RMSE: {metrics.get('rmse', 'N/A'):.4f}\n"
                report += f"  MAE: {metrics.get('mae', 'N/A'):.4f}\n"
                report += f"  MAPE: {metrics.get('mape', 'N/A'):.2f}%\n"
                report += f"  R²: {metrics.get('r2', 'N/A'):.4f}\n"
                report += f"  Mean Bias: {metrics.get('mean_bias', 'N/A'):.4f}\n"
                report += f"  Directional Accuracy: {metrics.get('directional_accuracy', 'N/A'):.2%}\n"
                report += f"  Sample Size: {results.get('n_samples', 'N/A')}\n"
        
        # Recommendations
        report += "\n\nRecommendations:\n"
        report += "-" * 20 + "\n"
        
        if not comparison_df.empty:
            best_overall = comparison_df.iloc[0]['Model']  # First in sorted list
            worst_overall = comparison_df.iloc[-1]['Model']
            
            report += f"• {best_overall} shows the best overall performance and is recommended for deployment.\n"
            report += f"• {worst_overall} shows the weakest performance and may need improvement.\n"
            
            # Check for overfitting indicators
            for model_name, results in model_results.items():
                if 'metrics' in results:
                    r2 = results['metrics'].get('r2', 0)
                    if r2 > 0.95:
                        report += f"• {model_name} may be overfitting (R² > 0.95). Consider regularization.\n"
                    elif r2 < 0.5:
                        report += f"• {model_name} has low predictive power (R² < 0.5). Consider feature engineering.\n"
        
        return report


# Example usage and testing
if __name__ == "__main__":
    # Generate sample data for testing
    np.random.seed(42)
    n = 200
    
    # True values with trend and noise
    x = np.linspace(0, 10, n)
    y_true = 2 * x + np.sin(x) + np.random.normal(0, 0.5, n)
    
    # Simulated predictions from different models
    y_pred_good = y_true + np.random.normal(0, 0.3, n)  # Good model
    y_pred_biased = y_true + 0.5 + np.random.normal(0, 0.4, n)  # Biased model
    y_pred_poor = y_true + np.random.normal(0, 1.0, n)  # Poor model
    
    # Test model evaluator
    evaluator = ModelEvaluator()
    
    # Evaluate models
    results_good = evaluator.calculate_regression_metrics(y_true, y_pred_good, "good_model")
    results_biased = evaluator.calculate_regression_metrics(y_true, y_pred_biased, "biased_model")
    results_poor = evaluator.calculate_regression_metrics(y_true, y_pred_poor, "poor_model")
    
    print("Good Model RMSE:", results_good['rmse'])
    print("Biased Model RMSE:", results_biased['rmse'])
    print("Poor Model RMSE:", results_poor['rmse'])
    
    # Compare models
    model_results = {
        'Good Model': evaluator.evaluation_results['good_model'],
        'Biased Model': evaluator.evaluation_results['biased_model'],
        'Poor Model': evaluator.evaluation_results['poor_model']
    }
    
    comparison = evaluator.compare_models(model_results)
    print("\nModel Comparison:")
    print(comparison)
    
    # Generate report
    report = evaluator.generate_evaluation_report(model_results)
    print("\n" + report)
    
    # Plot analysis for best model
    evaluator.plot_prediction_analysis(y_true, y_pred_good, "Good Model")