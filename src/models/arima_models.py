#!/usr/bin/env python3
"""
ARIMA Models Module for Time Series Analysis
===========================================

Implements ARIMA, ARIMAX model fitting, selection, and forecasting
for glucose time-series modeling.

Author: [Your Name]
Created: October 11, 2025
"""

import numpy as np
import pandas as pd
import warnings
from typing import Dict, List, Tuple, Optional, Union, Any
import itertools
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

# Statistical modeling imports
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

class ARIMAModeler:
    """
    Comprehensive ARIMA/ARIMAX modeling with automatic order selection.
    """
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize the ARIMA modeler.
        
        Parameters:
        -----------
        significance_level : float
            Significance level for statistical tests
        """
        self.alpha = significance_level
        self.models = {}
        self.best_model = None
        self.best_order = None
        self.best_aic = np.inf
        self.fitted_values = {}
        self.residuals = {}
        
    def check_stationarity(self, series: pd.Series, verbose: bool = True) -> Dict[str, Any]:
        """
        Check stationarity of time series using ADF and KPSS tests.
        
        Parameters:
        -----------
        series : pd.Series
            Time series data
        verbose : bool
            Whether to print results
            
        Returns:
        --------
        dict : Stationarity test results
        """
        series_clean = series.dropna()
        
        results = {'is_stationary': False, 'needs_differencing': False}
        
        try:
            # ADF Test
            adf_result = adfuller(series_clean)
            results['adf'] = {
                'statistic': adf_result[0],
                'p_value': adf_result[1],
                'critical_values': adf_result[4],
                'is_stationary': adf_result[1] <= self.alpha
            }
            
            # KPSS Test
            kpss_result = kpss(series_clean)
            results['kpss'] = {
                'statistic': kpss_result[0],
                'p_value': kpss_result[1],
                'critical_values': kpss_result[3],
                'is_stationary': kpss_result[1] > self.alpha
            }
            
            # Combined interpretation
            adf_stationary = results['adf']['is_stationary']
            kpss_stationary = results['kpss']['is_stationary']
            
            if adf_stationary and kpss_stationary:
                results['is_stationary'] = True
                results['interpretation'] = "Both tests indicate the series is stationary"
            elif not adf_stationary and not kpss_stationary:
                results['is_stationary'] = False
                results['needs_differencing'] = True
                results['interpretation'] = "Both tests indicate the series is non-stationary - differencing recommended"
            else:
                results['is_stationary'] = False
                results['needs_differencing'] = True
                results['interpretation'] = "Mixed results - consider differencing or detrending"
            
            if verbose:
                print(f"ADF Test: Statistic = {adf_result[0]:.4f}, p-value = {adf_result[1]:.4f}")
                print(f"KPSS Test: Statistic = {kpss_result[0]:.4f}, p-value = {kpss_result[1]:.4f}")
                print(f"Interpretation: {results['interpretation']}")
                
        except Exception as e:
            results['error'] = str(e)
            if verbose:
                print(f"Error in stationarity testing: {e}")
        
        return results
    
    def difference_series(self, series: pd.Series, d: int = 1) -> pd.Series:
        """
        Difference the time series d times.
        
        Parameters:
        -----------
        series : pd.Series
            Time series data
        d : int
            Number of differences to take
            
        Returns:
        --------
        pd.Series : Differenced series
        """
        differenced = series.copy()
        for _ in range(d):
            differenced = differenced.diff().dropna()
        return differenced
    
    def find_optimal_order(self, series: pd.Series, max_p: int = 5, max_d: int = 2, max_q: int = 5,
                          seasonal: bool = False, max_P: int = 2, max_D: int = 1, max_Q: int = 2,
                          s: int = 24, verbose: bool = True) -> Tuple[Tuple[int, int, int], Optional[Tuple[int, int, int, int]]]:
        """
        Find optimal ARIMA order using grid search with AIC criterion.
        
        Parameters:
        -----------
        series : pd.Series
            Time series data
        max_p, max_d, max_q : int
            Maximum values for non-seasonal parameters
        seasonal : bool
            Whether to include seasonal components
        max_P, max_D, max_Q : int
            Maximum values for seasonal parameters
        s : int
            Seasonal period
        verbose : bool
            Whether to print progress
            
        Returns:
        --------
        tuple : (best_order, best_seasonal_order)
        """
        series_clean = series.dropna()
        
        if len(series_clean) < 20:
            if verbose:
                print("Insufficient data for order selection")
            return (1, 1, 1), None if not seasonal else (1, 1, 1, s)
        
        best_aic = np.inf
        best_order = None
        best_seasonal_order = None
        
        # Generate parameter combinations
        if seasonal:
            pdq = list(itertools.product(range(max_p + 1), range(max_d + 1), range(max_q + 1)))
            seasonal_pdq = list(itertools.product(range(max_P + 1), range(max_D + 1), 
                                                range(max_Q + 1), [s]))
        else:
            pdq = list(itertools.product(range(max_p + 1), range(max_d + 1), range(max_q + 1)))
            seasonal_pdq = [None]
        
        total_combinations = len(pdq) * len(seasonal_pdq)
        if verbose:
            print(f"Testing {total_combinations} parameter combinations...")
        
        tested_count = 0
        
        for order in pdq:
            for seasonal_order in seasonal_pdq:
                try:
                    if seasonal and seasonal_order:
                        model = SARIMAX(series_clean, order=order, seasonal_order=seasonal_order,
                                      enforce_stationarity=False, enforce_invertibility=False)
                    else:
                        model = ARIMA(series_clean, order=order)
                    
                    fitted_model = model.fit(disp=False)
                    
                    if fitted_model.aic < best_aic:
                        best_aic = fitted_model.aic
                        best_order = order
                        best_seasonal_order = seasonal_order
                    
                    tested_count += 1
                    
                except:
                    continue
        
        if verbose:
            print(f"Tested {tested_count}/{total_combinations} combinations")
            if seasonal and best_seasonal_order:
                print(f"Best order: SARIMA{best_order}x{best_seasonal_order} with AIC: {best_aic:.2f}")
            else:
                print(f"Best order: ARIMA{best_order} with AIC: {best_aic:.2f}")
        
        if best_order is None:
            if verbose:
                print("Warning: No valid models found. Using default order (1,1,1)")
            best_order = (1, 1, 1)
        
        return best_order, best_seasonal_order
    
    def fit_arima(self, series: pd.Series, order: Optional[Tuple[int, int, int]] = None,
                  seasonal_order: Optional[Tuple[int, int, int, int]] = None,
                  exog: Optional[pd.DataFrame] = None, auto_order: bool = True,
                  model_name: str = 'arima') -> Dict[str, Any]:
        """
        Fit ARIMA or ARIMAX model.
        
        Parameters:
        -----------
        series : pd.Series
            Time series data
        order : tuple, optional
            ARIMA order (p, d, q)
        seasonal_order : tuple, optional
            Seasonal ARIMA order (P, D, Q, s)
        exog : pd.DataFrame, optional
            Exogenous variables for ARIMAX
        auto_order : bool
            Whether to automatically select optimal order
        model_name : str
            Name identifier for this model
            
        Returns:
        --------
        dict : Model fitting results
        """
        series_clean = series.dropna()
        
        if len(series_clean) < 10:
            return {'error': 'Insufficient data for ARIMA fitting', 'model': None}
        
        # Align exogenous variables if provided
        if exog is not None:
            common_index = series_clean.index.intersection(exog.index)
            series_clean = series_clean.loc[common_index]
            exog_aligned = exog.loc[common_index]
        else:
            exog_aligned = None
        
        try:
            # Auto-select order if not provided
            if auto_order and order is None:
                order, seasonal_order = self.find_optimal_order(series_clean, verbose=False)
            elif order is None:
                order = (1, 1, 1)
            
            # Fit model
            if seasonal_order is not None:
                model = SARIMAX(series_clean, order=order, seasonal_order=seasonal_order,
                              exog=exog_aligned, enforce_stationarity=False, enforce_invertibility=False)
            elif exog_aligned is not None:
                model = SARIMAX(series_clean, order=order, exog=exog_aligned)
            else:
                model = ARIMA(series_clean, order=order)
            
            fitted_model = model.fit(disp=False)
            
            # Store results
            self.models[model_name] = fitted_model
            self.fitted_values[model_name] = fitted_model.fittedvalues
            self.residuals[model_name] = fitted_model.resid
            
            # Update best model if this has lower AIC
            if fitted_model.aic < self.best_aic:
                self.best_aic = fitted_model.aic
                self.best_model = fitted_model
                self.best_order = order
            
            # Calculate performance metrics
            mse = mean_squared_error(series_clean, fitted_model.fittedvalues)
            mae = mean_absolute_error(series_clean, fitted_model.fittedvalues)
            
            results = {
                'model': fitted_model,
                'order': order,
                'seasonal_order': seasonal_order,
                'aic': fitted_model.aic,
                'bic': fitted_model.bic,
                'mse': mse,
                'mae': mae,
                'rmse': np.sqrt(mse),
                'fitted_values': fitted_model.fittedvalues,
                'residuals': fitted_model.resid,
                'summary': fitted_model.summary(),
                'converged': fitted_model.optimization_result.success if hasattr(fitted_model.optimization_result, 'success') else True
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e), 'model': None}
    
    def forecast(self, model_name: str, steps: int = 20, 
                 exog_forecast: Optional[pd.DataFrame] = None, 
                 alpha: float = 0.05) -> Dict[str, Any]:
        """
        Generate forecasts from fitted model.
        
        Parameters:
        -----------
        model_name : str
            Name of fitted model to use
        steps : int
            Number of steps to forecast
        exog_forecast : pd.DataFrame, optional
            Future exogenous variables
        alpha : float
            Significance level for confidence intervals
            
        Returns:
        --------
        dict : Forecast results
        """
        if model_name not in self.models:
            return {'error': f'Model {model_name} not found'}
        
        model = self.models[model_name]
        
        try:
            forecast_result = model.get_forecast(steps=steps, exog=exog_forecast, alpha=alpha)
            
            forecast_mean = forecast_result.predicted_mean
            forecast_ci = forecast_result.conf_int()
            
            results = {
                'forecast': forecast_mean,
                'confidence_intervals': forecast_ci,
                'lower_bound': forecast_ci.iloc[:, 0],
                'upper_bound': forecast_ci.iloc[:, 1],
                'forecast_index': forecast_mean.index,
                'steps': steps,
                'alpha': alpha
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    def residual_diagnostics(self, model_name: str) -> Dict[str, Any]:
        """
        Perform comprehensive residual diagnostics.
        
        Parameters:
        -----------
        model_name : str
            Name of fitted model
            
        Returns:
        --------
        dict : Diagnostic results
        """
        if model_name not in self.models:
            return {'error': f'Model {model_name} not found'}
        
        model = self.models[model_name]
        residuals = self.residuals[model_name]
        
        diagnostics = {}
        
        try:
            # Ljung-Box test for autocorrelation
            ljung_box = acorr_ljungbox(residuals, lags=min(10, len(residuals)//5), return_df=True)
            diagnostics['ljung_box'] = {
                'test_statistic': ljung_box['lb_stat'].iloc[-1],
                'p_value': ljung_box['lb_pvalue'].iloc[-1],
                'is_white_noise': ljung_box['lb_pvalue'].iloc[-1] > self.alpha
            }
            
            # Jarque-Bera test for normality
            jb_stat = model.diagnostic_tests()['jarque_bera']
            diagnostics['jarque_bera'] = {
                'test_statistic': jb_stat[0],
                'p_value': jb_stat[1],
                'is_normal': jb_stat[1] > self.alpha
            }
            
            # Residual statistics
            diagnostics['residual_stats'] = {
                'mean': residuals.mean(),
                'std': residuals.std(),
                'skewness': residuals.skew(),
                'kurtosis': residuals.kurtosis(),
                'min': residuals.min(),
                'max': residuals.max()
            }
            
            # Model adequacy score
            adequacy_tests = ['is_white_noise', 'is_normal']
            passed_tests = sum([diagnostics['ljung_box']['is_white_noise'],
                              diagnostics['jarque_bera']['is_normal']])
            diagnostics['adequacy_score'] = passed_tests / len(adequacy_tests) * 100
            
        except Exception as e:
            diagnostics['error'] = str(e)
        
        return diagnostics
    
    def compare_models(self, metric: str = 'aic') -> pd.DataFrame:
        """
        Compare fitted models by specified metric.
        
        Parameters:
        -----------
        metric : str
            Comparison metric ('aic', 'bic', 'mse', 'mae', 'rmse')
            
        Returns:
        --------
        pd.DataFrame : Comparison table
        """
        if not self.models:
            print("No models fitted yet")
            return pd.DataFrame()
        
        comparison_data = []
        
        for model_name, model in self.models.items():
            try:
                # Calculate metrics
                fitted_values = self.fitted_values[model_name]
                residuals = self.residuals[model_name]
                
                # Get original series for metric calculation
                original_series = fitted_values + residuals
                
                mse = mean_squared_error(original_series, fitted_values)
                mae = mean_absolute_error(original_series, fitted_values)
                
                model_info = {
                    'Model': model_name,
                    'Order': str(model.model.order) if hasattr(model.model, 'order') else 'Unknown',
                    'AIC': model.aic,
                    'BIC': model.bic,
                    'MSE': mse,
                    'MAE': mae,
                    'RMSE': np.sqrt(mse),
                    'Log-likelihood': model.llf
                }
                
                comparison_data.append(model_info)
                
            except Exception as e:
                print(f"Error processing model {model_name}: {e}")
        
        if comparison_data:
            df = pd.DataFrame(comparison_data)
            # Sort by specified metric (lower is better for all these metrics)
            df = df.sort_values(by=metric.upper() if metric.upper() in df.columns else 'AIC')
            return df
        else:
            return pd.DataFrame()
    
    def plot_diagnostics(self, model_name: str, figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Plot comprehensive model diagnostics.
        
        Parameters:
        -----------
        model_name : str
            Name of fitted model
        figsize : tuple
            Figure size
        """
        if model_name not in self.models:
            print(f"Model {model_name} not found")
            return
        
        model = self.models[model_name]
        fitted_values = self.fitted_values[model_name]
        residuals = self.residuals[model_name]
        
        # Get original series
        original_series = fitted_values + residuals
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        
        # Original vs Fitted
        axes[0, 0].plot(original_series.index, original_series, label='Original', alpha=0.7)
        axes[0, 0].plot(fitted_values.index, fitted_values, label='Fitted', alpha=0.8)
        axes[0, 0].set_title('Original vs Fitted Values')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residuals over time
        axes[0, 1].plot(residuals.index, residuals)
        axes[0, 1].axhline(y=0, color='red', linestyle='--', alpha=0.8)
        axes[0, 1].set_title('Residuals Over Time')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Residuals histogram
        axes[0, 2].hist(residuals, bins=30, density=True, alpha=0.7, edgecolor='black')
        axes[0, 2].set_title('Residuals Distribution')
        axes[0, 2].grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot of Residuals')
        axes[1, 0].grid(True, alpha=0.3)
        
        # ACF of residuals
        try:
            plot_acf(residuals, lags=min(40, len(residuals)//4), ax=axes[1, 1], alpha=0.05)
            axes[1, 1].set_title('ACF of Residuals')
        except:
            axes[1, 1].text(0.5, 0.5, 'ACF plot failed', ha='center', va='center', transform=axes[1, 1].transAxes)
        
        # PACF of residuals
        try:
            plot_pacf(residuals, lags=min(40, len(residuals)//4), ax=axes[1, 2], alpha=0.05)
            axes[1, 2].set_title('PACF of Residuals')
        except:
            axes[1, 2].text(0.5, 0.5, 'PACF plot failed', ha='center', va='center', transform=axes[1, 2].transAxes)
        
        plt.suptitle(f'ARIMA Model Diagnostics: {model_name}')
        plt.tight_layout()
        plt.show()
    
    def plot_forecast(self, model_name: str, forecast_results: Dict[str, Any], 
                     actual_data: Optional[pd.Series] = None, 
                     figsize: Tuple[int, int] = (12, 6)) -> None:
        """
        Plot forecast results with confidence intervals.
        
        Parameters:
        -----------
        model_name : str
            Name of model used for forecasting
        forecast_results : dict
            Results from forecast() method
        actual_data : pd.Series, optional
            Actual data for comparison
        figsize : tuple
            Figure size
        """
        if 'error' in forecast_results:
            print(f"Cannot plot forecast: {forecast_results['error']}")
            return
        
        plt.figure(figsize=figsize)
        
        # Plot historical fitted values if available
        if model_name in self.fitted_values:
            fitted_values = self.fitted_values[model_name]
            residuals = self.residuals[model_name]
            historical_data = fitted_values + residuals
            
            # Plot last 50 points of historical data
            recent_data = historical_data.tail(min(50, len(historical_data)))
            plt.plot(recent_data.index, recent_data, 'b-', label='Historical Data', alpha=0.7)
            plt.plot(fitted_values.tail(len(recent_data)).index, 
                    fitted_values.tail(len(recent_data)), 'g--', label='Fitted Values', alpha=0.8)
        
        # Plot forecast
        forecast = forecast_results['forecast']
        lower_bound = forecast_results['lower_bound']
        upper_bound = forecast_results['upper_bound']
        
        plt.plot(forecast.index, forecast, 'r-', label='Forecast', linewidth=2)
        plt.fill_between(forecast.index, lower_bound, upper_bound, 
                        alpha=0.3, color='red', label='Confidence Interval')
        
        # Plot actual future data if available
        if actual_data is not None:
            future_actual = actual_data.loc[forecast.index]
            if not future_actual.empty:
                plt.plot(future_actual.index, future_actual, 'ko-', 
                        label='Actual Future', markersize=4)
        
        plt.title(f'ARIMA Forecast: {model_name}')
        plt.xlabel('Time')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


# Example usage and testing
if __name__ == "__main__":
    # Generate sample time series data
    np.random.seed(42)
    n = 200
    
    # Create a non-stationary series with trend and noise
    t = np.arange(n)
    trend = 0.1 * t
    seasonal = 10 * np.sin(2 * np.pi * t / 24)  # Daily seasonality
    noise = np.random.normal(0, 5, n)
    ts_data = 100 + trend + seasonal + noise
    
    # Create time index
    dates = pd.date_range('2025-01-01', periods=n, freq='H')
    ts = pd.Series(ts_data, index=dates)
    
    # Test ARIMA modeling
    modeler = ARIMAModeler()
    
    # Check stationarity
    print("Checking stationarity...")
    stationarity_results = modeler.check_stationarity(ts)
    
    # Fit ARIMA models
    print("\nFitting ARIMA models...")
    
    # Auto-selected ARIMA
    result1 = modeler.fit_arima(ts, auto_order=True, model_name='auto_arima')
    if 'error' not in result1:
        print(f"Auto ARIMA: Order {result1['order']}, AIC: {result1['aic']:.2f}")
    
    # Manual ARIMA orders
    result2 = modeler.fit_arima(ts, order=(2, 1, 1), model_name='arima_211')
    if 'error' not in result2:
        print(f"ARIMA(2,1,1): AIC: {result2['aic']:.2f}")
    
    # Compare models
    print("\nModel comparison:")
    comparison = modeler.compare_models()
    print(comparison[['Model', 'Order', 'AIC', 'RMSE']])
    
    # Generate forecasts
    if modeler.best_model:
        print(f"\nGenerating forecasts with best model...")
        best_model_name = [name for name, model in modeler.models.items() 
                          if model == modeler.best_model][0]
        
        forecast_results = modeler.forecast(best_model_name, steps=24)
        if 'error' not in forecast_results:
            print(f"Generated {len(forecast_results['forecast'])} forecasts")
            
            # Plot results
            modeler.plot_forecast(best_model_name, forecast_results)
        
        # Residual diagnostics
        print(f"\nResidual diagnostics for {best_model_name}:")
        diagnostics = modeler.residual_diagnostics(best_model_name)
        if 'error' not in diagnostics:
            print(f"Model adequacy score: {diagnostics['adequacy_score']:.1f}%")
            print(f"Ljung-Box p-value: {diagnostics['ljung_box']['p_value']:.4f}")
            print(f"Jarque-Bera p-value: {diagnostics['jarque_bera']['p_value']:.4f}")