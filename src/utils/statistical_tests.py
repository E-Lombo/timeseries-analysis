#!/usr/bin/env python3
"""
Statistical Tests Module for Time Series Analysis
================================================

Implements stationarity tests (ADF, KPSS), normality tests, and residual diagnostics
for glucose time-series modeling.

Author: [Your Name]
Created: October 11, 2025
"""

import numpy as np
import pandas as pd
import warnings
from typing import Dict, List, Tuple, Optional, Union
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf, ljungbox
from statsmodels.stats.diagnostic import het_white, acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
import matplotlib.pyplot as plt
import seaborn as sns

class StationarityTester:
    """
    Comprehensive stationarity testing for time series data.
    """
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize the stationarity tester.
        
        Parameters:
        -----------
        significance_level : float
            Significance level for hypothesis tests (default: 0.05)
        """
        self.alpha = significance_level
        
    def adf_test(self, series: pd.Series, maxlag: Optional[int] = None, 
                 regression: str = 'c') -> Dict[str, Union[float, str, bool]]:
        """
        Perform Augmented Dickey-Fuller test for stationarity.
        
        Parameters:
        -----------
        series : pd.Series
            Time series data
        maxlag : int, optional
            Maximum number of lags to use in the test
        regression : str
            Type of regression ('c' for constant, 'ct' for trend, 'ctt' for quadratic trend)
            
        Returns:
        --------
        dict : Test results and interpretation
        """
        # Handle missing values
        series_clean = series.dropna()
        
        if len(series_clean) < 10:
            return {
                'test': 'ADF',
                'statistic': np.nan,
                'p_value': np.nan,
                'critical_values': {},
                'is_stationary': False,
                'interpretation': 'Insufficient data for ADF test'
            }
        
        try:
            result = adfuller(series_clean, maxlag=maxlag, regression=regression)
            
            is_stationary = result[1] <= self.alpha
            
            interpretation = (
                f"ADF test statistic: {result[0]:.4f}, p-value: {result[1]:.4f}. "
                f"{'Reject' if is_stationary else 'Fail to reject'} null hypothesis. "
                f"Series is {'stationary' if is_stationary else 'non-stationary'}."
            )
            
            return {
                'test': 'ADF',
                'statistic': result[0],
                'p_value': result[1],
                'critical_values': dict(result[4]),
                'is_stationary': is_stationary,
                'interpretation': interpretation
            }
            
        except Exception as e:
            return {
                'test': 'ADF',
                'statistic': np.nan,
                'p_value': np.nan,
                'critical_values': {},
                'is_stationary': False,
                'interpretation': f'ADF test failed: {str(e)}'
            }
    
    def kpss_test(self, series: pd.Series, regression: str = 'c', 
                  nlags: Optional[str] = 'auto') -> Dict[str, Union[float, str, bool]]:
        """
        Perform KPSS test for stationarity.
        
        Parameters:
        -----------
        series : pd.Series
            Time series data
        regression : str
            Type of regression ('c' for level stationarity, 'ct' for trend stationarity)
        nlags : str or int
            Number of lags to use
            
        Returns:
        --------
        dict : Test results and interpretation
        """
        series_clean = series.dropna()
        
        if len(series_clean) < 10:
            return {
                'test': 'KPSS',
                'statistic': np.nan,
                'p_value': np.nan,
                'critical_values': {},
                'is_stationary': True,  # KPSS null is stationarity
                'interpretation': 'Insufficient data for KPSS test'
            }
        
        try:
            result = kpss(series_clean, regression=regression, nlags=nlags)
            
            is_stationary = result[1] > self.alpha  # Null hypothesis is stationarity
            
            interpretation = (
                f"KPSS test statistic: {result[0]:.4f}, p-value: {result[1]:.4f}. "
                f"{'Fail to reject' if is_stationary else 'Reject'} null hypothesis. "
                f"Series is {'stationary' if is_stationary else 'non-stationary'}."
            )
            
            return {
                'test': 'KPSS',
                'statistic': result[0],
                'p_value': result[1],
                'critical_values': dict(result[3]),
                'is_stationary': is_stationary,
                'interpretation': interpretation
            }
            
        except Exception as e:
            return {
                'test': 'KPSS',
                'statistic': np.nan,
                'p_value': np.nan,
                'critical_values': {},
                'is_stationary': True,
                'interpretation': f'KPSS test failed: {str(e)}'
            }
    
    def combined_stationarity_test(self, series: pd.Series) -> Dict[str, Dict]:
        """
        Perform both ADF and KPSS tests and provide combined interpretation.
        
        Parameters:
        -----------
        series : pd.Series
            Time series data
            
        Returns:
        --------
        dict : Combined test results
        """
        adf_result = self.adf_test(series)
        kpss_result = self.kpss_test(series)
        
        # Combined interpretation based on both tests
        adf_stationary = adf_result['is_stationary']
        kpss_stationary = kpss_result['is_stationary']
        
        if adf_stationary and kpss_stationary:
            combined_conclusion = "Both tests indicate the series is stationary."
        elif not adf_stationary and not kpss_stationary:
            combined_conclusion = "Both tests indicate the series is non-stationary."
        elif adf_stationary and not kpss_stationary:
            combined_conclusion = "Mixed results: ADF suggests stationary, KPSS suggests non-stationary. May need differencing."
        else:
            combined_conclusion = "Mixed results: KPSS suggests stationary, ADF suggests non-stationary. Consider trend stationarity."
        
        return {
            'adf': adf_result,
            'kpss': kpss_result,
            'combined_conclusion': combined_conclusion,
            'recommended_action': self._recommend_action(adf_stationary, kpss_stationary)
        }
    
    def _recommend_action(self, adf_stat: bool, kpss_stat: bool) -> str:
        """Recommend next steps based on stationarity test results."""
        if adf_stat and kpss_stat:
            return "Series appears stationary. Proceed with modeling."
        elif not adf_stat and not kpss_stat:
            return "Series is non-stationary. Apply differencing or detrending."
        else:
            return "Mixed results. Consider examining trends, seasonal patterns, or structural breaks."


class ResidualDiagnostics:
    """
    Comprehensive residual analysis for model validation.
    """
    
    def __init__(self, significance_level: float = 0.05):
        self.alpha = significance_level
    
    def ljung_box_test(self, residuals: pd.Series, lags: Optional[int] = None) -> Dict[str, Union[float, bool, str]]:
        """
        Perform Ljung-Box test for residual autocorrelation.
        
        Parameters:
        -----------
        residuals : pd.Series
            Model residuals
        lags : int, optional
            Number of lags to test (default: min(10, len(residuals)//5))
            
        Returns:
        --------
        dict : Test results
        """
        residuals_clean = residuals.dropna()
        
        if len(residuals_clean) < 10:
            return {
                'test': 'Ljung-Box',
                'statistic': np.nan,
                'p_value': np.nan,
                'is_white_noise': True,
                'interpretation': 'Insufficient data for Ljung-Box test'
            }
        
        if lags is None:
            lags = min(10, len(residuals_clean) // 5)
            
        try:
            result = acorr_ljungbox(residuals_clean, lags=lags, return_df=True)
            
            # Check if any p-value is below significance level
            min_p_value = result['lb_pvalue'].min()
            is_white_noise = min_p_value > self.alpha
            
            interpretation = (
                f"Ljung-Box test minimum p-value: {min_p_value:.4f}. "
                f"{'Accept' if is_white_noise else 'Reject'} null hypothesis of independence. "
                f"Residuals {'appear to be' if is_white_noise else 'show evidence of'} white noise."
            )
            
            return {
                'test': 'Ljung-Box',
                'statistic': result['lb_stat'].iloc[-1],
                'p_value': min_p_value,
                'is_white_noise': is_white_noise,
                'interpretation': interpretation,
                'full_results': result
            }
            
        except Exception as e:
            return {
                'test': 'Ljung-Box',
                'statistic': np.nan,
                'p_value': np.nan,
                'is_white_noise': True,
                'interpretation': f'Ljung-Box test failed: {str(e)}'
            }
    
    def normality_test(self, residuals: pd.Series) -> Dict[str, Union[float, bool, str]]:
        """
        Test residuals for normality using multiple tests.
        
        Parameters:
        -----------
        residuals : pd.Series
            Model residuals
            
        Returns:
        --------
        dict : Normality test results
        """
        residuals_clean = residuals.dropna()
        
        if len(residuals_clean) < 8:
            return {
                'jarque_bera': {'statistic': np.nan, 'p_value': np.nan},
                'shapiro_wilk': {'statistic': np.nan, 'p_value': np.nan},
                'is_normal': True,
                'interpretation': 'Insufficient data for normality tests'
            }
        
        results = {}
        
        # Jarque-Bera test
        try:
            jb_stat, jb_p, _, _ = jarque_bera(residuals_clean)
            results['jarque_bera'] = {'statistic': jb_stat, 'p_value': jb_p}
        except:
            results['jarque_bera'] = {'statistic': np.nan, 'p_value': np.nan}
        
        # Shapiro-Wilk test (for smaller samples)
        if len(residuals_clean) <= 5000:
            try:
                sw_stat, sw_p = stats.shapiro(residuals_clean)
                results['shapiro_wilk'] = {'statistic': sw_stat, 'p_value': sw_p}
            except:
                results['shapiro_wilk'] = {'statistic': np.nan, 'p_value': np.nan}
        else:
            results['shapiro_wilk'] = {'statistic': np.nan, 'p_value': np.nan}
        
        # Determine overall normality
        p_values = [r['p_value'] for r in results.values() if not np.isnan(r['p_value'])]
        is_normal = all(p > self.alpha for p in p_values) if p_values else True
        
        interpretation = (
            f"Normality tests: JB p-value: {results['jarque_bera']['p_value']:.4f}, "
            f"SW p-value: {results['shapiro_wilk']['p_value']:.4f}. "
            f"Residuals {'appear' if is_normal else 'do not appear'} to be normally distributed."
        )
        
        results.update({
            'is_normal': is_normal,
            'interpretation': interpretation
        })
        
        return results
    
    def heteroscedasticity_test(self, residuals: pd.Series, fitted_values: pd.Series) -> Dict[str, Union[float, bool, str]]:
        """
        Test for heteroscedasticity in residuals.
        
        Parameters:
        -----------
        residuals : pd.Series
            Model residuals
        fitted_values : pd.Series
            Model fitted values
            
        Returns:
        --------
        dict : Heteroscedasticity test results
        """
        # Breusch-Pagan test via correlation
        try:
            correlation, p_value = stats.pearsonr(fitted_values, np.abs(residuals))
            
            is_homoscedastic = p_value > self.alpha
            
            interpretation = (
                f"Correlation between fitted values and absolute residuals: {correlation:.4f}, "
                f"p-value: {p_value:.4f}. "
                f"Residuals {'appear' if is_homoscedastic else 'do not appear'} to be homoscedastic."
            )
            
            return {
                'test': 'Correlation-based heteroscedasticity',
                'correlation': correlation,
                'p_value': p_value,
                'is_homoscedastic': is_homoscedastic,
                'interpretation': interpretation
            }
            
        except Exception as e:
            return {
                'test': 'Correlation-based heteroscedasticity',
                'correlation': np.nan,
                'p_value': np.nan,
                'is_homoscedastic': True,
                'interpretation': f'Heteroscedasticity test failed: {str(e)}'
            }
    
    def comprehensive_residual_analysis(self, residuals: pd.Series, 
                                      fitted_values: Optional[pd.Series] = None) -> Dict:
        """
        Perform comprehensive residual diagnostics.
        
        Parameters:
        -----------
        residuals : pd.Series
            Model residuals
        fitted_values : pd.Series, optional
            Model fitted values
            
        Returns:
        --------
        dict : Complete residual analysis results
        """
        results = {
            'ljung_box': self.ljung_box_test(residuals),
            'normality': self.normality_test(residuals),
            'descriptive_stats': {
                'mean': residuals.mean(),
                'std': residuals.std(),
                'skewness': stats.skew(residuals.dropna()),
                'kurtosis': stats.kurtosis(residuals.dropna())
            }
        }
        
        if fitted_values is not None:
            results['heteroscedasticity'] = self.heteroscedasticity_test(residuals, fitted_values)
        
        # Overall model adequacy assessment
        adequacy_score = 0
        total_tests = 0
        
        if results['ljung_box']['is_white_noise']:
            adequacy_score += 1
        total_tests += 1
        
        if results['normality']['is_normal']:
            adequacy_score += 1
        total_tests += 1
        
        if fitted_values is not None and results['heteroscedasticity']['is_homoscedastic']:
            adequacy_score += 1
            total_tests += 1
        
        adequacy_percentage = (adequacy_score / total_tests) * 100 if total_tests > 0 else 0
        
        results['model_adequacy'] = {
            'score': adequacy_score,
            'total_tests': total_tests,
            'percentage': adequacy_percentage,
            'interpretation': self._interpret_adequacy(adequacy_percentage)
        }
        
        return results
    
    def _interpret_adequacy(self, percentage: float) -> str:
        """Interpret overall model adequacy based on diagnostic tests."""
        if percentage >= 80:
            return "Model residuals pass most diagnostic tests. Model appears adequate."
        elif percentage >= 60:
            return "Model residuals show some issues. Consider model improvements."
        else:
            return "Model residuals fail multiple diagnostic tests. Model may be inadequate."


def plot_acf_pacf(series: pd.Series, lags: int = 40, figsize: Tuple[int, int] = (12, 5)) -> None:
    """
    Plot ACF and PACF for a time series.
    
    Parameters:
    -----------
    series : pd.Series
        Time series data
    lags : int
        Number of lags to display
    figsize : tuple
        Figure size
    """
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    series_clean = series.dropna()
    
    try:
        plot_acf(series_clean, lags=lags, ax=ax1, alpha=0.05)
        ax1.set_title(f'Autocorrelation Function (ACF)')
        
        plot_pacf(series_clean, lags=lags, ax=ax2, alpha=0.05, method='ywm')
        ax2.set_title(f'Partial Autocorrelation Function (PACF)')
        
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Error plotting ACF/PACF: {e}")


def plot_residual_diagnostics(residuals: pd.Series, fitted_values: Optional[pd.Series] = None,
                             figsize: Tuple[int, int] = (15, 10)) -> None:
    """
    Create comprehensive residual diagnostic plots.
    
    Parameters:
    -----------
    residuals : pd.Series
        Model residuals
    fitted_values : pd.Series, optional
        Model fitted values
    figsize : tuple
        Figure size
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    residuals_clean = residuals.dropna()
    
    # Residuals over time
    axes[0, 0].plot(residuals_clean, alpha=0.7)
    axes[0, 0].axhline(y=0, color='red', linestyle='--', alpha=0.8)
    axes[0, 0].set_title('Residuals Over Time')
    axes[0, 0].set_ylabel('Residuals')
    
    # Histogram of residuals
    axes[0, 1].hist(residuals_clean, bins=30, density=True, alpha=0.7, edgecolor='black')
    # Overlay normal distribution
    mu, sigma = residuals_clean.mean(), residuals_clean.std()
    x = np.linspace(residuals_clean.min(), residuals_clean.max(), 100)
    axes[0, 1].plot(x, stats.norm.pdf(x, mu, sigma), 'r-', label='Normal')
    axes[0, 1].set_title('Residuals Distribution')
    axes[0, 1].legend()
    
    # Q-Q plot
    stats.probplot(residuals_clean, dist="norm", plot=axes[0, 2])
    axes[0, 2].set_title('Q-Q Plot')
    
    # ACF of residuals
    try:
        from statsmodels.graphics.tsaplots import plot_acf
        plot_acf(residuals_clean, lags=min(40, len(residuals_clean)//4), ax=axes[1, 0], alpha=0.05)
        axes[1, 0].set_title('ACF of Residuals')
    except:
        axes[1, 0].text(0.5, 0.5, 'ACF plot failed', ha='center', va='center', transform=axes[1, 0].transAxes)
    
    # Residuals vs fitted values (if available)
    if fitted_values is not None:
        fitted_clean = fitted_values.dropna()
        if len(fitted_clean) == len(residuals_clean):
            axes[1, 1].scatter(fitted_clean, residuals_clean, alpha=0.6)
            axes[1, 1].axhline(y=0, color='red', linestyle='--', alpha=0.8)
            axes[1, 1].set_xlabel('Fitted Values')
            axes[1, 1].set_ylabel('Residuals')
            axes[1, 1].set_title('Residuals vs Fitted Values')
        else:
            axes[1, 1].text(0.5, 0.5, 'Length mismatch', ha='center', va='center', transform=axes[1, 1].transAxes)
    else:
        axes[1, 1].text(0.5, 0.5, 'No fitted values provided', ha='center', va='center', transform=axes[1, 1].transAxes)
    
    # Scale-location plot
    if fitted_values is not None and len(fitted_values.dropna()) == len(residuals_clean):
        sqrt_abs_residuals = np.sqrt(np.abs(residuals_clean))
        axes[1, 2].scatter(fitted_clean, sqrt_abs_residuals, alpha=0.6)
        axes[1, 2].set_xlabel('Fitted Values')
        axes[1, 2].set_ylabel('√|Residuals|')
        axes[1, 2].set_title('Scale-Location Plot')
    else:
        axes[1, 2].text(0.5, 0.5, 'Scale-location plot\nnot available', ha='center', va='center', transform=axes[1, 2].transAxes)
    
    plt.tight_layout()
    plt.show()


# Example usage and testing functions
if __name__ == "__main__":
    # Generate sample data for testing
    np.random.seed(42)
    n = 200
    
    # Non-stationary series with trend
    trend = np.linspace(0, 10, n)
    noise = np.random.normal(0, 1, n)
    non_stationary = trend + noise
    
    # Stationary series
    stationary = np.random.normal(0, 1, n)
    
    # Test stationarity
    tester = StationarityTester()
    
    print("Testing non-stationary series:")
    result_ns = tester.combined_stationarity_test(pd.Series(non_stationary))
    print(result_ns['combined_conclusion'])
    print(result_ns['recommended_action'])
    
    print("\nTesting stationary series:")
    result_s = tester.combined_stationarity_test(pd.Series(stationary))
    print(result_s['combined_conclusion'])
    print(result_s['recommended_action'])
    
    # Test residual diagnostics
    residuals = pd.Series(np.random.normal(0, 1, 100))
    fitted = pd.Series(np.random.normal(5, 2, 100))
    
    diagnostics = ResidualDiagnostics()
    residual_results = diagnostics.comprehensive_residual_analysis(residuals, fitted)
    
    print(f"\nResidual Analysis:")
    print(f"Model adequacy: {residual_results['model_adequacy']['percentage']:.1f}%")
    print(residual_results['model_adequacy']['interpretation'])