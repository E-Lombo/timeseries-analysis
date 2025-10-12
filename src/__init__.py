"""
Glucose Time Series Analysis Package
===================================

A comprehensive Python package for glucose time-series analysis, modeling, and forecasting.

This package provides:
- Statistical tests for time series stationarity
- Feature engineering for time series data
- ARIMA/ARIMAX modeling with automatic order selection
- Machine learning models (Random Forest, Neural Networks)
- Comprehensive model evaluation and diagnostics
- Visualization utilities for time series and health data
"""

# Import main classes for easy access
from .models.arima_models import ARIMAModeler
from .models.ml_models import MLTimeSeriesModeler
from .models.model_evaluation import ModelEvaluator
from .features.feature_engineering import TimeSeriesFeatureEngineer
from .utils.statistical_tests import StationarityTester, ResidualDiagnostics
from .visualization.plotting import TimeSeriesPlotter

__all__ = [
    "ARIMAModeler",
    "MLTimeSeriesModeler", 
    "ModelEvaluator",
    "TimeSeriesFeatureEngineer",
    "StationarityTester",
    "ResidualDiagnostics",
    "TimeSeriesPlotter"
]