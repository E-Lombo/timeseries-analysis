#!/usr/bin/env python3
"""
Machine Learning Models Module for Time Series Analysis
======================================================

Implements Random Forest, Neural Network, and other ML models
for glucose time-series prediction.

Author: [Your Name]
Created: October 11, 2025
"""

import numpy as np
import pandas as pd
import warnings
from typing import Dict, List, Tuple, Optional, Union, Any
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn imports
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

class MLTimeSeriesModeler:
    """
    Comprehensive machine learning modeling for time series prediction.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the ML modeler.
        
        Parameters:
        -----------
        random_state : int
            Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}
        self.best_model = None
        self.best_score = -np.inf
        self.training_history = {}
        
    def prepare_ml_data(self, df: pd.DataFrame, target_col: str, 
                       feature_cols: Optional[List[str]] = None,
                       test_size: float = 0.2, scale_features: bool = True,
                       time_series_split: bool = True) -> Dict[str, Any]:
        """
        Prepare data for machine learning models.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        target_col : str
            Target column name
        feature_cols : List[str], optional
            Feature columns (if None, uses all except target)
        test_size : float
            Proportion of data for testing
        scale_features : bool
            Whether to scale features
        time_series_split : bool
            Whether to use time series split (preserves temporal order)
            
        Returns:
        --------
        dict : Prepared data splits
        """
        # Handle missing target
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found")
        
        # Select features
        if feature_cols is None:
            feature_cols = [col for col in df.columns if col != target_col]
        else:
            feature_cols = [col for col in feature_cols if col in df.columns]
        
        if not feature_cols:
            raise ValueError("No valid feature columns found")
        
        # Remove rows with missing target values
        clean_df = df.dropna(subset=[target_col])
        
        # Handle missing feature values
        X = clean_df[feature_cols].fillna(clean_df[feature_cols].median())
        y = clean_df[target_col]
        
        # Train-test split
        if time_series_split:
            # Preserve temporal order
            split_idx = int(len(X) * (1 - test_size))
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=self.random_state
            )
        
        # Scale features if requested
        if scale_features:
            scaler = StandardScaler()
            X_train_scaled = pd.DataFrame(
                scaler.fit_transform(X_train), 
                columns=X_train.columns, 
                index=X_train.index
            )
            X_test_scaled = pd.DataFrame(
                scaler.transform(X_test), 
                columns=X_test.columns, 
                index=X_test.index
            )
            self.scalers['feature_scaler'] = scaler
        else:
            X_train_scaled, X_test_scaled = X_train, X_test
        
        return {
            'X_train': X_train_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_test': y_test,
            'feature_columns': feature_cols,
            'scaled': scale_features
        }
    
    def fit_linear_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                         X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Dict]:
        """
        Fit various linear regression models.
        
        Parameters:
        -----------
        X_train, y_train : Training data
        X_test, y_test : Testing data
            
        Returns:
        --------
        dict : Results for all linear models
        """
        linear_models = {
            'linear_regression': LinearRegression(),
            'ridge': Ridge(alpha=1.0, random_state=self.random_state),
            'lasso': Lasso(alpha=1.0, random_state=self.random_state),
            'elastic_net': ElasticNet(alpha=1.0, l1_ratio=0.5, random_state=self.random_state)
        }
        
        results = {}
        
        for name, model in linear_models.items():
            try:
                # Fit model
                model.fit(X_train, y_train)
                
                # Predictions
                y_pred_train = model.predict(X_train)
                y_pred_test = model.predict(X_test)
                
                # Metrics
                train_metrics = self._calculate_metrics(y_train, y_pred_train)
                test_metrics = self._calculate_metrics(y_test, y_pred_test)
                
                # Store results
                results[name] = {
                    'model': model,
                    'train_metrics': train_metrics,
                    'test_metrics': test_metrics,
                    'predictions_train': y_pred_train,
                    'predictions_test': y_pred_test,
                    'coefficients': getattr(model, 'coef_', None),
                    'intercept': getattr(model, 'intercept_', None)
                }
                
                # Store in main models dict
                self.models[name] = model
                
                # Update best model
                if test_metrics['r2'] > self.best_score:
                    self.best_score = test_metrics['r2']
                    self.best_model = model
                
                print(f"{name}: Train R²={train_metrics['r2']:.4f}, Test R²={test_metrics['r2']:.4f}, RMSE={test_metrics['rmse']:.4f}")
                
            except Exception as e:
                print(f"Error fitting {name}: {e}")
                results[name] = {'error': str(e)}
        
        return results
    
    def fit_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series,
                         X_test: pd.DataFrame, y_test: pd.Series,
                         n_estimators: int = 100, max_depth: Optional[int] = None,
                         hyperparameter_tuning: bool = False) -> Dict[str, Any]:
        """
        Fit Random Forest model with optional hyperparameter tuning.
        
        Parameters:
        -----------
        X_train, y_train : Training data
        X_test, y_test : Testing data
        n_estimators : int
            Number of trees
        max_depth : int, optional
            Maximum depth of trees
        hyperparameter_tuning : bool
            Whether to perform grid search
            
        Returns:
        --------
        dict : Random Forest results
        """
        try:
            if hyperparameter_tuning:
                # Grid search for hyperparameters
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 15, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
                
                rf = RandomForestRegressor(random_state=self.random_state)
                
                # Use TimeSeriesSplit for cross-validation
                tscv = TimeSeriesSplit(n_splits=5)
                grid_search = GridSearchCV(rf, param_grid, cv=tscv, scoring='neg_mean_squared_error', n_jobs=-1)
                
                print("Performing Random Forest hyperparameter tuning...")
                grid_search.fit(X_train, y_train)
                
                best_rf = grid_search.best_estimator_
                best_params = grid_search.best_params_
                
                print(f"Best Random Forest parameters: {best_params}")
                
            else:
                best_rf = RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=self.random_state,
                    n_jobs=-1
                )
                best_rf.fit(X_train, y_train)
                best_params = None
            
            # Predictions
            y_pred_train = best_rf.predict(X_train)
            y_pred_test = best_rf.predict(X_test)
            
            # Metrics
            train_metrics = self._calculate_metrics(y_train, y_pred_train)
            test_metrics = self._calculate_metrics(y_test, y_pred_test)
            
            # Feature importance
            feature_importance = dict(zip(X_train.columns, best_rf.feature_importances_))
            self.feature_importance['random_forest'] = feature_importance
            
            # Store results
            results = {
                'model': best_rf,
                'best_params': best_params,
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'predictions_train': y_pred_train,
                'predictions_test': y_pred_test,
                'feature_importance': feature_importance,
                'oob_score': best_rf.oob_score_ if hasattr(best_rf, 'oob_score_') else None
            }
            
            # Store in main models dict
            self.models['random_forest'] = best_rf
            
            # Update best model
            if test_metrics['r2'] > self.best_score:
                self.best_score = test_metrics['r2']
                self.best_model = best_rf
            
            print(f"Random Forest: Train R²={train_metrics['r2']:.4f}, Test R²={test_metrics['r2']:.4f}, RMSE={test_metrics['rmse']:.4f}")
            
            return results
            
        except Exception as e:
            print(f"Error fitting Random Forest: {e}")
            return {'error': str(e)}
    
    def fit_neural_network(self, X_train: pd.DataFrame, y_train: pd.Series,
                          X_test: pd.DataFrame, y_test: pd.Series,
                          hidden_layer_sizes: Tuple[int, ...] = (100, 50),
                          max_iter: int = 500, alpha: float = 0.001) -> Dict[str, Any]:
        """
        Fit Multi-layer Perceptron (Neural Network) model.
        
        Parameters:
        -----------
        X_train, y_train : Training data
        X_test, y_test : Testing data
        hidden_layer_sizes : tuple
            Sizes of hidden layers
        max_iter : int
            Maximum iterations
        alpha : float
            L2 regularization parameter
            
        Returns:
        --------
        dict : Neural Network results
        """
        try:
            # Create and fit neural network
            nn = MLPRegressor(
                hidden_layer_sizes=hidden_layer_sizes,
                max_iter=max_iter,
                alpha=alpha,
                random_state=self.random_state,
                early_stopping=True,
                validation_fraction=0.2
            )
            
            nn.fit(X_train, y_train)
            
            # Predictions
            y_pred_train = nn.predict(X_train)
            y_pred_test = nn.predict(X_test)
            
            # Metrics
            train_metrics = self._calculate_metrics(y_train, y_pred_train)
            test_metrics = self._calculate_metrics(y_test, y_pred_test)
            
            # Store results
            results = {
                'model': nn,
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'predictions_train': y_pred_train,
                'predictions_test': y_pred_test,
                'n_layers': nn.n_layers_,
                'n_outputs': nn.n_outputs_,
                'loss_curve': nn.loss_curve_ if hasattr(nn, 'loss_curve_') else None,
                'converged': nn.n_iter_ < max_iter
            }
            
            # Store in main models dict
            self.models['neural_network'] = nn
            
            # Update best model
            if test_metrics['r2'] > self.best_score:
                self.best_score = test_metrics['r2']
                self.best_model = nn
            
            convergence_status = "Converged" if results['converged'] else "Did not converge"
            print(f"Neural Network: Train R²={train_metrics['r2']:.4f}, Test R²={test_metrics['r2']:.4f}, RMSE={test_metrics['rmse']:.4f} ({convergence_status})")
            
            return results
            
        except Exception as e:
            print(f"Error fitting Neural Network: {e}")
            return {'error': str(e)}
    
    def fit_gradient_boosting(self, X_train: pd.DataFrame, y_train: pd.Series,
                             X_test: pd.DataFrame, y_test: pd.Series,
                             n_estimators: int = 100, learning_rate: float = 0.1,
                             max_depth: int = 3) -> Dict[str, Any]:
        """
        Fit Gradient Boosting model.
        
        Parameters:
        -----------
        X_train, y_train : Training data
        X_test, y_test : Testing data
        n_estimators : int
            Number of boosting stages
        learning_rate : float
            Learning rate shrinks contribution of each tree
        max_depth : int
            Maximum depth of trees
            
        Returns:
        --------
        dict : Gradient Boosting results
        """
        try:
            # Create and fit model
            gbm = GradientBoostingRegressor(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                random_state=self.random_state
            )
            
            gbm.fit(X_train, y_train)
            
            # Predictions
            y_pred_train = gbm.predict(X_train)
            y_pred_test = gbm.predict(X_test)
            
            # Metrics
            train_metrics = self._calculate_metrics(y_train, y_pred_train)
            test_metrics = self._calculate_metrics(y_test, y_pred_test)
            
            # Feature importance
            feature_importance = dict(zip(X_train.columns, gbm.feature_importances_))
            self.feature_importance['gradient_boosting'] = feature_importance
            
            # Store results
            results = {
                'model': gbm,
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'predictions_train': y_pred_train,
                'predictions_test': y_pred_test,
                'feature_importance': feature_importance,
                'oob_improvement': gbm.oob_improvement_
            }
            
            # Store in main models dict
            self.models['gradient_boosting'] = gbm
            
            # Update best model
            if test_metrics['r2'] > self.best_score:
                self.best_score = test_metrics['r2']
                self.best_model = gbm
            
            print(f"Gradient Boosting: Train R²={train_metrics['r2']:.4f}, Test R²={test_metrics['r2']:.4f}, RMSE={test_metrics['rmse']:.4f}")
            
            return results
            
        except Exception as e:
            print(f"Error fitting Gradient Boosting: {e}")
            return {'error': str(e)}
    
    def fit_all_models(self, data_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fit all available models and return comprehensive results.
        
        Parameters:
        -----------
        data_dict : dict
            Prepared data from prepare_ml_data()
            
        Returns:
        --------
        dict : Results from all models
        """
        X_train = data_dict['X_train']
        X_test = data_dict['X_test']
        y_train = data_dict['y_train']
        y_test = data_dict['y_test']
        
        print("Fitting all ML models...")
        print("=" * 50)
        
        all_results = {}
        
        # Linear models
        print("Fitting linear models...")
        linear_results = self.fit_linear_models(X_train, y_train, X_test, y_test)
        all_results.update(linear_results)
        
        # Random Forest
        print("\nFitting Random Forest...")
        rf_results = self.fit_random_forest(X_train, y_train, X_test, y_test)
        all_results['random_forest'] = rf_results
        
        # Neural Network
        print("\nFitting Neural Network...")
        nn_results = self.fit_neural_network(X_train, y_train, X_test, y_test)
        all_results['neural_network'] = nn_results
        
        # Gradient Boosting
        print("\nFitting Gradient Boosting...")
        gbm_results = self.fit_gradient_boosting(X_train, y_train, X_test, y_test)
        all_results['gradient_boosting'] = gbm_results
        
        return all_results
    
    def compare_models(self, metric: str = 'rmse') -> pd.DataFrame:
        """
        Compare all fitted models by specified metric.
        
        Parameters:
        -----------
        metric : str
            Metric to compare ('rmse', 'mae', 'r2')
            
        Returns:
        --------
        pd.DataFrame : Comparison table
        """
        if not self.models:
            print("No models fitted yet")
            return pd.DataFrame()
        
        comparison_data = []
        
        for model_name, model in self.models.items():
            # Try to get stored results first
            model_found = False
            
            # Check if we have stored results
            if hasattr(self, '_model_results'):
                for result_name, results in self._model_results.items():
                    if results.get('model') == model and 'test_metrics' in results:
                        metrics = results['test_metrics']
                        comparison_data.append({
                            'Model': model_name,
                            'RMSE': metrics['rmse'],
                            'MAE': metrics['mae'],
                            'R²': metrics['r2'],
                            'MSE': metrics['mse']
                        })
                        model_found = True
                        break
            
            if not model_found:
                # If no stored results, create dummy entry
                comparison_data.append({
                    'Model': model_name,
                    'RMSE': np.nan,
                    'MAE': np.nan,
                    'R²': np.nan,
                    'MSE': np.nan
                })
        
        if comparison_data:
            df = pd.DataFrame(comparison_data)
            
            # Sort by metric (ascending for RMSE/MAE, descending for R²)
            ascending = metric.lower() in ['rmse', 'mae', 'mse']
            sort_column = metric.upper() if metric.upper() in df.columns else 'RMSE'
            df = df.sort_values(by=sort_column, ascending=ascending)
            
            return df
        else:
            return pd.DataFrame()
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate regression metrics."""
        return {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred)
        }
    
    def plot_model_comparison(self, figsize: Tuple[int, int] = (12, 8)) -> None:
        """Plot comparison of all models."""
        comparison_df = self.compare_models()
        
        if comparison_df.empty:
            print("No models to compare")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # RMSE comparison
        sns.barplot(data=comparison_df, x='Model', y='RMSE', ax=axes[0, 0])
        axes[0, 0].set_title('RMSE Comparison (Lower is Better)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # R² comparison
        sns.barplot(data=comparison_df, x='Model', y='R²', ax=axes[0, 1])
        axes[0, 1].set_title('R² Comparison (Higher is Better)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # MAE comparison
        sns.barplot(data=comparison_df, x='Model', y='MAE', ax=axes[1, 0])
        axes[1, 0].set_title('MAE Comparison (Lower is Better)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Model ranking by R²
        ranking = comparison_df.nlargest(len(comparison_df), 'R²')
        sns.barplot(data=ranking, x='R²', y='Model', ax=axes[1, 1])
        axes[1, 1].set_title('Model Ranking by R²')
        
        plt.tight_layout()
        plt.show()
    
    def plot_feature_importance(self, model_name: str = 'random_forest', 
                               top_k: int = 15, figsize: Tuple[int, int] = (10, 8)) -> None:
        """
        Plot feature importance for tree-based models.
        
        Parameters:
        -----------
        model_name : str
            Name of model to plot importance for
        top_k : int
            Number of top features to display
        figsize : tuple
            Figure size
        """
        if model_name not in self.feature_importance:
            print(f"No feature importance data for {model_name}")
            return
        
        importance_dict = self.feature_importance[model_name]
        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        features, importance_scores = zip(*sorted_features)
        
        plt.figure(figsize=figsize)
        sns.barplot(x=list(importance_scores), y=list(features))
        plt.title(f'Top {top_k} Feature Importance: {model_name.replace("_", " ").title()}')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.show()
    
    def save_models(self, filepath: str) -> None:
        """Save all fitted models to file."""
        if self.models:
            joblib.dump({
                'models': self.models,
                'scalers': self.scalers,
                'feature_importance': self.feature_importance,
                'best_model': self.best_model
            }, filepath)
            print(f"Models saved to {filepath}")
        else:
            print("No models to save")
    
    def load_models(self, filepath: str) -> None:
        """Load models from file."""
        try:
            data = joblib.load(filepath)
            self.models = data['models']
            self.scalers = data['scalers']
            self.feature_importance = data['feature_importance']
            self.best_model = data['best_model']
            print(f"Models loaded from {filepath}")
        except Exception as e:
            print(f"Error loading models: {e}")


# Example usage and testing
if __name__ == "__main__":
    # Generate sample data for testing
    np.random.seed(42)
    n = 1000
    
    # Create features
    X1 = np.random.randn(n)
    X2 = np.random.randn(n)
    X3 = 0.5 * X1 + 0.3 * X2 + np.random.randn(n) * 0.1
    time_trend = np.arange(n) / n
    
    # Target with different relationships to features
    y = 2 * X1 + 1.5 * X2 + 0.5 * X3 + time_trend + np.random.randn(n) * 0.5
    
    # Create DataFrame
    df = pd.DataFrame({
        'feature1': X1,
        'feature2': X2,
        'feature3': X3,
        'time_trend': time_trend,
        'target': y
    })
    
    # Test ML modeling
    ml_modeler = MLTimeSeriesModeler(random_state=42)
    
    # Prepare data
    print("Preparing data...")
    data = ml_modeler.prepare_ml_data(df, 'target', scale_features=True)
    
    print(f"Training set size: {len(data['X_train'])}")
    print(f"Test set size: {len(data['X_test'])}")
    
    # Fit all models
    results = ml_modeler.fit_all_models(data)
    
    # Store results for comparison
    ml_modeler._model_results = results
    
    # Compare models
    print("\nModel Comparison:")
    comparison = ml_modeler.compare_models()
    print(comparison)
    
    # Plot comparisons
    ml_modeler.plot_model_comparison()
    
    # Plot feature importance if available
    if 'random_forest' in ml_modeler.feature_importance:
        ml_modeler.plot_feature_importance('random_forest')
    
    print(f"\nBest model R² score: {ml_modeler.best_score:.4f}")