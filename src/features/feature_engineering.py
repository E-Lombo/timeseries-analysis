#!/usr/bin/env python3
"""
Feature Engineering Module for Time Series Analysis
==================================================

Creates lagged features, interaction terms, and engineered features
for glucose time-series modeling.

Author: [Your Name]
Created: October 11, 2025
"""

import numpy as np
import pandas as pd
import warnings
from typing import Dict, List, Tuple, Optional, Union, Any
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
import matplotlib.pyplot as plt
import seaborn as sns

class TimeSeriesFeatureEngineer:
    """
    Comprehensive feature engineering for time series data.
    """
    
    def __init__(self):
        """Initialize the feature engineer."""
        self.scalers = {}
        self.feature_names = []
        self.feature_importance = {}
    
    def create_lagged_features(self, df: pd.DataFrame, columns: List[str], 
                             lags: List[int], drop_na: bool = True) -> pd.DataFrame:
        """
        Create lagged versions of specified columns.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        columns : List[str]
            Columns to create lags for
        lags : List[int]
            List of lag values (e.g., [1, 2, 3, 6, 12])
        drop_na : bool
            Whether to drop rows with NaN values
            
        Returns:
        --------
        pd.DataFrame : DataFrame with lagged features
        """
        result_df = df.copy()
        
        for col in columns:
            if col not in df.columns:
                warnings.warn(f"Column '{col}' not found in dataframe")
                continue
                
            for lag in lags:
                lag_col_name = f"{col}_lag_{lag}"
                result_df[lag_col_name] = df[col].shift(lag)
                self.feature_names.append(lag_col_name)
        
        if drop_na:
            result_df = result_df.dropna()
            
        return result_df
    
    def create_rolling_features(self, df: pd.DataFrame, columns: List[str], 
                              windows: List[int], functions: List[str] = None) -> pd.DataFrame:
        """
        Create rolling window features (mean, std, min, max, etc.).
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        columns : List[str]
            Columns to create rolling features for
        windows : List[int]
            Window sizes for rolling statistics
        functions : List[str]
            Statistical functions to apply ('mean', 'std', 'min', 'max', 'median')
            
        Returns:
        --------
        pd.DataFrame : DataFrame with rolling features
        """
        if functions is None:
            functions = ['mean', 'std']
            
        result_df = df.copy()
        
        for col in columns:
            if col not in df.columns:
                warnings.warn(f"Column '{col}' not found in dataframe")
                continue
                
            for window in windows:
                for func in functions:
                    feature_name = f"{col}_rolling_{window}_{func}"
                    
                    if func == 'mean':
                        result_df[feature_name] = df[col].rolling(window=window).mean()
                    elif func == 'std':
                        result_df[feature_name] = df[col].rolling(window=window).std()
                    elif func == 'min':
                        result_df[feature_name] = df[col].rolling(window=window).min()
                    elif func == 'max':
                        result_df[feature_name] = df[col].rolling(window=window).max()
                    elif func == 'median':
                        result_df[feature_name] = df[col].rolling(window=window).median()
                    elif func == 'sum':
                        result_df[feature_name] = df[col].rolling(window=window).sum()
                    
                    self.feature_names.append(feature_name)
        
        return result_df
    
    def create_interaction_features(self, df: pd.DataFrame, column_pairs: List[Tuple[str, str]],
                                  interaction_types: List[str] = None) -> pd.DataFrame:
        """
        Create interaction features between column pairs.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        column_pairs : List[Tuple[str, str]]
            Pairs of columns to create interactions for
        interaction_types : List[str]
            Types of interactions ('multiply', 'add', 'subtract', 'divide', 'ratio')
            
        Returns:
        --------
        pd.DataFrame : DataFrame with interaction features
        """
        if interaction_types is None:
            interaction_types = ['multiply']
            
        result_df = df.copy()
        
        for col1, col2 in column_pairs:
            if col1 not in df.columns or col2 not in df.columns:
                warnings.warn(f"One or both columns '{col1}', '{col2}' not found")
                continue
                
            for interaction_type in interaction_types:
                if interaction_type == 'multiply':
                    feature_name = f"{col1}_x_{col2}"
                    result_df[feature_name] = df[col1] * df[col2]
                elif interaction_type == 'add':
                    feature_name = f"{col1}_plus_{col2}"
                    result_df[feature_name] = df[col1] + df[col2]
                elif interaction_type == 'subtract':
                    feature_name = f"{col1}_minus_{col2}"
                    result_df[feature_name] = df[col1] - df[col2]
                elif interaction_type == 'divide':
                    feature_name = f"{col1}_div_{col2}"
                    result_df[feature_name] = df[col1] / (df[col2] + 1e-8)  # Add small epsilon to avoid division by zero
                elif interaction_type == 'ratio':
                    feature_name = f"{col1}_ratio_{col2}"
                    result_df[feature_name] = df[col1] / (df[col1] + df[col2] + 1e-8)
                
                self.feature_names.append(feature_name)
        
        return result_df
    
    def create_time_features(self, df: pd.DataFrame, timestamp_col: str) -> pd.DataFrame:
        """
        Create time-based features from timestamp column.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        timestamp_col : str
            Name of timestamp column
            
        Returns:
        --------
        pd.DataFrame : DataFrame with time features
        """
        result_df = df.copy()
        
        if timestamp_col not in df.columns:
            warnings.warn(f"Timestamp column '{timestamp_col}' not found")
            return result_df
        
        # Ensure timestamp column is datetime
        result_df[timestamp_col] = pd.to_datetime(result_df[timestamp_col])
        
        # Extract time components
        result_df['hour'] = result_df[timestamp_col].dt.hour
        result_df['day_of_week'] = result_df[timestamp_col].dt.dayofweek
        result_df['day_of_month'] = result_df[timestamp_col].dt.day
        result_df['month'] = result_df[timestamp_col].dt.month
        result_df['quarter'] = result_df[timestamp_col].dt.quarter
        result_df['is_weekend'] = (result_df[timestamp_col].dt.dayofweek >= 5).astype(int)
        
        # Create cyclical features for circular time variables
        result_df['hour_sin'] = np.sin(2 * np.pi * result_df['hour'] / 24)
        result_df['hour_cos'] = np.cos(2 * np.pi * result_df['hour'] / 24)
        result_df['day_of_week_sin'] = np.sin(2 * np.pi * result_df['day_of_week'] / 7)
        result_df['day_of_week_cos'] = np.cos(2 * np.pi * result_df['day_of_week'] / 7)
        result_df['month_sin'] = np.sin(2 * np.pi * result_df['month'] / 12)
        result_df['month_cos'] = np.cos(2 * np.pi * result_df['month'] / 12)
        
        time_features = ['hour', 'day_of_week', 'day_of_month', 'month', 'quarter', 'is_weekend',
                        'hour_sin', 'hour_cos', 'day_of_week_sin', 'day_of_week_cos', 'month_sin', 'month_cos']
        
        self.feature_names.extend(time_features)
        
        return result_df
    
    def create_glucose_specific_features(self, df: pd.DataFrame, 
                                       glucose_col: str = 'Libre GL', 
                                       minutes_col: str = 'Minutes_from_meal') -> pd.DataFrame:
        """
        Create glucose-specific features for meal response analysis.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        glucose_col : str
            Name of glucose column
        minutes_col : str
            Name of minutes from meal column
            
        Returns:
        --------
        pd.DataFrame : DataFrame with glucose-specific features
        """
        result_df = df.copy()
        
        if glucose_col not in df.columns:
            warnings.warn(f"Glucose column '{glucose_col}' not found")
            return result_df
        
        # Rate of change features
        result_df['glucose_rate_of_change'] = result_df[glucose_col].diff()
        result_df['glucose_rate_of_change_abs'] = np.abs(result_df['glucose_rate_of_change'])
        
        # Acceleration (second derivative)
        result_df['glucose_acceleration'] = result_df['glucose_rate_of_change'].diff()
        
        # Time-based features if minutes from meal is available
        if minutes_col in df.columns:
            result_df['pre_meal'] = (result_df[minutes_col] < 0).astype(int)
            result_df['post_meal'] = (result_df[minutes_col] > 0).astype(int)
            result_df['meal_phase'] = pd.cut(result_df[minutes_col], 
                                           bins=[-np.inf, -60, 0, 60, 120, np.inf],
                                           labels=['pre_1h', 'pre_meal', 'post_1h', 'post_2h', 'post_late'])
            
            # One-hot encode meal phase
            meal_phase_dummies = pd.get_dummies(result_df['meal_phase'], prefix='phase')
            result_df = pd.concat([result_df, meal_phase_dummies], axis=1)
            
            # Distance from meal features
            result_df['minutes_abs'] = np.abs(result_df[minutes_col])
            result_df['time_since_meal_squared'] = result_df[minutes_col] ** 2
        
        glucose_features = ['glucose_rate_of_change', 'glucose_rate_of_change_abs', 'glucose_acceleration',
                          'pre_meal', 'post_meal', 'minutes_abs', 'time_since_meal_squared']
        
        # Add meal phase dummy columns
        phase_columns = [col for col in result_df.columns if col.startswith('phase_')]
        glucose_features.extend(phase_columns)
        
        self.feature_names.extend([f for f in glucose_features if f in result_df.columns])
        
        return result_df
    
    def create_meal_features(self, df: pd.DataFrame, meal_prefix: str = 'Meal_') -> pd.DataFrame:
        """
        Create features based on meal information.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        meal_prefix : str
            Prefix for meal columns
            
        Returns:
        --------
        pd.DataFrame : DataFrame with meal-based features
        """
        result_df = df.copy()
        
        meal_columns = [col for col in df.columns if col.startswith(meal_prefix)]
        
        # Nutritional ratios
        if f'{meal_prefix}Carbs' in meal_columns and f'{meal_prefix}Calories' in meal_columns:
            result_df['carb_calorie_ratio'] = result_df[f'{meal_prefix}Carbs'] / (result_df[f'{meal_prefix}Calories'] + 1e-8)
            self.feature_names.append('carb_calorie_ratio')
        
        if f'{meal_prefix}Protein' in meal_columns and f'{meal_prefix}Calories' in meal_columns:
            result_df['protein_calorie_ratio'] = result_df[f'{meal_prefix}Protein'] / (result_df[f'{meal_prefix}Calories'] + 1e-8)
            self.feature_names.append('protein_calorie_ratio')
        
        if f'{meal_prefix}Fat' in meal_columns and f'{meal_prefix}Calories' in meal_columns:
            result_df['fat_calorie_ratio'] = result_df[f'{meal_prefix}Fat'] / (result_df[f'{meal_prefix}Calories'] + 1e-8)
            self.feature_names.append('fat_calorie_ratio')
        
        # Macronutrient balance
        macro_cols = [f'{meal_prefix}Carbs', f'{meal_prefix}Protein', f'{meal_prefix}Fat']
        if all(col in meal_columns for col in macro_cols):
            result_df['total_macros'] = result_df[macro_cols].sum(axis=1)
            result_df['carb_macro_ratio'] = result_df[f'{meal_prefix}Carbs'] / (result_df['total_macros'] + 1e-8)
            result_df['protein_macro_ratio'] = result_df[f'{meal_prefix}Protein'] / (result_df['total_macros'] + 1e-8)
            result_df['fat_macro_ratio'] = result_df[f'{meal_prefix}Fat'] / (result_df['total_macros'] + 1e-8)
            
            meal_features = ['total_macros', 'carb_macro_ratio', 'protein_macro_ratio', 'fat_macro_ratio']
            self.feature_names.extend(meal_features)
        
        # Meal size categories
        if f'{meal_prefix}Calories' in meal_columns:
            result_df['meal_size_category'] = pd.cut(result_df[f'{meal_prefix}Calories'],
                                                   bins=[0, 200, 500, 800, np.inf],
                                                   labels=['snack', 'small', 'medium', 'large'])
            
            # One-hot encode meal size
            size_dummies = pd.get_dummies(result_df['meal_size_category'], prefix='meal_size')
            result_df = pd.concat([result_df, size_dummies], axis=1)
            
            size_columns = [col for col in result_df.columns if col.startswith('meal_size_')]
            self.feature_names.extend(size_columns)
        
        return result_df
    
    def create_polynomial_features(self, df: pd.DataFrame, columns: List[str], 
                                 degree: int = 2, interaction_only: bool = False) -> pd.DataFrame:
        """
        Create polynomial features for specified columns.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        columns : List[str]
            Columns to create polynomial features for
        degree : int
            Degree of polynomial features
        interaction_only : bool
            Whether to include only interaction terms
            
        Returns:
        --------
        pd.DataFrame : DataFrame with polynomial features
        """
        result_df = df.copy()
        
        # Check if columns exist
        existing_columns = [col for col in columns if col in df.columns]
        if not existing_columns:
            warnings.warn("No specified columns found for polynomial features")
            return result_df
        
        # Create polynomial features
        poly = PolynomialFeatures(degree=degree, interaction_only=interaction_only, include_bias=False)
        
        try:
            poly_features = poly.fit_transform(df[existing_columns])
            poly_feature_names = poly.get_feature_names_out(existing_columns)
            
            # Add new polynomial features (skip original features)
            original_count = len(existing_columns)
            new_features = poly_features[:, original_count:]
            new_feature_names = poly_feature_names[original_count:]
            
            poly_df = pd.DataFrame(new_features, columns=new_feature_names, index=df.index)
            result_df = pd.concat([result_df, poly_df], axis=1)
            
            self.feature_names.extend(new_feature_names)
            
        except Exception as e:
            warnings.warn(f"Error creating polynomial features: {e}")
        
        return result_df
    
    def scale_features(self, df: pd.DataFrame, columns: List[str], 
                      method: str = 'standard', fit_on_train: bool = True) -> pd.DataFrame:
        """
        Scale specified features.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        columns : List[str]
            Columns to scale
        method : str
            Scaling method ('standard', 'minmax', 'robust')
        fit_on_train : bool
            Whether this is training data (fit scaler) or test data (use existing scaler)
            
        Returns:
        --------
        pd.DataFrame : DataFrame with scaled features
        """
        result_df = df.copy()
        
        existing_columns = [col for col in columns if col in df.columns]
        if not existing_columns:
            warnings.warn("No specified columns found for scaling")
            return result_df
        
        scaler_key = f"{method}_scaler"
        
        if fit_on_train or scaler_key not in self.scalers:
            if method == 'standard':
                scaler = StandardScaler()
            elif method == 'minmax':
                scaler = MinMaxScaler()
            else:
                warnings.warn(f"Unknown scaling method: {method}. Using standard scaling.")
                scaler = StandardScaler()
            
            # Fit and transform
            result_df[existing_columns] = scaler.fit_transform(df[existing_columns])
            self.scalers[scaler_key] = scaler
        else:
            # Transform using existing scaler
            scaler = self.scalers[scaler_key]
            result_df[existing_columns] = scaler.transform(df[existing_columns])
        
        return result_df
    
    def select_features(self, X: pd.DataFrame, y: pd.Series, 
                       method: str = 'f_regression', k: int = 10) -> Tuple[pd.DataFrame, List[str]]:
        """
        Select top k features using statistical tests.
        
        Parameters:
        -----------
        X : pd.DataFrame
            Feature matrix
        y : pd.Series
            Target variable
        method : str
            Selection method ('f_regression', 'mutual_info')
        k : int
            Number of features to select
            
        Returns:
        --------
        Tuple[pd.DataFrame, List[str]] : Selected features dataframe and feature names
        """
        if method == 'f_regression':
            selector = SelectKBest(score_func=f_regression, k=k)
        elif method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_regression, k=k)
        else:
            warnings.warn(f"Unknown selection method: {method}. Using f_regression.")
            selector = SelectKBest(score_func=f_regression, k=k)
        
        # Handle missing values
        X_clean = X.fillna(X.median())
        y_clean = y.dropna()
        
        # Align X and y
        common_index = X_clean.index.intersection(y_clean.index)
        X_aligned = X_clean.loc[common_index]
        y_aligned = y_clean.loc[common_index]
        
        try:
            X_selected = selector.fit_transform(X_aligned, y_aligned)
            selected_features = X_aligned.columns[selector.get_support()].tolist()
            
            # Store feature importance scores
            scores = selector.scores_
            feature_scores = dict(zip(X_aligned.columns, scores))
            self.feature_importance[method] = feature_scores
            
            selected_df = pd.DataFrame(X_selected, columns=selected_features, index=X_aligned.index)
            return selected_df, selected_features
            
        except Exception as e:
            warnings.warn(f"Feature selection failed: {e}")
            return X, X.columns.tolist()
    
    def create_comprehensive_features(self, df: pd.DataFrame, 
                                    glucose_col: str = 'Libre GL',
                                    timestamp_col: str = 'Timestamp',
                                    minutes_col: str = 'Minutes_from_meal') -> pd.DataFrame:
        """
        Create a comprehensive set of features for glucose modeling.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        glucose_col : str
            Name of glucose column
        timestamp_col : str
            Name of timestamp column
        minutes_col : str
            Name of minutes from meal column
            
        Returns:
        --------
        pd.DataFrame : DataFrame with comprehensive feature set
        """
        print("Creating comprehensive feature set...")
        
        result_df = df.copy()
        original_cols = result_df.columns.tolist()
        
        # 1. Time-based features
        if timestamp_col in result_df.columns:
            print("  - Creating time features...")
            result_df = self.create_time_features(result_df, timestamp_col)
        
        # 2. Lagged glucose features
        if glucose_col in result_df.columns:
            print("  - Creating lagged glucose features...")
            result_df = self.create_lagged_features(result_df, [glucose_col], [1, 2, 3, 6, 12], drop_na=False)
        
        # 3. Rolling window features
        if glucose_col in result_df.columns:
            print("  - Creating rolling window features...")
            result_df = self.create_rolling_features(result_df, [glucose_col], [5, 10, 15], ['mean', 'std'])
        
        # 4. Glucose-specific features
        print("  - Creating glucose-specific features...")
        result_df = self.create_glucose_specific_features(result_df, glucose_col, minutes_col)
        
        # 5. Meal-based features
        print("  - Creating meal features...")
        result_df = self.create_meal_features(result_df)
        
        # 6. Interaction features (glucose with time features)
        if glucose_col in result_df.columns and 'hour' in result_df.columns:
            print("  - Creating interaction features...")
            interaction_pairs = [(glucose_col, 'hour'), (glucose_col, 'is_weekend')]
            interaction_pairs = [(c1, c2) for c1, c2 in interaction_pairs if c1 in result_df.columns and c2 in result_df.columns]
            if interaction_pairs:
                result_df = self.create_interaction_features(result_df, interaction_pairs)
        
        # 7. Polynomial features for key variables
        key_vars = [glucose_col, minutes_col, 'Meal_Carbs', 'Meal_Calories']
        existing_key_vars = [var for var in key_vars if var in result_df.columns]
        if len(existing_key_vars) >= 2:
            print("  - Creating polynomial features...")
            result_df = self.create_polynomial_features(result_df, existing_key_vars[:2], degree=2, interaction_only=True)
        
        new_features = [col for col in result_df.columns if col not in original_cols]
        print(f"  - Created {len(new_features)} new features")
        
        return result_df
    
    def plot_feature_importance(self, method: str = 'f_regression', top_k: int = 15, 
                              figsize: Tuple[int, int] = (10, 8)) -> None:
        """
        Plot feature importance scores.
        
        Parameters:
        -----------
        method : str
            Feature selection method used
        top_k : int
            Number of top features to display
        figsize : tuple
            Figure size
        """
        if method not in self.feature_importance:
            print(f"No feature importance scores found for method: {method}")
            return
        
        scores = self.feature_importance[method]
        sorted_features = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        features, importance_scores = zip(*sorted_features)
        
        plt.figure(figsize=figsize)
        sns.barplot(x=list(importance_scores), y=list(features))
        plt.title(f'Top {top_k} Feature Importance Scores ({method})')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.show()


# Example usage and testing
if __name__ == "__main__":
    # Generate sample glucose data for testing
    np.random.seed(42)
    n = 200
    
    dates = pd.date_range('2025-01-01', periods=n, freq='15min')
    glucose = 120 + 30 * np.sin(np.arange(n) * 2 * np.pi / 96) + np.random.normal(0, 10, n)  # Daily cycle with noise
    minutes_from_meal = np.random.randint(-120, 180, n)
    
    # Sample meal data
    meal_calories = np.random.randint(200, 800, n)
    meal_carbs = np.random.randint(20, 100, n)
    meal_protein = np.random.randint(10, 50, n)
    meal_fat = np.random.randint(5, 40, n)
    
    sample_df = pd.DataFrame({
        'Timestamp': dates,
        'Libre GL': glucose,
        'Minutes_from_meal': minutes_from_meal,
        'Meal_Calories': meal_calories,
        'Meal_Carbs': meal_carbs,
        'Meal_Protein': meal_protein,
        'Meal_Fat': meal_fat
    })
    
    # Test feature engineering
    engineer = TimeSeriesFeatureEngineer()
    
    print("Original dataframe shape:", sample_df.shape)
    
    # Create comprehensive features
    enhanced_df = engineer.create_comprehensive_features(sample_df)
    
    print("Enhanced dataframe shape:", enhanced_df.shape)
    print("New features created:", len(engineer.feature_names))
    
    # Test feature selection
    if 'Libre GL' in enhanced_df.columns:
        feature_cols = [col for col in enhanced_df.columns if col not in ['Timestamp', 'Libre GL']]
        X = enhanced_df[feature_cols].fillna(method='ffill').fillna(method='bfill')
        y = enhanced_df['Libre GL']
        
        X_selected, selected_features = engineer.select_features(X, y, k=min(10, len(feature_cols)))
        print(f"Selected {len(selected_features)} features:", selected_features[:5], "...")