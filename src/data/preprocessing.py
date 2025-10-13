#!/usr/bin/env python3
"""
Glucose Health Data Preprocessing Pipeline
=========================================

This script processes multi-patient continuous glucose monitoring (CGM) data
with meal information for time-series analysis and modeling.

Input: Raw PhysioNet CGMacros dataset files
Output: Processed meal-windowed datasets ready for ARIMA/ML analysis

Author: [Your Name]
Created: October 11, 2025
"""

import sys
import os
import warnings
from datetime import timedelta
from pathlib import Path

# Standard data science libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
warnings.filterwarnings('ignore')
np.random.seed(42)

# Display settings
pd.set_option('display.max_columns', None)
pd.set_option('display.precision', 4)

def setup_directories():
    """Setup input and output directory paths."""
    raw_data_folder = "/home/elombo/timeseries-analysis/data/raw"
    processed_data_folder = "/home/elombo/timeseries-analysis/data/processed"
    patient_metadata_folder = os.path.join(raw_data_folder, "CGMacros")
    
    # Create processed data folder if it doesn't exist
    os.makedirs(processed_data_folder, exist_ok=True)
    
    return raw_data_folder, processed_data_folder, patient_metadata_folder

def load_and_clean_metadata(patient_metadata_folder):
    """
    Load and clean patient metadata from multiple CSV files.
    
    Returns:
    --------
    tuple: (merged_metadata_clean, subject_ids)
    """
    print("Loading metadata files...")
    
    # Load metadata files
    bio_md = pd.read_csv(os.path.join(patient_metadata_folder, 'bio.csv'))
    gut_health_md = pd.read_csv(os.path.join(patient_metadata_folder, 'gut_health_test.csv'))
    microbes_md = pd.read_csv(os.path.join(patient_metadata_folder, 'microbes.csv'))
    
    # Clean biographical metadata
    bio_md['Gender'] = bio_md['Gender'].astype('category')
    
    # Drop unnecessary columns
    cols_to_drop = ['Collection time PDL (Lab)', 'Time (t)', 'Time (t).1', 'Time (t).2']
    bio_md.drop([col for col in cols_to_drop if col in bio_md.columns], axis=1, inplace=True)
    
    # Standardize race/ethnicity labels
    bio_md.replace(to_replace='Black, African American', value='African American', inplace=True)
    bio_md['Self-identify'] = bio_md['Self-identify'].astype('category')
    
    # One-hot encode categorical variables
    bio_md = pd.get_dummies(bio_md, columns=['Gender', 'Self-identify'])
    
    # Convert boolean columns to integers
    bool_cols = bio_md.select_dtypes(include='bool').columns
    bio_md[bool_cols] = bio_md[bool_cols].astype(int)
    
    # Merge all metadata
    merged_md = bio_md.merge(gut_health_md, on='subject').merge(microbes_md, on='subject')
    merged_md_clean = merged_md.dropna()
    
    subject_ids = merged_md_clean.subject.values
    print(f"Loaded metadata for {len(subject_ids)} subjects")
    
    return merged_md_clean, subject_ids

def extract_meal_windows(health_df, meals_df, pre_hours=2, post_hours=3):
    """
    Extract health monitoring data within [-pre_hours, +post_hours] window for each meal.
    Strictly excludes meal windows that contain more than 1 meal to ensure clean analysis.
    Multiple validation checks are performed to ensure data integrity.
    
    Parameters:
    -----------
    health_df : pd.DataFrame
        Health monitoring dataframe with 'Timestamp' and health metrics
    meals_df : pd.DataFrame
        Meals dataframe with 'Timestamp' and meal information
    pre_hours : int
        Hours before meal to include (default: 2)
    post_hours : int
        Hours after meal to include (default: 3)
    
    Returns:
    --------
    dict : Dictionary with meal indices as keys and corresponding health data windows as values
    """
    if meals_df.empty or health_df.empty:
        return {}
    
    # Ensure timestamps are datetime objects
    health_df = health_df.copy()
    meals_df = meals_df.copy()
    
    health_df['Timestamp'] = pd.to_datetime(health_df['Timestamp'])
    meals_df['Timestamp'] = pd.to_datetime(meals_df['Timestamp'])
    
    # Sort health data by timestamp for efficient filtering
    health_df = health_df.sort_values('Timestamp').reset_index(drop=True)
    # Sort meals data by timestamp for overlap checking
    meals_df = meals_df.sort_values('Timestamp').reset_index(drop=True)
    
    # Dictionary to store meal windows
    meal_windows = {}
    excluded_overlap_count = 0
    excluded_health_meal_count = 0
    
    for idx, meal_row in meals_df.iterrows():
        meal_time = meal_row['Timestamp']
        
        # Define time window
        start_time = meal_time - timedelta(hours=pre_hours)
        end_time = meal_time + timedelta(hours=post_hours)
        
        # STRICT CHECK 1: Check if any other meals fall within this window (using meals_df)
        other_meals_in_window = meals_df[
            (meals_df.index != idx) &  # Exclude the current meal
            (meals_df['Timestamp'] >= start_time) & 
            (meals_df['Timestamp'] <= end_time)
        ]
        
        # Skip this meal window if it contains other meals
        if len(other_meals_in_window) > 0:
            excluded_overlap_count += 1
            print(f"    Excluding meal {idx} at {meal_time.strftime('%H:%M')} - contains {len(other_meals_in_window)} other meal(s) in meals_df")
            continue
        
        # Filter health data within the window
        window_data = health_df[
            (health_df['Timestamp'] >= start_time) & 
            (health_df['Timestamp'] <= end_time)
        ].copy()
        
        if window_data.empty:
            continue
        
        # STRICT CHECK 2: Verify no meals exist in health data within this window 
        # (except at the exact meal time - allowing small timestamp differences)
        meal_tolerance_minutes = 5  # Allow 5-minute tolerance for meal time matching
        
        # Check for meal indicators in health data within the window
        meal_indicators_in_health = []
        meal_columns_in_health = ['Meal Type', 'Calories', 'Carbs', 'Protein', 'Fat', 'Fiber', 'Amount Consumed']
        
        for col in meal_columns_in_health:
            if col in window_data.columns:
                # Find non-null meal entries
                meal_entries = window_data[window_data[col].notna()]
                if not meal_entries.empty:
                    # Check if these meal entries are close to our target meal time
                    for _, entry in meal_entries.iterrows():
                        entry_time = entry['Timestamp']
                        time_diff_minutes = abs((entry_time - meal_time).total_seconds() / 60)
                        
                        if time_diff_minutes > meal_tolerance_minutes:
                            # Found a meal entry that's not our target meal
                            meal_indicators_in_health.append((entry_time, col, entry[col]))
        
        # Skip if we found other meals in the health data
        if meal_indicators_in_health:
            excluded_health_meal_count += 1
            meal_times = [entry[0].strftime('%H:%M') for entry in meal_indicators_in_health]
            print(f"    Excluding meal {idx} at {meal_time.strftime('%H:%M')} - found other meal indicators in health data at: {meal_times}")
            continue
        
        # STRICT CHECK 3: Additional validation for Amount Consumed > 100 in this window
        if 'Amount Consumed' in window_data.columns:
            large_amounts = window_data[window_data['Amount Consumed'] > 100]
            if not large_amounts.empty:
                print(f"    Excluding meal {idx} at {meal_time.strftime('%H:%M')} - found Amount Consumed > 100 in window")
                continue
        
        # Add relative time column (minutes from meal)
        window_data['Minutes_from_meal'] = (
            window_data['Timestamp'] - meal_time
        ).dt.total_seconds() / 60
        
        # Final validation: Ensure the meal window is valid
        if len(window_data) > 0:
            meal_windows[idx] = window_data.reset_index(drop=True)
    
    # Comprehensive reporting
    total_excluded = excluded_overlap_count + excluded_health_meal_count
    if total_excluded > 0:
        print(f"    TOTAL EXCLUSIONS: {total_excluded} meal windows")
        print(f"      - {excluded_overlap_count} due to meal overlap in meals_df")
        print(f"      - {excluded_health_meal_count} due to meal indicators in health data")
    
    return meal_windows


def process_patient_data(subject_id, raw_data_folder, processed_data_folder):
    """
    Process individual patient data file with strict filtering.
    
    Parameters:
    -----------
    subject_id : int
        Subject ID number
    raw_data_folder : str
        Path to raw data folder
    processed_data_folder : str
        Path to processed data output folder
        
    Returns:
    --------
    dict: Statistics about processed data
    """
    
    # Skip patients due to missing data columns
    if subject_id in (7, 11, 27, 29, 31, 32, 33, 34, 35, 38, 42, 46):
        print(f"Skipping patient {subject_id:02d} (missing columns)")
        return None
    
    print(f"\nProcessing Patient {subject_id:02d}...")
    
    # Load patient data
    filename = os.path.join(raw_data_folder, f"CGMacros/CGMacros-0{subject_id:02}/CGMacros-0{subject_id:02}.csv")
    
    if not os.path.exists(filename):
        print(f"Warning: File not found for patient {subject_id:02d}")
        return None
    
    try:
        df = pd.read_csv(filename)
    except Exception as e:
        print(f"Error loading data for patient {subject_id:02d}: {e}")
        return None
    
    # Clean and prepare data
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    
    # Handle categorical columns safely
    if 'Meal Type' in df.columns:
        df['Meal Type'] = df['Meal Type'].str.lower()
        df['Meal Type'] = df['Meal Type'].str.rstrip(' 1s')
        df['Meal Type'] = df['Meal Type'].astype('category')
    
    # Drop unnecessary columns
    cols_to_drop = ['Image path', 'Unnamed: 0', 'Steps', 'RecordIndex', 'Intensity', 'Sugar']
    df.drop([col for col in cols_to_drop if col in df.columns], axis=1, inplace=True)
    
    # Separate meals and health data
    meal_columns = ['Timestamp', 'Meal Type', 'Calories', 'Carbs', 'Protein', 'Fat', 'Fiber', 'Amount Consumed']
    available_meal_cols = [col for col in meal_columns if col in df.columns]
    
    if len(available_meal_cols) < 2:  # At least Timestamp and one meal attribute
        print(f"Insufficient meal data for patient {subject_id:02d}")
        return None
    
    # Extract meals data with STRICT filtering for Amount Consumed
    meals_data = df[available_meal_cols].dropna()
    
    # STRICT CHECK 1: Filter out meals with Amount Consumed > 100
    if 'Amount Consumed' in meals_data.columns:
        initial_meal_count = len(meals_data)
        meals_data = meals_data[meals_data['Amount Consumed'] <= 100]
        filtered_meal_count = len(meals_data)
        
        if initial_meal_count > filtered_meal_count:
            excluded_meals = initial_meal_count - filtered_meal_count
            print(f"  - STRICT FILTER: Excluded {excluded_meals} meals with Amount Consumed > 100")
    
    # STRICT CHECK 2: Also filter the health data to remove rows with Amount Consumed > 100
    health_data = df.copy()
    if 'Amount Consumed' in health_data.columns:
        initial_health_count = len(health_data)
        # Set Amount Consumed > 100 to NaN in health data (but keep the rows for other data)
        health_data.loc[health_data['Amount Consumed'] > 100, 'Amount Consumed'] = np.nan
        
        # Also filter out rows where the only data is meal data with Amount Consumed > 100
        health_data_filtered = health_data[
            health_data['Amount Consumed'].isna() | (health_data['Amount Consumed'] <= 100)
        ]
        
        if len(health_data_filtered) != initial_health_count:
            excluded_health_rows = initial_health_count - len(health_data_filtered)
            print(f"  - STRICT FILTER: Cleaned {excluded_health_rows} health data rows with Amount Consumed > 100")
            health_data = health_data_filtered
    
    print(f"  - Found {len(meals_data)} valid meals and {len(health_data)} health measurements after strict filtering")
    
    # Extract meal windows with strict multi-meal exclusion
    meal_windows = extract_meal_windows(health_data, meals_data, pre_hours=2, post_hours=3)
    
    print(f"  - FINAL RESULT: Extracted {len(meal_windows)} clean meal windows")
    
    # Additional validation: Check that saved meal windows don't contain multiple meals
    validated_windows = {}
    validation_failures = 0
    
    for meal_idx, window_data in meal_windows.items():
        # Count unique meal types in this window (excluding NaN)
        if 'Meal Type' in window_data.columns:
            unique_meals = window_data['Meal Type'].dropna().unique()
            if len(unique_meals) > 1:
                print(f"    VALIDATION FAILURE: Meal {meal_idx} contains multiple meal types: {unique_meals}")
                validation_failures += 1
                continue
        
        # Check for multiple Amount Consumed entries
        if 'Amount Consumed' in window_data.columns:
            consumed_entries = window_data[window_data['Amount Consumed'].notna() & (window_data['Amount Consumed'] > 0)]
            if len(consumed_entries) > 1:
                print(f"    VALIDATION FAILURE: Meal {meal_idx} contains multiple Amount Consumed entries")
                validation_failures += 1
                continue
        
        validated_windows[meal_idx] = window_data
    
    if validation_failures > 0:
        print(f"  - VALIDATION: Removed {validation_failures} additional windows that failed final checks")
        meal_windows = validated_windows
    
    # Save processed data
    patient_folder = os.path.join(processed_data_folder, f"patient_{subject_id:02d}")
    os.makedirs(patient_folder, exist_ok=True)
    
    # Save individual meal windows
    window_stats = []
    for meal_idx, window_data in meal_windows.items():
        filename = os.path.join(patient_folder, f"meal_{meal_idx}_window.csv")
        window_data.to_csv(filename, index=False)
        
        window_stats.append({
            'meal_idx': meal_idx,
            'data_points': len(window_data),
            'meal_type': window_data['Meal Type'].dropna().values[0] if 'Meal Type' in window_data.columns and not window_data['Meal Type'].dropna().empty else 'Unknown',
            'glucose_available': not window_data['Libre GL'].isna().all() if 'Libre GL' in window_data.columns else False
        })
    
    # Save combined data
    if meal_windows:
        combined_data = pd.concat(meal_windows.values(), ignore_index=True)
        combined_data['Subject_ID'] = subject_id
        combined_filename = os.path.join(patient_folder, "combined_meal_windows.csv")
        combined_data.to_csv(combined_filename, index=False)
        
        print(f"  - Saved combined data: {combined_data.shape}")
    
    # Save summary statistics
    summary = {
        'subject_id': subject_id,
        'total_meals': len(meals_data),
        'total_health_measurements': len(health_data),
        'meal_windows_extracted': len(meal_windows),
        'time_range_days': (health_data['Timestamp'].max() - health_data['Timestamp'].min()).days,
        'window_details': window_stats
    }
    
    return summary

def create_master_dataset(processed_data_folder, subject_ids):
    """
    Combine all patient data into master datasets.
    
    Parameters:
    -----------
    processed_data_folder : str
        Path to processed data folder
    subject_ids : list
        List of subject IDs to combine
    """
    print("\nCreating master dataset...")
    
    all_combined_data = []
    master_summary = []
    
    for subject_id in subject_ids:
        if subject_id in (7, 11, 27, 29, 31, 32, 33, 34, 35, 38, 42, 46):  
            continue
            
        patient_folder = os.path.join(processed_data_folder, f"patient_{subject_id:02d}")
        combined_file = os.path.join(patient_folder, "combined_meal_windows.csv")
        
        if os.path.exists(combined_file):
            try:
                patient_data = pd.read_csv(combined_file)
                patient_data['Subject_ID'] = subject_id
                all_combined_data.append(patient_data)
                
                master_summary.append({
                    'Subject_ID': subject_id,
                    'Meals': len(patient_data['Meal Type'].unique()) if 'Meal Type' in patient_data.columns else 0,
                    'Data_Points': len(patient_data),
                    'Days_Span': (pd.to_datetime(patient_data['Timestamp']).max() - 
                                 pd.to_datetime(patient_data['Timestamp']).min()).days
                })
                
            except Exception as e:
                print(f"Error loading patient {subject_id:02d}: {e}")
    
    # Save master combined dataset
    if all_combined_data:
        master_df = pd.concat(all_combined_data, ignore_index=True)
        master_filename = os.path.join(processed_data_folder, "master_meal_windows.csv")
        master_df.to_csv(master_filename, index=False)
        print(f"Master dataset saved: {master_df.shape}")
        
        # Save summary
        summary_df = pd.DataFrame(master_summary)
        summary_filename = os.path.join(processed_data_folder, "processing_summary.csv")
        summary_df.to_csv(summary_filename, index=False)
        print(f"Processing summary saved: {summary_df.shape}")
        
        return master_df, summary_df
    
    return None, None

def generate_processing_report(processed_data_folder, processing_stats):
    """Generate a summary report of the processing pipeline."""
    
    report = f"""
Glucose Data Processing Report
=============================
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

Processing Summary:
------------------
Total Patients Processed: {len([s for s in processing_stats if s is not None])}
Total Meal Windows Extracted: {sum(s['meal_windows_extracted'] for s in processing_stats if s is not None)}

Patient Details:
"""
    
    for stats in processing_stats:
        if stats is not None:
            report += f"""
Patient {stats['subject_id']:02d}:
  - Meals: {stats['total_meals']}
  - Health Measurements: {stats['total_health_measurements']}
  - Meal Windows: {stats['meal_windows_extracted']}
  - Time Span: {stats['time_range_days']} days
"""
    
    report += f"""

Output Files:
------------
- Individual patient data: data/processed/patient_XX/
- Master dataset: data/processed/master_meal_windows.csv
- Processing summary: data/processed/processing_summary.csv

Next Steps:
----------
1. Load master_meal_windows.csv for exploratory data analysis
2. Apply stationarity tests and preprocessing
3. Fit ARIMA and machine learning models
4. Perform forecasting validation

"""
    
    # Save report
    report_filename = os.path.join(processed_data_folder, "processing_report.txt")
    with open(report_filename, 'w') as f:
        f.write(report)
    
    print(f"Processing report saved to: {report_filename}")
    return report

def main():
    """Main processing pipeline."""
    print("Starting Glucose Health Data Processing Pipeline")
    print("=" * 50)
    
    # Setup directories
    raw_data_folder, processed_data_folder, patient_metadata_folder = setup_directories()
    
    # Load and clean metadata
    metadata, subject_ids = load_and_clean_metadata(patient_metadata_folder)
    
    # Process each patient
    processing_stats = []
    for subject_id in subject_ids:
        stats = process_patient_data(subject_id, raw_data_folder, processed_data_folder)
        processing_stats.append(stats)
    
    # Create master dataset
    master_df, summary_df = create_master_dataset(processed_data_folder, subject_ids)
    
    # Generate report
    report = generate_processing_report(processed_data_folder, processing_stats)
    
    print("\n" + "=" * 50)
    print("Processing Pipeline Complete!")
    print(f"Processed data saved to: {processed_data_folder}")
    
    if master_df is not None:
        print(f"Master dataset shape: {master_df.shape}")
        print(f"Subjects included: {master_df['Subject_ID'].nunique()}")
        print(f"Total meal windows: {len(master_df['Minutes_from_meal'].unique()) if 'Minutes_from_meal' in master_df.columns else 'N/A'}")

if __name__ == "__main__":
    main()