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
    Excludes meal windows that contain more than 1 meal to ensure clean analysis.
    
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
    excluded_count = 0
    
    for idx, meal_row in meals_df.iterrows():
        meal_time = meal_row['Timestamp']
        
        # Define time window
        start_time = meal_time - timedelta(hours=pre_hours)
        end_time = meal_time + timedelta(hours=post_hours)
        
        # Check if any other meals fall within this window
        other_meals_in_window = meals_df[
            (meals_df.index != idx) &  # Exclude the current meal
            (meals_df['Timestamp'] >= start_time) & 
            (meals_df['Timestamp'] <= end_time)
        ]
        
        # Skip this meal window if it contains other meals
        if len(other_meals_in_window) > 0:
            excluded_count += 1
            print(f"    Excluding meal {idx} at {meal_time.strftime('%H:%M')} - contains {len(other_meals_in_window)} other meal(s)")
            continue
        
        # Filter health data within the window
        window_data = health_df[
            (health_df['Timestamp'] >= start_time) & 
            (health_df['Timestamp'] <= end_time)
        ].copy()
        
        if not window_data.empty:
            # Add relative time column (minutes from meal)
            window_data['Minutes_from_meal'] = (
                window_data['Timestamp'] - meal_time
            ).dt.total_seconds() / 60
            
            meal_windows[idx] = window_data.reset_index(drop=True)
    
    if excluded_count > 0:
        print(f"    Excluded {excluded_count} meal windows containing multiple meals")
    
    return meal_windows

def process_patient_data(subject_id, raw_data_folder, processed_data_folder):
    """
    Process individual patient data file.
    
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
    
    # Skip patient 29 due to missing column
    if subject_id == 29:
        print(f"Skipping patient {subject_id:02d} (missing 'Amount Consumed' column)")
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
        df['Meal Type'] = df['Meal Type'].astype('category')
    
    # Drop unnecessary columns
    cols_to_drop = ['Image path', 'Unnamed: 0']
    df.drop([col for col in cols_to_drop if col in df.columns], axis=1, inplace=True)
    
    # Separate meals and health data
    meal_columns = ['Timestamp', 'Meal Type', 'Calories', 'Carbs', 'Protein', 'Fat', 'Fiber', 'Amount Consumed']
    available_meal_cols = [col for col in meal_columns if col in df.columns]
    
    if len(available_meal_cols) < 2:  # At least Timestamp and one meal attribute
        print(f"Insufficient meal data for patient {subject_id:02d}")
        return None
    
    # Extract meals and health data
    meals_data = df[available_meal_cols].dropna()
    health_data = df.copy()
    
    print(f"  - Found {len(meals_data)} meals and {len(health_data)} health measurements")
    
    # Extract meal windows
    meal_windows = extract_meal_windows(health_data, meals_data, pre_hours=2, post_hours=3)
    
    print(f"  - Extracted {len(meal_windows)} meal windows")
    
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
            'meal_type': window_data['Meal Type'].dropna().values if 'Meal Type' in window_data.columns else 'Unknown',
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
        if subject_id == 29:  # Skip patient 29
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