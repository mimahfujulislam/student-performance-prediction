"""
check_setup.py
--------------
A quick self-test for Phase 1. Run it after installing requirements:

    python check_setup.py

It checks that every library imports, the dataset loads, and the
validation logic catches a broken file.
"""

import importlib
import io

print("1) Checking libraries...")
for name in ["streamlit", "pandas", "numpy", "matplotlib", "seaborn", "sklearn", "joblib"]:
    try:
        module = importlib.import_module(name)
        print(f"   OK  {name:<11} {getattr(module, '__version__', '')}")
    except ImportError:
        print(f"   MISSING  {name}  ->  run: pip install -r requirements.txt")

print("\n2) Loading the sample dataset...")
from utils.config import FEATURES, TARGET
from utils.data_loader import load_sample_data, load_uploaded_csv, validate_dataset

df = load_sample_data()
print(f"   Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"   Missing values per column:\n{df.isna().sum().to_string()}")
print(f"   Duplicate rows: {df.duplicated().sum()}")

print("\n3) Validating the sample dataset...")
errors, warnings = validate_dataset(df)
print(f"   Errors:   {errors or 'none'}")
for w in warnings:
    print(f"   Warning:  {w}")

print("\n4) Checking that a broken CSV is rejected...")
bad_csv = io.StringIO("study_hours,attendance\n2,90\n3,80\n")
errors, _ = validate_dataset(load_uploaded_csv(bad_csv))
print(f"   Expected error caught: {errors[0]}")

print("\n5) Leakage check: target in features? ->", TARGET in FEATURES)
print("\nPhase 1 setup looks good!")
