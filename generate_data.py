"""
generate_data.py
----------------
Run this once to (re)create data/student_performance.csv:

    python generate_data.py
"""

from utils.config import SAMPLE_DATA_PATH
from utils.data_generator import generate_student_data


def main():
    df = generate_student_data()
    SAMPLE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    # index=False stops pandas from writing the row numbers as an extra column.
    df.to_csv(SAMPLE_DATA_PATH, index=False)
    print(f"Saved {len(df)} rows x {df.shape[1]} columns to {SAMPLE_DATA_PATH}")
    print("\nFirst 5 rows:")
    print(df.head())


if __name__ == "__main__":
    main()
