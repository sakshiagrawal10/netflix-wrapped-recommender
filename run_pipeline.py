# scripts/run_pipeline.py
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import data_prep
import recommender

def run_all():
    print("=========================================")
    print("1. RUNNING DATA PREPARATION (REAL DATA)")
    print("=========================================")
    data_prep.preprocess_data()
    
    print("\n=========================================")
    print("2. COMPUTING RECOMMENDATION SCORES")
    print("=========================================")
    recommender.calculate_recommendations()
    
    print("\n=========================================")
    print("Pipeline run completed. CSV datasets are ready.")
    print("=========================================")

if __name__ == "__main__":
    run_all()
