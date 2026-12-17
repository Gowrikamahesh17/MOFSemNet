#!/usr/bin/env python
"""Compare the three pore columns of data/raw/MOFCSD.csv (code in src/experiments/columns.py).

Usage:  PYTHONPATH=. python scripts/check_dataset_columns.py
Writes  results/1_column_check/
"""
from src.experiments.columns import check_columns

check_columns("data/raw/MOFCSD.csv", "results/1_column_check")
