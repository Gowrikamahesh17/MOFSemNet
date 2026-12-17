#!/usr/bin/env python
"""Unseen-linker evaluation with separately calibrated 90% intervals (code in src/experiments/).

Usage:  PYTHONPATH=. python scripts/evaluate_unseen_linkers.py [--smoke]
Writes  outputs/server_checks_run/ and a zip of it; then:
        python scripts/import_server_results.py outputs/server_checks_run.zip --overwrite
"""
from src.experiments.run import main

main()
