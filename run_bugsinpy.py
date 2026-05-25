#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Runner script for BugsInPy evaluation.
Use this if `python -m data.bugsinpy_eval` doesn't work.

Usage:
    python run_bugsinpy.py --bugsinpy-dir bugsinpy_data --verbose
    python run_bugsinpy.py --bugsinpy-dir bugsinpy_data --use-llm --verbose
    python run_bugsinpy.py --bugsinpy-dir bugsinpy_data --stats
    python run_bugsinpy.py --bugsinpy-dir bugsinpy_data --project pandas --verbose
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.bugsinpy_eval import main

if __name__ == "__main__":
    main()
