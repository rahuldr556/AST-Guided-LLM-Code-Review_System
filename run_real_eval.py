#!/usr/bin/env python
"""Runner for real-world eval. Use if `python -m data.run_real_eval` fails."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.run_real_eval import main
if __name__ == "__main__":
    main()
