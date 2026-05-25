#!/usr/bin/env python
"""Runner for 80-case benchmark. Use if `python -m src.paper_eval` fails."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.paper_eval import main
if __name__ == "__main__":
    main()
