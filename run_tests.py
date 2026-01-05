#!/usr/bin/env python
"""
Quick test runner for veco-ai test suite.
Runs tests with proper output and coverage reporting.
"""

import subprocess
import sys
from pathlib import Path


def run_tests(test_filter=None, coverage=False, verbose=True):
    """Run pytest with specified options."""
    repo_root = Path(__file__).parent
    
    cmd = [sys.executable, "-m", "pytest", "test/", "-v"] if verbose else [sys.executable, "-m", "pytest", "test/"]
    
    if coverage:
        cmd.extend(["--cov=veco_ai", "--cov-report=html", "--cov-report=term"])
    
    if test_filter:
        cmd.append(test_filter)
    
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=repo_root)
    return result.returncode


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run veco-ai tests")
    parser.add_argument("--filter", help="Filter tests (e.g., 'test_veco_ai.py::TestChunkText')")
    parser.add_argument("--coverage", action="store_true", help="Generate coverage report")
    parser.add_argument("-q", "--quiet", action="store_true", help="Quiet mode")
    
    args = parser.parse_args()
    exit_code = run_tests(test_filter=args.filter, coverage=args.coverage, verbose=not args.quiet)
    sys.exit(exit_code)
