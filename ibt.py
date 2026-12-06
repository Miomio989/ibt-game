#!/usr/bin/env python3
"""
Immortal Blades Tournament — Main Entry Point (v0.00.0.6)
Launch: python3 ibt.py
Headless visual verification: python3 ibt.py --capture-preview
"""
import argparse
import os
import sys

# Ensure project root is on sys.path regardless of working directory
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from game.engine import ImmortalBladesEngine


def main():
    parser = argparse.ArgumentParser(description="Immortal Blades Tournament (v0.00.0.6)")
    parser.add_argument(
        "--capture-preview",
        action="store_true",
        help="Run headless CPU vs CPU combat verification and save 1366x768 screenshots into the OS temp folder (ibt_captures)",
    )
    args = parser.parse_args()

    if args.capture_preview:
        eng = ImmortalBladesEngine(headless=True)
        eng.capture_headless_previews(os.path.join(__import__("tempfile").gettempdir(), "ibt_captures"))
    else:
        eng = ImmortalBladesEngine(headless=False)
        eng.run()


if __name__ == "__main__":
    main()
