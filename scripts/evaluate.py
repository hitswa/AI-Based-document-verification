#!/usr/bin/env python3

"""
Evaluation script (baseline classifier).

For now, evaluation is typically run inside the trainer after each epoch.
This script is a placeholder for loading a saved model artifact later.
"""

from __future__ import annotations

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--help-note", action="store_true")
    args = ap.parse_args()

    print(
        "Evaluation CLI is scaffolded. Next step: add model save/load (torch.save), then evaluate against a manifest.\n"
        "For now: use scripts/train.py with --val to see val accuracy per epoch."
    )


if __name__ == "__main__":
    main()

