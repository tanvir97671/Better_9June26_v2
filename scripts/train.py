#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or fine-tune RealRF-FM.")
    parser.add_argument("--config", required=True, help="YAML or JSON config path.")
    args = parser.parse_args()
    from realrf_fm.config import load_config
    from realrf_fm.train_loop import run_training

    config = load_config(args.config)
    run_dir = run_training(config)
    print(f"Run complete: {run_dir}")


if __name__ == "__main__":
    main()
