"""Thin CLI wrapper for `wand.cli.infer_main`."""

from wand.cli import run_inference, infer_main

__all__ = ["run_inference", "infer_main"]

if __name__ == "__main__":
    infer_main()
