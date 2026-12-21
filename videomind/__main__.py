"""Unified CLI for the local VideoMind pipelines."""
import argparse
import importlib
import sys

COMMANDS = {
    "retrieve": ("pipelines.retrieve", "Search a video for matching clips"),
    "caption": ("pipelines.caption", "Generate timed descriptions and subtitles"),
    "qa": ("pipelines.qa", "Answer questions with frame evidence"),
    "evaluate": ("evaluation.runner", "Evaluate predictions or run inference"),
    "report": ("evaluation.report", "Inspect a run and recompute scores"),
}


def main():
    parser = argparse.ArgumentParser(prog="python -m videomind", description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name, (_, description) in COMMANDS.items():
        subs.add_parser(name, help=description, add_help=False)
    args = parser.parse_args(sys.argv[1:2])
    target = COMMANDS[args.command][0]
    sys.argv = [f"{parser.prog} {args.command}", *sys.argv[2:]]
    importlib.import_module(f"videomind.{target}").main()


if __name__ == "__main__":
    main()
