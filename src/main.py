# -*- coding: utf-8 -*-
"""CLI entry point for the AST-Guided LLM Code Review Framework."""

import argparse
import json

from .pipeline import review_source
from .config import config


def main():

    parser = argparse.ArgumentParser(
        description="AST-Guided LLM Code Review Framework"
    )

    sub = parser.add_subparsers(dest="command")

    # Review command
    rp = sub.add_parser(
        "review",
        help="Review a Python file"
    )

    rp.add_argument(
        "file",
        help="Python file to review"
    )

    rp.add_argument(
        "--format",
        choices=["text", "json"],
        default="text"
    )

    rp.add_argument(
        "--use-llm",
        action="store_true",
        help="Use OpenAI API"
    )

    args = parser.parse_args()

    # =========================================================
    # REVIEW COMMAND
    # =========================================================

    if args.command == "review":

        llm_client = None

        if args.use_llm:

            try:
                from openai import OpenAI

                llm_client = OpenAI(
                    api_key=config.openai_api_key
                )

                print(
                    f"\nUsing OpenAI model: "
                    f"{config.openai_model}\n"
                )

            except Exception as e:

                print(
                    f"\nWarning: Could not initialize OpenAI: {e}\n"
                )

        # Read source file
        with open(args.file, "r", encoding="utf-8") as f:
            source = f.read()

        # Run review
        report = review_source(
            source=source,
            filename=args.file,
            llm_client=llm_client
        )

        # Output formatting
        if args.format == "json":

            try:
                print(
                    json.dumps(
                        report,
                        indent=2,
                        default=str
                    )
                )

            except Exception:
                print(report)

        else:
            print("\n")
            print("=" * 60)
            print("AST REVIEW REPORT")
            print("=" * 60)
            print(report)
            print("=" * 60)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()