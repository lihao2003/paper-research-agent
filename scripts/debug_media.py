"""Run Figure/Table extraction without database, vector, Tantivy, or LLM setup."""

from __future__ import annotations

import sys

from paper_research_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["extract-media", *sys.argv[1:]]))
