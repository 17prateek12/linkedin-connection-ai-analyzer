"""
CLI wrapper — thin entrypoint over the SOLID analyzer package.

Usage:
  python linkedin_connection_analyzer.py Connections.csv
  python linkedin_connection_analyzer.py Connections.csv --fast
"""

from __future__ import annotations

import argparse
import sys

from analyzer.adapters.csv_loader import load_connections_csv
from analyzer.domain.models import AnalysisOptions
from analyzer.services.container import build_analysis_service


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LinkedIn Connections Analyzer")
    parser.add_argument("csv_path", help="Path to Connections.csv")
    parser.add_argument("--fast", action="store_true", help="Keyword roles only, skip ATS")
    parser.add_argument("--no-llm", action="store_true", help="Disable Vertex AI classification")
    parser.add_argument("--no-hiring", action="store_true", help="Skip ATS hiring checks")
    args = parser.parse_args(argv)

    df = load_connections_csv(args.csv_path)
    print(f"Loaded {len(df)} connections.")

    options = AnalysisOptions(
        use_llm=not args.fast and not args.no_llm,
        check_hiring=not args.fast and not args.no_hiring,
        hiring_top_n=None,
    )

    def progress(stage, current, total):
        if stage == "hiring" and (current % 50 == 0 or current == total):
            print(f"  {stage}: {current}/{total}")
        elif stage == "classifying" and current == 0:
            print("Classifying roles…")

    service = build_analysis_service(use_llm=options.use_llm)
    connections_df, companies_df = service.analyze(df, options, progress=progress)

    connections_df.to_csv("connections_report.csv", index=False)
    companies_df.to_csv("companies_report.csv", index=False)
    print(f"Wrote reports — {len(connections_df)} people, {len(companies_df)} companies.")
    print(connections_df["Role Category"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
