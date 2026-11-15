#!/usr/bin/env python3
"""Diagnostic script: inspect skillscope.db schema and verify label-column detection.

Run this BEFORE run_baseline() to confirm you actually have 217 label columns,
not 142, and to see exactly which columns are being classified as metadata
vs. labels.

Usage:
    python inspect_labels.py skillscope.db
    python inspect_labels.py skillscope.db --table nlbse_tool_competition_data_by_issue
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

COMPETITION_TABLE = "nlbse_tool_competition_data_by_issue"

COMPETITION_METADATA_COLUMNS = [
    "Repo Name",
    "PR #",
    "issue text",
    "issue description",
    "created_at",
    "closed_at",
    "userlogin",
    "author_name",
    "most_recent_commit",
]

ART_METADATA_COLUMNS = [
    "PR #",
    "Pull Request",
    "issue text",
    "issue description",
    "created_at",
    "closed_at",
    "userlogin",
    "author_name",
    "most_recent_commit",
    "filename",
    "file_commit",
    "api",
    "function_name",
    "api_domain",
    "subdomain",
]


def list_tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    ).fetchall()
    return sorted(r[0] for r in rows)


def load_table(conn: sqlite3.Connection, table: str) -> pd.DataFrame:
    escaped = table.replace('"', '""')
    return pd.read_sql_query(f'SELECT * FROM "{escaped}"', conn)


def find_label_columns_diagnostic(
    columns: list[str], label_start_column: str | None
) -> tuple[list[str], str]:
    """Same logic as the original find_label_columns(), but returns HOW it matched."""
    if label_start_column is not None:
        if label_start_column not in columns:
            raise ValueError(f"Label-start column {label_start_column!r} not found")
        return columns[columns.index(label_start_column):], "explicit --label-start-column"

    for name, metadata in [
        ("COMPETITION_METADATA_COLUMNS", COMPETITION_METADATA_COLUMNS),
        ("ART_METADATA_COLUMNS", ART_METADATA_COLUMNS),
    ]:
        if columns[: len(metadata)] == metadata:
            return columns[len(metadata):], f"matched {name} exactly"

    return [], "NO MATCH — schema does not match either known metadata prefix"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect skillscope.db schema and label columns")
    parser.add_argument("dataset", type=Path, help="Path to skillscope.db (SQLite)")
    parser.add_argument("--table", default=None, help="Table name (default: auto-detect / competition table)")
    parser.add_argument("--label-start-column", default=None, help="Force label-start column")
    args = parser.parse_args()

    if not args.dataset.is_file():
        parser.error(f"File not found: {args.dataset}")

    with sqlite3.connect(args.dataset) as conn:
        tables = list_tables(conn)
        print("=" * 70)
        print(f"Tables found in {args.dataset.name}:")
        for t in tables:
            print(f"  - {t}")
        print("=" * 70)

        table = args.table or (COMPETITION_TABLE if COMPETITION_TABLE in tables else tables[0])
        if table not in tables:
            raise SystemExit(f"Table {table!r} not found. Available: {tables}")

        print(f"\nInspecting table: {table!r}\n")
        data = load_table(conn, table)

    columns = list(data.columns)
    print(f"Total columns in table: {len(columns)}")
    print(f"Total rows in table:    {len(data)}\n")

    print("First 15 columns (should be metadata/text):")
    for c in columns[:15]:
        print(f"  {c!r}")
    print("\nLast 15 columns (should be labels):")
    for c in columns[-15:]:
        print(f"  {c!r}")

    print("\n" + "=" * 70)
    print("Checking metadata-prefix match...")
    print("=" * 70)
    label_columns, method = find_label_columns_diagnostic(columns, args.label_start_column)
    print(f"Detection method: {method}")
    print(f"Detected {len(label_columns)} label columns")
    if label_columns:
        print(f"First 5: {label_columns[:5]}")
        print(f"Last 5:  {label_columns[-5:]}")

    # --- Sanity checks specific to your 142 vs 217 discrepancy ---
    print("\n" + "=" * 70)
    print("Sanity checks")
    print("=" * 70)

    if len(label_columns) not in (0, 217):
        print(f"⚠️  WARNING: expected 217 label columns, detected {len(label_columns)}.")
        print("   Possible causes to check below.")

    # 1. Did any expected metadata columns get miscounted as labels (or vice versa)?
    for name, metadata in [
        ("COMPETITION_METADATA_COLUMNS", COMPETITION_METADATA_COLUMNS),
        ("ART_METADATA_COLUMNS", ART_METADATA_COLUMNS),
    ]:
        prefix_actual = columns[: len(metadata)]
        if prefix_actual != metadata:
            print(f"\n--- Mismatch against {name} ---")
            for i, (expected, actual) in enumerate(zip(metadata, prefix_actual)):
                marker = "OK " if expected == actual else "!! "
                print(f"  [{i}] {marker}expected={expected!r:35} actual={actual!r}")
            if len(prefix_actual) < len(metadata):
                print(f"  Table has fewer columns ({len(columns)}) than the metadata prefix length ({len(metadata)})")

    # 2. If we did detect label columns, check how many are entirely zero (all-empty labels)
    if label_columns:
        print(f"\nChecking for entirely-empty (all-zero) label columns among the {len(label_columns)} detected...")
        label_df = data[label_columns]
        # Coerce to numeric where possible; non-numeric columns will show as NaN sum
        numeric_label_df = label_df.apply(pd.to_numeric, errors="coerce")
        nonzero_counts = (numeric_label_df.fillna(0) > 0).sum(axis=0)
        empty_labels = nonzero_counts[nonzero_counts == 0]
        print(f"  Labels with ZERO positive examples in this table: {len(empty_labels)}")
        if len(empty_labels) > 0:
            print(f"  Example empty labels: {list(empty_labels.index[:10])}")
        print(f"  Labels with at least 1 positive example: {len(label_columns) - len(empty_labels)}")

        # 3. Duplicate column name check (common cause of "missing" columns after dedup)
        dupes = data.columns[data.columns.duplicated()].tolist()
        if dupes:
            print(f"\n⚠️  Duplicate column names detected (pandas silently drops/renames these): {dupes}")
        else:
            print("\nNo duplicate column names detected.")

    print("\n" + "=" * 70)
    print("Done. Compare 'Detected N label columns' above against the")
    print("expected 217 from the SkillScope/NLBSE 2027 taxonomy (31 domains")
    print("+ 186 subdomains). If N != 217, check the mismatch/duplicate")
    print("sections above to find the exact cause.")
    print("=" * 70)


if __name__ == "__main__":
    main()