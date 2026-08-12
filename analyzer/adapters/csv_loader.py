"""Load LinkedIn Connections.csv — only source of people/companies (no invention)."""

from __future__ import annotations

import re
from io import StringIO

import pandas as pd


def _find_header_index(lines: list[str]) -> int:
    for i, line in enumerate(lines):
        if line.strip().startswith("First Name"):
            return i
    raise ValueError(
        "Could not find header row starting with 'First Name'. "
        "Make sure this is a raw LinkedIn Connections.csv export."
    )


def normalize_company_name(name: str) -> str:
    name = name.strip()
    return re.sub(r"\s+", " ", name)


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    for col in ["First Name", "Last Name", "Company", "Position", "URL", "Connected On"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip()
    df["Company"] = df["Company"].map(normalize_company_name)
    df["Full Name"] = (df["First Name"] + " " + df["Last Name"]).str.strip()
    return df[df["Full Name"] != ""].reset_index(drop=True)


def load_connections_from_bytes(data: bytes) -> pd.DataFrame:
    text = data.decode("utf-8-sig", errors="replace")
    lines = text.splitlines(keepends=True)
    header_idx = _find_header_index(lines)
    body = "".join(lines[header_idx:])
    return _finalize(pd.read_csv(StringIO(body)))


def load_connections_csv(path: str) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        lines = f.readlines()
    header_idx = _find_header_index(lines)
    return _finalize(pd.read_csv(path, skiprows=header_idx))
