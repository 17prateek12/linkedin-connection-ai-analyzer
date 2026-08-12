"""Analysis use-case — depends on ports, not concrete ATS/LLM implementations."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from analyzer.domain.constants import HR_ROLE
from analyzer.domain.models import AnalysisOptions, HiringStatus


ProgressCb = Callable[[str, int, int], None]


class AnalysisService:
    def __init__(self, classifier, hiring_checker):
        self._classifier = classifier
        self._hiring = hiring_checker

    def analyze(
        self,
        connections: pd.DataFrame,
        options: AnalysisOptions,
        progress: ProgressCb | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        def report(stage: str, current: int = 0, total: int = 0):
            if progress:
                progress(stage, current, total)

        df = connections.copy()
        # Grounding: only rows from CSV; never invent companies
        unique_titles = sorted({p for p in df["Position"].tolist() if p})
        report("classifying", 0, max(len(unique_titles), 1))
        role_map = self._classifier.classify(unique_titles)
        df["Role Category"] = [
            role_map.get(p, "Other") if p else "Unknown" for p in df["Position"].tolist()
        ]
        report("classifying", len(unique_titles), max(len(unique_titles), 1))

        report("aggregating", 0, 1)
        companies_df = self._aggregate(df)
        report("aggregating", 1, 1)

        if options.check_hiring and not companies_df.empty:
            ranked = companies_df["Company"].tolist()
            if options.hiring_top_n and options.hiring_top_n > 0:
                to_check = ranked[: options.hiring_top_n]
            else:
                to_check = ranked
            hiring_map = self._hiring.check_many(
                to_check,
                workers=options.ats_workers,
                progress_callback=progress,
            )
            companies_df = self._merge_hiring(companies_df, hiring_map)

        if not companies_df.empty:
            companies_df = companies_df.sort_values(
                by=["Is Hiring (via public ATS)", "Connection Count"],
                ascending=[False, False],
            )
            csv_companies = set(df.loc[df["Company"] != "", "Company"])
            assert set(companies_df["Company"]) <= csv_companies

        report("done", 1, 1)
        return df, companies_df

    def _aggregate(self, df: pd.DataFrame) -> pd.DataFrame:
        with_company = df[df["Company"] != ""]
        if with_company.empty:
            return pd.DataFrame(
                columns=[
                    "Company",
                    "Connection Count",
                    "HR/TA Connections",
                    "HR/TA Names",
                    "Sample Contacts",
                    "Is Hiring (via public ATS)",
                    "Open Roles Found",
                    "ATS Source",
                ]
            )

        grouped = with_company.groupby("Company", sort=False)
        conn_counts = grouped.size().rename("Connection Count")
        hr_counts = (
            with_company.assign(_hr=with_company["Role Category"] == HR_ROLE)
            .groupby("Company")["_hr"]
            .sum()
            .astype(int)
            .rename("HR/TA Connections")
        )
        sample_contacts = grouped["Full Name"].apply(
            lambda s: "; ".join(s.head(3).tolist())
        ).rename("Sample Contacts")
        hr_people = with_company[with_company["Role Category"] == HR_ROLE]
        hr_names = (
            hr_people.groupby("Company")["Full Name"]
            .apply(lambda s: "; ".join(s.head(5).tolist()))
            .rename("HR/TA Names")
        )
        out = (
            pd.concat([conn_counts, hr_counts, sample_contacts, hr_names], axis=1)
            .reset_index()
            .fillna({"HR/TA Connections": 0, "HR/TA Names": "", "Sample Contacts": ""})
            .sort_values("Connection Count", ascending=False)
        )
        out["HR/TA Connections"] = out["HR/TA Connections"].astype(int)
        out["Is Hiring (via public ATS)"] = None
        out["Open Roles Found"] = None
        out["ATS Source"] = None
        return out[
            [
                "Company",
                "Connection Count",
                "HR/TA Connections",
                "HR/TA Names",
                "Sample Contacts",
                "Is Hiring (via public ATS)",
                "Open Roles Found",
                "ATS Source",
            ]
        ]

    @staticmethod
    def _merge_hiring(
        companies_df: pd.DataFrame, hiring_map: dict[str, HiringStatus]
    ) -> pd.DataFrame:
        hire_df = pd.DataFrame(
            [
                {
                    "Company": c,
                    "_is_hiring": h.is_hiring,
                    "_open_roles": h.open_roles,
                    "_source": h.source,
                }
                for c, h in hiring_map.items()
            ]
        )
        if hire_df.empty:
            return companies_df
        base = companies_df.drop(
            columns=["Is Hiring (via public ATS)", "Open Roles Found", "ATS Source"],
            errors="ignore",
        )
        merged = base.merge(hire_df, on="Company", how="left")
        merged = merged.rename(
            columns={
                "_is_hiring": "Is Hiring (via public ATS)",
                "_open_roles": "Open Roles Found",
                "_source": "ATS Source",
            }
        )
        return merged
