"""
Streamlit UI — thin client over AnalysisService + JobQueue.
Scales to 10k+ connections; concurrent analyses run in background workers.
"""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from analyzer.adapters.csv_loader import load_connections_from_bytes
from analyzer.domain.models import AnalysisOptions, JobState
from analyzer.services.container import build_analysis_service, get_job_queue

st.set_page_config(
    page_title="LinkedIn Connections Analyzer",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; max-width: 1280px; }
      div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _hiring_label(val) -> str:
    if val is True:
        return "Hiring"
    if val is False:
        return "No open roles (ATS)"
    return "Unknown"


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def _company_row(companies_df: pd.DataFrame, company: str) -> pd.Series | None:
    hit = companies_df[companies_df["Company"] == company]
    if hit.empty:
        return None
    return hit.iloc[0]


def _run_job(csv_bytes: bytes, options: AnalysisOptions) -> tuple[pd.DataFrame, pd.DataFrame]:
    queue = get_job_queue()

    def runner(data, opts, on_progress):
        df = load_connections_from_bytes(data)
        service = build_analysis_service(use_llm=opts.use_llm, batch_size=opts.llm_batch_size)
        return service.analyze(df, opts, progress=on_progress)

    job_id = queue.submit(csv_bytes, options, runner)
    progress = st.progress(0.0, text="Queued…")
    status = st.empty()

    while True:
        job = queue.get(job_id)
        if job is None:
            raise RuntimeError("Job disappeared")
        progress.progress(
            max(job.progress.fraction, 0.01),
            text=f"{job.progress.stage} ({job.progress.current}/{job.progress.total})",
        )
        status.info(f"Job `{job_id[:8]}…` — {job.state.value}")
        if job.state == JobState.DONE:
            progress.progress(1.0, text="Done")
            return (
                pd.DataFrame(job.connections_records),
                pd.DataFrame(job.companies_records),
            )
        if job.state == JobState.FAILED:
            raise RuntimeError(job.error or "Analysis failed")
        time.sleep(0.35)


def render_report(connections_df: pd.DataFrame, companies_df: pd.DataFrame):
    csv_companies = set(connections_df.loc[connections_df["Company"] != "", "Company"])
    assert set(companies_df["Company"]) <= csv_companies

    hr_mask = connections_df["Role Category"] == "HR / Talent Acquisition"
    hiring_true = companies_df["Is Hiring (via public ATS)"] == True
    hiring_unknown = companies_df["Is Hiring (via public ATS)"].isna()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Connections", f"{len(connections_df):,}")
    c2.metric("Companies", f"{len(csv_companies):,}")
    c3.metric("HR / TA", f"{int(hr_mask.sum()):,}")
    c4.metric("Confirmed hiring", f"{int(hiring_true.sum()):,}")
    c5.metric("Hiring unknown", f"{int(hiring_unknown.sum()):,}")

    st.caption(
        "All people & companies come from your uploaded CSV. "
        "Role Category is inferred from Position. Hiring uses public ATS only."
    )

    tab_explore, tab_hiring, tab_hr, tab_overview, tab_companies, tab_people = st.tabs(
        [
            "Company explorer",
            "Who is hiring",
            "HR / TA contacts",
            "Overview",
            "All companies",
            "All connections",
        ]
    )

    with tab_explore:
        st.subheader("Pick a company from your CSV")
        left, right = st.columns([1, 2])
        with left:
            sort_mode = st.radio(
                "Sort companies by",
                ["Most connections", "HR/TA first", "Hiring first", "A–Z"],
            )
            cdf = companies_df.copy()
            if sort_mode == "Most connections":
                cdf = cdf.sort_values("Connection Count", ascending=False)
            elif sort_mode == "HR/TA first":
                cdf = cdf.sort_values(
                    ["HR/TA Connections", "Connection Count"], ascending=[False, False]
                )
            elif sort_mode == "Hiring first":
                cdf = cdf.sort_values(
                    ["Is Hiring (via public ATS)", "Connection Count"],
                    ascending=[False, False],
                )
            else:
                cdf = cdf.sort_values("Company")
            filter_q = st.text_input("Filter list", "", key="explore_filter")
            names = cdf["Company"].tolist()
            if filter_q.strip():
                names = [n for n in names if filter_q.strip().lower() in n.lower()]
            if not names:
                st.warning("No companies match.")
                st.stop()
            company = st.selectbox("Company", names, key="explore_company")

        row = _company_row(companies_df, company)
        people = connections_df[connections_df["Company"] == company].copy()
        people_hr = people[people["Role Category"] == "HR / Talent Acquisition"]

        with right:
            st.markdown(f"### {company}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("People you know", len(people))
            m2.metric("HR / TA", len(people_hr))
            m3.metric(
                "Hiring",
                _hiring_label(None if row is None else row["Is Hiring (via public ATS)"]),
            )
            open_roles = None if row is None else row["Open Roles Found"]
            m4.metric("Open roles (ATS)", "—" if open_roles is None or pd.isna(open_roles) else int(open_roles))

            st.markdown("#### Hiring / TA contacts")
            if people_hr.empty:
                st.info("No HR/TA titles here — check other contacts below.")
            else:
                st.dataframe(
                    people_hr[["Full Name", "Position", "URL", "Connected On"]],
                    use_container_width=True,
                    hide_index=True,
                    column_config={"URL": st.column_config.LinkColumn("LinkedIn profile")},
                )

            st.markdown("#### Everyone you know here")
            st.dataframe(
                people[["Full Name", "Position", "Role Category", "URL", "Connected On"]],
                use_container_width=True,
                hide_index=True,
                height=420,
                column_config={"URL": st.column_config.LinkColumn("LinkedIn profile")},
            )

    with tab_hiring:
        confirmed = companies_df[hiring_true].copy()
        if confirmed.empty:
            st.info("No confirmed ATS hiring hits. Run Full mode or check Unknown companies.")
        else:
            pick = st.selectbox(
                "Hiring company",
                confirmed.sort_values("Open Roles Found", ascending=False)["Company"].tolist(),
                key="hiring_pick",
            )
            crow = _company_row(confirmed, pick)
            people = connections_df[connections_df["Company"] == pick]
            hr = people[people["Role Category"] == "HR / Talent Acquisition"]
            st.write(
                f"**{pick}** — {int(crow['Open Roles Found'])} roles via `{crow['ATS Source']}` · "
                f"{int(crow['Connection Count'])} connections · {int(crow['HR/TA Connections'])} HR/TA"
            )
            a, b = st.columns(2)
            with a:
                st.markdown("**HR/TA to message**")
                st.dataframe(
                    hr[["Full Name", "Position", "URL"]],
                    use_container_width=True,
                    hide_index=True,
                    column_config={"URL": st.column_config.LinkColumn("Profile")},
                )
            with b:
                st.markdown("**Other warm contacts**")
                others = people[people["Role Category"] != "HR / Talent Acquisition"]
                st.dataframe(
                    others[["Full Name", "Position", "Role Category", "URL"]],
                    use_container_width=True,
                    hide_index=True,
                    height=320,
                    column_config={"URL": st.column_config.LinkColumn("Profile")},
                )
            st.dataframe(
                confirmed[
                    [
                        "Company",
                        "Open Roles Found",
                        "ATS Source",
                        "Connection Count",
                        "HR/TA Connections",
                        "HR/TA Names",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("Unknown hiring status (still from your CSV)"):
            unknown = companies_df[hiring_unknown].sort_values("Connection Count", ascending=False)
            st.dataframe(
                unknown[["Company", "Connection Count", "HR/TA Connections", "HR/TA Names"]],
                use_container_width=True,
                hide_index=True,
                height=360,
            )

    with tab_hr:
        hr_df = connections_df[hr_mask][
            ["Full Name", "Company", "Position", "URL", "Connected On"]
        ].sort_values(["Company", "Full Name"])
        st.caption(f"{len(hr_df)} HR/TA rows — verbatim from Connections.csv")
        st.dataframe(
            hr_df,
            use_container_width=True,
            hide_index=True,
            height=480,
            column_config={"URL": st.column_config.LinkColumn("LinkedIn profile")},
        )
        st.download_button(
            "Download HR/TA list",
            data=_df_to_csv_bytes(hr_df),
            file_name="hr_ta_connections.csv",
            mime="text/csv",
        )

    with tab_overview:
        left, right = st.columns(2)
        with left:
            role_counts = (
                connections_df["Role Category"].value_counts().rename_axis("Role").reset_index(name="Count")
            )
            st.bar_chart(role_counts.set_index("Role"))
            st.dataframe(role_counts, use_container_width=True, hide_index=True)
        with right:
            top_n = st.slider("Chart top N", 5, 50, 15, key="top_n")
            top = (
                connections_df[connections_df["Company"] != ""]
                .groupby("Company")
                .size()
                .sort_values(ascending=False)
                .head(top_n)
                .rename("Connections")
            )
            st.bar_chart(top)

    with tab_companies:
        q = st.text_input("Filter company", "", key="company_filter")
        view = companies_df.copy()
        view["Hiring status"] = view["Is Hiring (via public ATS)"].map(_hiring_label)
        if q.strip():
            view = view[view["Company"].str.contains(q.strip(), case=False, na=False)]
        st.dataframe(view, use_container_width=True, hide_index=True, height=480)
        st.download_button(
            "Download companies_report.csv",
            data=_df_to_csv_bytes(companies_df),
            file_name="companies_report.csv",
            mime="text/csv",
        )

    with tab_people:
        search = st.text_input("Search name / company / title", "")
        people = connections_df
        if search.strip():
            s = search.strip().lower()
            people = people[
                people["Full Name"].str.lower().str.contains(s, na=False)
                | people["Company"].str.lower().str.contains(s, na=False)
                | people["Position"].str.lower().str.contains(s, na=False)
            ]
        st.dataframe(
            people[["Full Name", "Company", "Position", "Role Category", "URL", "Connected On"]],
            use_container_width=True,
            hide_index=True,
            height=480,
            column_config={"URL": st.column_config.LinkColumn("LinkedIn profile")},
        )
        st.download_button(
            "Download connections_report.csv",
            data=_df_to_csv_bytes(connections_df),
            file_name="connections_report.csv",
            mime="text/csv",
        )


def main():
    st.title("LinkedIn Connections Analyzer")
    st.write(
        "SOLID service architecture · job queue · handles 10k+ connections. "
        "Reports are grounded only in your CSV."
    )

    with st.sidebar:
        st.header("Analysis options")
        mode = st.radio(
            "Mode",
            ["⚡ Fast (roles only)", "🎯 Full (roles + ATS, all companies)"],
            index=0,
        )
        fast = mode.startswith("⚡")
        use_llm = st.toggle("Vertex AI title classification", value=not fast)
        check_hiring = st.toggle("ATS hiring for ALL companies", value=not fast)
        st.caption("Architecture: analyzer/services + adapters · SQLite cache · 4 worker jobs")
        use_local = st.checkbox("Use local Connections.csv", value=False)

    uploaded = st.file_uploader("Upload Connections.csv", type=["csv"])
    file_bytes = None
    label = ""
    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        label = uploaded.name
    elif use_local:
        try:
            file_bytes = open("Connections.csv", "rb").read()
            label = "Connections.csv (local)"
        except FileNotFoundError:
            st.error("Local Connections.csv not found")

    if file_bytes is None:
        st.info("Upload your LinkedIn Connections.csv export to begin.")
        st.stop()

    st.success(f"Loaded **{label}** ({len(file_bytes):,} bytes)")

    if st.button("Run analysis", type="primary"):
        try:
            options = AnalysisOptions(
                use_llm=use_llm,
                check_hiring=check_hiring,
                hiring_top_n=None,
                ats_workers=32,
            )
            connections_df, companies_df = _run_job(file_bytes, options)
            st.session_state["connections_df"] = connections_df
            st.session_state["companies_df"] = companies_df
            st.success(
                f"Done — {len(connections_df):,} people, "
                f"{companies_df['Company'].nunique():,} companies (all from CSV)."
            )
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.exception(e)

    if "connections_df" in st.session_state and "companies_df" in st.session_state:
        render_report(st.session_state["connections_df"], st.session_state["companies_df"])


if __name__ == "__main__":
    main()
