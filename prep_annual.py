# prep_annual.py

import pandas as pd
import finance_scrapper as fs
from importlib import reload

# Make sure we use the latest version of the scraper
reload(fs)


def _sort_by_date_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sort statement columns by date (oldest -> newest),
    assuming column labels are date-like strings.
    """
    if df is None or df.empty:
        return df

    try:
        cols_sorted = sorted(df.columns, key=lambda c: pd.to_datetime(c))
        return df[cols_sorted]
    except Exception:
        # If dates fail to parse, just return as-is
        return df


def _build_estimated_current_year_from_quarters(df_q: pd.DataFrame, mode: str) -> tuple[pd.Series, str] | tuple[None, None]:
    """
    Given a quarterly statement DataFrame (rows=line items, cols=dates),
    build an estimated full-year column from the *last 4 quarters*.

    mode:
      - "flow" -> sum last 4 quarters (for IS, CF)
      - "stock" -> take the latest quarter only (for BS)

    Returns:
      (series, col_name) or (None, None) if not enough data.
    """
    if df_q is None or df_q.empty or df_q.shape[1] < 4:
        return None, None

    df_q = _sort_by_date_cols(df_q)
    last4_cols = df_q.columns[-4:]

    # Use the year of the most recent quarter as the "current year"
    latest_date = pd.to_datetime(last4_cols[-1], errors="coerce")
    if pd.isna(latest_date):
        col_name = "CurrentYear_est"
    else:
        col_name = f"{latest_date.year}_est"

    if mode == "flow":
        # Sum last 4 quarters → trailing 12-month (TTM) style full-year estimate
        series = df_q[last4_cols].sum(axis=1)
    elif mode == "stock":
        # Balance sheet is point-in-time → use the latest quarter only
        latest_col = last4_cols[-1]
        series = df_q[latest_col]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    series.name = col_name
    return series, col_name


def get_clean_annual_statements(ticker: str, key: str, annual_years: int = 6, quarterly_limit: int = 12):
    """
    Returns annual Income Statement, Balance Sheet, Cash Flow statement for DCF,
    with an extra *estimated current year* column built from quarterly data.

    Steps:
      1. Pull annual IS/BS/CF from FMP (up to `annual_years`).
      2. Pull quarterly IS/BS/CF from FMP (up to `quarterly_limit` quarters).
      3. Build an estimated current-year column:
         - IS & CF: sum of last 4 quarters (TTM → treated as full year).
         - BS: latest quarter's values (point-in-time).
      4. Append this estimated column to the annual DataFrames
         (unless a column with that name already exists).

    You can then feed these annual DataFrames into your DCF code.
    """
    # ----- 1. Annual statements -----
    IS_a = fs.get_income_statement(ticker=ticker, limit=annual_years, key=key, period="annual")
    BS_a = fs.get_balance_sheet(ticker=ticker, limit=annual_years, key=key, period="annual")
    CF_a = fs.get_cash_flow_statement(ticker=ticker, limit=annual_years, key=key, period="annual")

    IS_a = _sort_by_date_cols(IS_a)
    BS_a = _sort_by_date_cols(BS_a)
    CF_a = _sort_by_date_cols(CF_a)

    # ----- 2. Quarterly statements -----
    IS_q = fs.get_income_statement(ticker=ticker, limit=quarterly_limit, key=key, period="quarter")
    BS_q = fs.get_balance_sheet(ticker=ticker, limit=quarterly_limit, key=key, period="quarter")
    CF_q = fs.get_cash_flow_statement(ticker=ticker, limit=quarterly_limit, key=key, period="quarter")

    IS_q = _sort_by_date_cols(IS_q)
    BS_q = _sort_by_date_cols(BS_q)
    CF_q = _sort_by_date_cols(CF_q)

    # ----- 3. Build estimated current year from last 4 quarters -----
    # Income Statement & Cash Flow → flows, so sum last 4 quarters
    IS_est_series, est_col_name = _build_estimated_current_year_from_quarters(IS_q, mode="flow")
    CF_est_series, _            = _build_estimated_current_year_from_quarters(CF_q, mode="flow")
    # Balance Sheet → stock, so use latest quarter only
    BS_est_series, _            = _build_estimated_current_year_from_quarters(BS_q, mode="stock")

    # ----- 4. Append estimated column if we successfully built it -----
    if IS_est_series is not None:
        if est_col_name not in IS_a.columns:
            IS_a[est_col_name] = IS_est_series

    if CF_est_series is not None:
        if est_col_name not in CF_a.columns:
            CF_a[est_col_name] = CF_est_series

    if BS_est_series is not None:
        if est_col_name not in BS_a.columns:
            BS_a[est_col_name] = BS_est_series

    # Re-sort columns again, to keep chronological order
    IS_a = _sort_by_date_cols(IS_a)
    BS_a = _sort_by_date_cols(BS_a)
    CF_a = _sort_by_date_cols(CF_a)

    return IS_a, BS_a, CF_a