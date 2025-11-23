#!/usr/bin/env python3
"""
Utility functions to pull data from Financial Modeling Prep (FMP)
and feed your DCF model.

Designed for the new `stable` endpoints and to match the old
row/column layout your DCF notebook expects:

- Rows = line items (netIncome, totalDebt, etc.)
- Columns = reporting dates (filingDate / date)
"""

import requests
import pandas as pd

BASE_URL = "https://financialmodelingprep.com/stable"


# ---------- Internal helper ----------

def _get_json(url: str, params: dict, context: str = ""):
    """
    Wrapper around requests.get with:
    - timeout
    - HTTP error raising
    - FMP-style error-message detection
    """
    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        data = r.json()

        # FMP often returns {"Error Message": "..."} on failure
        if isinstance(data, dict) and any(str(k).lower().startswith("error") for k in data.keys()):
            raise ValueError(f"FMP API error in {context}: {data}")

        return data

    except Exception as e:
        print(f"Error in {context}: {e}")
        return None


def _to_statement_df(data):
    """
    Convert FMP list-of-dicts financial statement into:
        rows = fields, columns = reporting dates

    This keeps compatibility with:
        IS.loc['netIncome'][0:4]
        BS.loc['totalDebt'][0]
        CF.loc['capitalExpenditure'][0:4]
    """
    if not data:
        return None

    # list[dict] -> DataFrame with keys as rows
    df = pd.DataFrame(data).transpose()

    # Choose a row to use as column headers
    for candidate in ("filingDate", "fillingDate", "date"):
        if candidate in df.index:
            df.columns = df.loc[candidate]
            break

    return df


# ---------- Income Statement ----------

def get_income_statement(ticker, limit, key, period="annual"):
    """
    Get standardized income statement from the stable API.

    Endpoint:
        https://financialmodelingprep.com/stable/income-statement
    Docs: Income Statement API (stable) 
    """
    url = f"{BASE_URL}/income-statement"
    params = {
        "symbol": ticker,
        "limit": limit,
        "period": period,   # "annual" or "quarter"
        "apikey": key,
    }

    data = _get_json(url, params, context="get_income_statement")
    return _to_statement_df(data)


# ---------- Balance Sheet ----------

def get_balance_sheet(ticker, limit, key, period="annual"):
    """
    Get standardized balance sheet from the stable API.

    Endpoint:
        https://financialmodelingprep.com/stable/balance-sheet-statement
    Docs: Balance Sheet Statement API (stable) 
    """
    url = f"{BASE_URL}/balance-sheet-statement"
    params = {
        "symbol": ticker,
        "limit": limit,
        "period": period,
        "apikey": key,
    }

    data = _get_json(url, params, context="get_balance_sheet")
    return _to_statement_df(data)


# ---------- Cash Flow Statement ----------

def get_cash_flow_statement(ticker, limit, key, period="annual"):
    """
    Get standardized cash flow statement from the stable API.

    Endpoint:
        https://financialmodelingprep.com/stable/cash-flow-statement
    Docs: Cash Flow Statement API (stable) 
    """
    url = f"{BASE_URL}/cash-flow-statement"
    params = {
        "symbol": ticker,
        "limit": limit,
        "period": period,
        "apikey": key,
    }

    data = _get_json(url, params, context="get_cash_flow_statement")
    return _to_statement_df(data)


# ---------- Market Cap ----------

def get_market_capital(ticker, key):
    """
    Get *current* market cap for a symbol.

    Endpoint:
        https://financialmodelingprep.com/stable/market-capitalization
    Docs: Company Market Cap API (stable) 
    """
    url = f"{BASE_URL}/market-capitalization"
    params = {
        "symbol": ticker,
        "apikey": key,
        "limit": 1,      # most recent
    }

    data = _get_json(url, params, context="get_market_capital")
    if not data:
        return None

    # stable market-cap returns a list of {symbol, date, marketCap, ...}
    try:
        return data[0]["marketCap"]
    except (KeyError, IndexError, TypeError) as e:
        print("Unexpected market-cap JSON structure:", e)
        return None


# ---------- Quote ----------

def get_quote(ticker, key):
    """
    Get real-time quote for the symbol.

    Endpoint:
        https://financialmodelingprep.com/stable/quote
    Docs: Stock Quote API (stable) 
    """
    url = f"{BASE_URL}/quote"
    params = {
        "symbol": ticker,
        "apikey": key,
    }

    data = _get_json(url, params, context="get_quote")
    if not data:
        return None

    # stable quote returns a list of one dict
    df = pd.DataFrame(data).transpose()
    return df


# ---------- Full financial statement (legacy) ----------

def get_full_financial_statement_as_reported(ticker, key, period="annual"):
    """
    LEGACY PLACEHOLDER.

    The old code used:
        /api/v3/financial-statement-full-as-reported/
    which is now a *legacy* endpoint and only works for old
    subscriptions (pre–Aug 31, 2025).

    You're on a Starter plan, so that endpoint will always
    return the "Legacy Endpoint" error.

    For your DCF you don't actually *need* this anymore:
    - Depreciation & amortization is available directly from
      the standardized income statement and cash flow APIs
      as 'depreciationAndAmortization'. 

    To avoid confusion, this function just raises an error
    if called.
    """
    raise NotImplementedError(
        "get_full_financial_statement_as_reported relies on a "
        "deprecated legacy endpoint and is not available on "
        "current FMP plans. Use get_income_statement / "
        "get_cash_flow_statement instead."
    )


# ---------- Industry multiples (Damodaran) ----------

def get_industry_multiples():
    """
    Scrape Damodaran's EV/EBITDA & EV/EBIT table and return a
    DataFrame indexed by industry, with flattened column names.
    """
    URL = "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/vebitda.html"

    # This table has TWO header rows → use header=[0,1]
    df = pd.read_html(URL, header=[0, 1])[0]

    # Flatten the MultiIndex columns into single strings like:
    # "Only positive EBITDA firms EV/EBIT", "All firms EV/EBIT", etc.
    flat_cols = []
    for top, bottom in df.columns:
        pieces = []
        if isinstance(top, str) and top.strip() not in ("", "nan"):
            pieces.append(top.strip())
        if isinstance(bottom, str) and bottom.strip() not in ("", "nan"):
            pieces.append(bottom.strip())
        flat_cols.append(" ".join(pieces))

    df.columns = flat_cols

    # Find the industry-name column (it usually contains 'Industry' in the name)
    industry_col = None
    for c in df.columns:
        if "Industry" in c:
            industry_col = c
            break

    if industry_col is None:
        raise ValueError(f"Could not find an Industry column. Got: {df.columns}")

    df = df.rename(columns={industry_col: "Industry"})
    df = df.set_index("Industry")

    return df




