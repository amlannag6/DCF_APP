#!/usr/bin/env python3
import streamlit as st
import pandas as pd
import numpy as np
import requests
import finance_scrapper as fs
import matplotlib.pyplot as plt

# ---------- Page config & small styling ----------
st.set_page_config(
    page_title="DCF Valuation (Annual FCFF to Firm)",
    layout="wide",
)

st.markdown(
    """
    <style>
        /* Make tables a bit more compact and clean */
        .dataframe td, .dataframe th {
            padding: 6px 8px;
            font-size: 0.9rem;
        }
        /* Center the run button */
        .run-button > button {
            width: 100%;
            font-size: 1.05rem;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Helpers ----------

def get_current_price_from_quote(quote_df: pd.DataFrame) -> float:
    """
    Handle both shapes:
    - 'price' as index (your current get_quote with .transpose())
    - 'price' as column (if you ever change get_quote in future)
    """
    if 'price' in quote_df.index:
        return float(quote_df.loc['price'].iloc[0])
    elif 'price' in quote_df.columns:
        return float(quote_df['price'].iloc[0])
    else:
        raise KeyError(
            f"'price' not found in quote DataFrame. "
            f"Index = {quote_df.index}, Columns = {quote_df.columns}"
        )


def read_api_key_streamlit(api_key_input: str) -> str:
    """
    If user typed an API key, use that.
    Otherwise, try to load from key.txt.
    """
    if api_key_input.strip():
        return api_key_input.strip()

    try:
        key = pd.read_csv("key.txt", header=None)[0][0]
        st.info("Loaded API key from key.txt")
        return key
    except Exception as e:
        st.error("Could not read API key. Enter it in the text box or create key.txt")
        raise e


def normalize_statement(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    if "date" in df.index:
        df.columns = df.loc["date"]

    # drop obvious meta rows if present
    for meta_row in ["fillingDate", "filingDate", "date"]:
        if meta_row in df.index:
            df = df.drop(index=meta_row)

    # sort columns by date (oldest → newest)
    try:
        df = df[sorted(df.columns, key=pd.to_datetime)]
    except Exception:
        df = df[sorted(df.columns)]
    return df


def safe_get(df, row, col, default=0.0):
    try:
        return float(df.loc[row, col])
    except Exception:
        return float(default)


# ---------- Industry mapping ----------

@st.cache_data
def get_fmp_industry(ticker: str, key: str):
    """
    Get FMP 'industry' field from the profile endpoint.
    If key is empty, skip API call.
    """
    if not key:
        return None

    url = f"https://financialmodelingprep.com/api/v3/profile/{ticker}?apikey={key}"
    try:
        r = requests.get(url)
        data = r.json()
        if isinstance(data, list) and data:
            industry = data[0].get("industry")
            return industry
    except Exception:
        pass
    return None


def map_fmp_industry_to_damodaran(fmp_industry: str, im_index: pd.Index):
    """
    Very simple mapping from FMP industry string to Damodaran IM index row.
    Tries keyword contains; if no match, returns None.
    """
    if not fmp_industry:
        return None

    fmp_lower = fmp_industry.lower()

    # simple keyword mapping
    keywords = [
        ("personal", "Personal Products"),
        ("household", "Household Products"),
        ("household & personal products", "Personal Products"),
        ("consumer packaged goods", "Personal Products"),
        ("pharmaceutical", "Pharmaceuticals (General)"),
        ("biotechnology", "Biotechnology"),
        ("health care", "Health Care"),
        ("healthcare", "Health Care"),
        ("food", "Food Processing"),
        ("restaurant", "Restaurant/Dining"),
        ("retail", "Retail (General)"),
        ("bank", "Banks (Regional)"),
    ]

    candidate = None
    for kw, dam_name in keywords:
        if kw in fmp_lower:
            candidate = dam_name
            break

    if candidate:
        for idx in im_index:
            if candidate.lower() in str(idx).lower():
                return idx

    # fallback: try any overlapping word
    for idx in im_index:
        if any(word in str(idx).lower() for word in fmp_lower.split()):
            return idx

    return None


@st.cache_data
def load_industry_multiples():
    return fs.get_industry_multiples()


def choose_industry_streamlit(IM: pd.DataFrame, ticker: str, key: str) -> str:
    """
    Infer a Damodaran industry row and let user confirm/override via selectbox.
    This is always available on the main page now.
    """
    if ticker:
        fmp_ind = get_fmp_industry(ticker, key)
    else:
        fmp_ind = None

    if ticker and fmp_ind:
        st.write(f"FMP industry for **{ticker}**: `{fmp_ind}`")
    elif ticker:
        st.warning(
            f"Could not retrieve FMP industry for {ticker} from profile endpoint "
            f"(or no API key yet). You can still pick an industry below."
        )

    guessed = map_fmp_industry_to_damodaran(fmp_ind or "", IM.index)

    industries = list(IM.index)
    default_idx = 0
    if guessed and guessed in industries:
        default_idx = industries.index(guessed)

    industry_name = st.selectbox(
        "Choose Damodaran industry row",
        industries,
        index=default_idx,
        help="This will be used to pick EV/EBIT multiples if Gordon model fails.",
    )
    return industry_name


# ---------- Core DCF calculation ----------

def compute_dcf(
    ticker: str,
    key: str,
    tax_rate: float,
    risk_free: float,
    erp: float,
    beta: float,
    default_spread: float,
    stable_beta: float,
    stable_growth: float,
    forecast_years: int,
    industry_name: str,
    IM: pd.DataFrame,
):
    # Fetch & normalize statements
    IS_raw = fs.get_income_statement(
        ticker=ticker, limit=6, key=key, period="annual"
    )
    BS_raw = fs.get_balance_sheet(
        ticker=ticker, limit=6, key=key, period="annual"
    )
    CF_raw = fs.get_cash_flow_statement(
        ticker=ticker, limit=6, key=key, period="annual"
    )

    IS = normalize_statement(IS_raw)
    BS = normalize_statement(BS_raw)
    CF = normalize_statement(CF_raw)

    if IS is None or IS.empty or BS is None or BS.empty or CF is None or CF.empty:
        raise RuntimeError("One of the financial statements is empty or missing.")

    # Column years
    IS_years = list(IS.columns)
    BS_years = list(BS.columns)
    CF_years = list(CF.columns)

    IS_current = IS_years[-1]
    IS_prev = IS_years[-2]
    BS_current = BS_years[-1]
    BS_prev = BS_years[-2]
    CF_current = CF_years[-1]

    # EBIT = NI + Interest + Taxes
    EBIT = (
        safe_get(IS, "netIncome", IS_current, 0.0)
        + safe_get(IS, "interestExpense", IS_current, 0.0)
        + safe_get(IS, "incomeTaxExpense", IS_current, 0.0)
    )

    depr = safe_get(CF, "depreciationAndAmortization", CF_current, 0.0)
    capex_raw = safe_get(CF, "capitalExpenditure", CF_current, 0.0)
    capex = -capex_raw if capex_raw < 0 else capex_raw
    delta_wc = safe_get(CF, "changeInWorkingCapital", CF_current, 0.0)

    ATOI = EBIT * (1.0 - tax_rate)

    # Reinvestment rate & ROC
    if ATOI == 0:
        reinvestment_rate = 0.0
    else:
        reinvestment_rate = (capex - depr + delta_wc) / ATOI

    capital_invested = (
        safe_get(BS, "totalStockholdersEquity", BS_prev, 0.0)
        + safe_get(BS, "totalDebt", BS_prev, 0.0)
        - safe_get(BS, "cashAndCashEquivalents", BS_prev, 0.0)
    )

    if capital_invested == 0:
        ROC = 0.0
    else:
        ROC = ATOI / capital_invested

    expected_growth = reinvestment_rate * ROC

    # Cost of capital
    COE = risk_free + beta * erp
    pre_tax_COD = risk_free + default_spread
    COD = pre_tax_COD * (1.0 - tax_rate)

    market_cap = fs.get_market_capital(ticker, key)
    total_debt = safe_get(BS, "totalDebt", BS_current, 0.0)

    if (market_cap + total_debt) != 0:
        equity_weight = market_cap / (market_cap + total_debt)
        debt_weight = total_debt / (market_cap + total_debt)
    else:
        equity_weight = 0.0
        debt_weight = 0.0

    WACC = equity_weight * COE + debt_weight * COD

    # Stable WACC
    stable_COE = risk_free + stable_beta * erp
    stable_COD = COD
    stable_WACC = equity_weight * stable_COE + debt_weight * stable_COD

    # Forecast FCFF for forecast_years
    years = forecast_years + 1  # include current year
    ATOI_growth = [ATOI]
    reinvestment_income = [None]
    FCFF_forecast = [None]

    for y in range(1, years):
        ATOI_y = ATOI * (1.0 + expected_growth) ** y
        reinvest_y = reinvestment_rate * ATOI_y
        FCFF_y = ATOI_y - reinvest_y

        ATOI_growth.append(ATOI_y)
        reinvestment_income.append(reinvest_y)
        FCFF_forecast.append(FCFF_y)

    # Terminal value: prefer Gordon if stable_growth < stable_WACC
    FCFF_N = FCFF_forecast[-1]
    FCFF_N_plus_1 = FCFF_N * (1.0 + stable_growth)

    if stable_growth < stable_WACC and stable_WACC > 0:
        TV = FCFF_N_plus_1 / (stable_WACC - stable_growth)
        terminal_method = "Gordon"
    else:
        # Fall back to EV/EBIT multiple
        ev_ebit_cols = [c for c in IM.columns if "EV/EBIT" in str(c)]
        if not ev_ebit_cols:
            raise RuntimeError("No EV/EBIT column found in industry multiples.")

        preferred = [c for c in ev_ebit_cols if "All" in str(c)]
        col = preferred[0] if preferred else ev_ebit_cols[0]

        multiple = float(IM.loc[industry_name, col])

        EBIT_N = ATOI_growth[-1] / (1.0 - tax_rate)
        TV = multiple * EBIT_N
        terminal_method = f"EV/EBIT ({col})"

    Terminal_Value = TV / (1.0 + stable_WACC) ** forecast_years

    # PV of forecast FCFF
    PV_FCFF = 0.0
    for t in range(1, years):
        PV_FCFF += FCFF_forecast[t] / (1.0 + stable_WACC) ** t

    Value_Operating_Assets = PV_FCFF + Terminal_Value

    cash_current = safe_get(BS, "cashAndCashEquivalents", BS_current, 0.0)
    Value_Of_Firm = Value_Operating_Assets + cash_current
    Value_Of_Equity = Value_Of_Firm - total_debt

    quote_df = fs.get_quote(ticker, key)
    current_price = get_current_price_from_quote(quote_df)
    num_shares = market_cap / current_price if current_price != 0 else 0.0
    intrinsic_value_per_share = (
        Value_Of_Equity / num_shares if num_shares != 0 else 0.0
    )

    return {
        "IS": IS,
        "BS": BS,
        "CF": CF,
        "EBIT": EBIT,
        "ATOI": ATOI,
        "capex": capex,
        "depr": depr,
        "delta_wc": delta_wc,
        "FCFF_current": FCFF_forecast[1],
        "reinvestment_rate": reinvestment_rate,
        "ROC": ROC,
        "expected_growth": expected_growth,
        "COE": COE,
        "COD": COD,
        "WACC": WACC,
        "stable_WACC": stable_WACC,
        "market_cap": market_cap,
        "total_debt": total_debt,
        "cash_current": cash_current,
        "Value_Operating_Assets": Value_Operating_Assets,
        "Terminal_Value": Terminal_Value,
        "terminal_method": terminal_method,
        "Value_Of_Firm": Value_Of_Firm,
        "Value_Of_Equity": Value_Of_Equity,
        "current_price": current_price,
        "num_shares": num_shares,
        "intrinsic_value_per_share": intrinsic_value_per_share,
        "forecast_years": forecast_years,
    }


# ---------- Sensitivity analysis ----------

def run_dcf_sensitivity(
    IS,
    BS,
    CF,
    tax_rate,
    risk_free,
    erp,
    default_spread,
    stable_beta,
    market_cap,
    current_price,
    beta,
    stable_growth,
    forecast_years,
):
    IS_sorted = IS[sorted(IS.columns, key=pd.to_datetime)]
    BS_sorted = BS[sorted(BS.columns, key=pd.to_datetime)]
    CF_sorted = CF[sorted(CF.columns, key=pd.to_datetime)]

    IS_years = list(IS_sorted.columns)
    BS_years = list(BS_sorted.columns)
    CF_years = list(CF_sorted.columns)

    IS_current = IS_years[-1]
    IS_prev = IS_years[-2]
    BS_current = BS_years[-1]
    BS_prev = BS_years[-2]
    CF_current = CF_years[-1]

    EBIT = (
        safe_get(IS_sorted, "netIncome", IS_current, 0.0)
        + safe_get(IS_sorted, "interestExpense", IS_current, 0.0)
        + safe_get(IS_sorted, "incomeTaxExpense", IS_current, 0.0)
    )

    depr = safe_get(CF_sorted, "depreciationAndAmortization", CF_current, 0.0)
    capex_raw = safe_get(CF_sorted, "capitalExpenditure", CF_current, 0.0)
    capex = -capex_raw if capex_raw < 0 else capex_raw
    delta_wc = safe_get(CF_sorted, "changeInWorkingCapital", CF_current, 0.0)

    ATOI = EBIT * (1.0 - tax_rate)

    if ATOI == 0:
        reinvestment_rate = 0.0
    else:
        reinvestment_rate = (capex - depr + delta_wc) / ATOI

    capital_invested = (
        safe_get(BS_sorted, "totalStockholdersEquity", BS_prev, 0.0)
        + safe_get(BS_sorted, "totalDebt", BS_prev, 0.0)
        - safe_get(BS_sorted, "cashAndCashEquivalents", BS_prev, 0.0)
    )

    ROC = ATOI / capital_invested if capital_invested != 0 else 0.0
    expected_growth = reinvestment_rate * ROC

    COE = risk_free + beta * erp
    pre_tax_COD = risk_free + default_spread
    COD = pre_tax_COD * (1.0 - tax_rate)

    total_debt = safe_get(BS_sorted, "totalDebt", BS_current, 0.0)

    if (market_cap + total_debt) == 0:
        equity_weight = 0.0
        debt_weight = 0.0
    else:
        equity_weight = market_cap / (market_cap + total_debt)
        debt_weight = total_debt / (market_cap + total_debt)

    stable_COE = risk_free + stable_beta * erp
    stable_COD = COD
    stable_WACC = equity_weight * stable_COE + debt_weight * stable_COD

    years = forecast_years + 1
    ATOI_growth = [ATOI]
    FCFF_forecast = [None]

    for y in range(1, years):
        ATOI_y = ATOI * (1.0 + expected_growth) ** y
        rein_y = reinvestment_rate * ATOI_y
        FCFF_y = ATOI_y - rein_y
        ATOI_growth.append(ATOI_y)
        FCFF_forecast.append(FCFF_y)

    FCFF_N = FCFF_forecast[-1]
    FCFF_N_plus_1 = FCFF_N * (1.0 + stable_growth)

    if stable_growth >= stable_WACC and stable_WACC > 0:
        effective_g = stable_WACC - 0.002
    else:
        effective_g = stable_growth

    TV = (
        FCFF_N_plus_1 / (stable_WACC - effective_g)
        if stable_WACC > effective_g
        else 0.0
    )
    Terminal_Value = TV / (1.0 + stable_WACC) ** forecast_years

    PV_FCFF = 0.0
    for t in range(1, years):
        PV_FCFF += FCFF_forecast[t] / (1.0 + stable_WACC) ** t

    Value_Operating_Assets = PV_FCFF + Terminal_Value
    cash_current = safe_get(
        BS_sorted, "cashAndCashEquivalents", BS_current, 0.0
    )
    Value_Of_Firm = Value_Operating_Assets + cash_current
    Value_Of_Equity = Value_Of_Firm - total_debt

    num_shares = market_cap / current_price if current_price != 0 else 0.0
    intrinsic_value_per_share = (
        Value_Of_Equity / num_shares if num_shares != 0 else 0.0
    )

    return intrinsic_value_per_share


def build_sensitivity_table(
    IS,
    BS,
    CF,
    tax_rate,
    risk_free,
    erp,
    default_spread,
    stable_beta,
    market_cap,
    current_price,
    forecast_years,
):
    beta_values = [0.20, 0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90]
    g_values = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035]

    sens_table = pd.DataFrame(
        index=[f"{g*100:.1f}%" for g in g_values],
        columns=[f"{b:.2f}" for b in beta_values],
        dtype=float,
    )

    for g in g_values:
        for b in beta_values:
            val = run_dcf_sensitivity(
                IS,
                BS,
                CF,
                tax_rate,
                risk_free,
                erp,
                default_spread,
                stable_beta,
                market_cap,
                current_price,
                beta=b,
                stable_growth=g,
                forecast_years=forecast_years,
            )
            sens_table.loc[f"{g*100:.1f}%", f"{b:.2f}"] = val

    return sens_table


def plot_sensitivity_heatmap_with_base(sens_table, base_beta, base_g):
    """
    Draw heatmap and overlay base case (beta, g) as a round marker.
    We pick the nearest beta and g from the grid.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    Z = sens_table.values.astype(float)

    im = ax.imshow(Z, origin="lower", aspect="auto")
    ax.set_xticks(np.arange(len(sens_table.columns)))
    ax.set_xticklabels(sens_table.columns)
    ax.set_yticks(np.arange(len(sens_table.index)))
    ax.set_yticklabels(sens_table.index)
    ax.set_xlabel("Beta")
    ax.set_ylabel("Terminal Growth (g)")
    ax.set_title("Intrinsic Value per Share – Sensitivity")

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Intrinsic Value per Share (USD)")

    # Find nearest row/col for base case
    g_vals = [float(idx.strip("%")) / 100.0 for idx in sens_table.index]
    b_vals = [float(c) for c in sens_table.columns]

    base_row = min(range(len(g_vals)), key=lambda i: abs(g_vals[i] - base_g))
    base_col = min(range(len(b_vals)), key=lambda j: abs(b_vals[j] - base_beta))

    # Overlay round marker
    ax.scatter(
        base_col,
        base_row,
        s=150,
        marker="o",
        facecolors="none",
        edgecolors="black",
        linewidths=2,
        zorder=3,
    )
    ax.text(
        base_col,
        base_row,
        "Base",
        ha="center",
        va="center",
        fontsize=8,
        color="black",
        zorder=4,
    )

    return fig


# ---------- Streamlit App ----------

def main():
    st.title("📊 DCF Valuation (Annual FCFF to Firm)")
    st.caption(
        "FCFF-to-firm discounted cash flow model with Damodaran industry multiples "
        "as backup terminal value, plus beta & terminal growth sensitivity."
    )

    st.markdown("### 1. Inputs")

    # --- Top row: ticker & API key ---
    r1c1, r1c2, r1c3 = st.columns([1.2, 1.8, 1])
    with r1c1:
        ticker = st.text_input("Ticker", "KVUE").upper()
    with r1c2:
        api_key_input = st.text_input(
            "FMP API Key",
            type="password",
            help="Leave blank to use key.txt",
        )
    with r1c3:
        forecast_years = st.number_input(
            "Forecast years",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
        )

    # --- Second row: core assumptions ---
    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        tax_rate = st.number_input(
            "Tax rate",
            min_value=0.0,
            max_value=1.0,
            value=0.21,
            step=0.01,
        )
        default_spread = st.number_input(
            "Default spread",
            min_value=0.0,
            max_value=1.0,
            value=0.01,
            step=0.001,
        )
    with r2c2:
        risk_free = st.number_input(
            "Risk-free rate",
            min_value=0.0,
            max_value=1.0,
            value=0.038,
            step=0.001,
        )
        erp = st.number_input(
            "Equity risk premium",
            min_value=0.0,
            max_value=1.0,
            value=0.05,
            step=0.001,
        )
    with r2c3:
        beta = st.number_input(
            "Current beta",
            min_value=0.0,
            max_value=5.0,
            value=0.67,
            step=0.01,
        )
        stable_beta = st.number_input(
            "Stable-period beta",
            min_value=0.0,
            max_value=5.0,
            value=1.0,
            step=0.01,
        )

    # --- Third row: terminal growth ---
    r3c1, r3c2, _ = st.columns([1, 1, 1])
    with r3c1:
        stable_growth = st.number_input(
            "Terminal growth (g)",
            min_value=0.0,
            max_value=0.08,
            value=0.025,
            step=0.001,
        )

    st.markdown("### 2. Industry selection")

    with st.spinner("Loading Damodaran industry multiples..."):
        IM = load_industry_multiples()

    # We pass the raw API key string here (might be empty).
    industry_name = choose_industry_streamlit(IM, ticker, api_key_input.strip())

    st.markdown("")

    # --- Run button centered ---
    run_col = st.container()
    with run_col:
        st.markdown('<div class="run-button">', unsafe_allow_html=True)
        run_dcf = st.button("🚀 Run DCF Analysis")
        st.markdown("</div>", unsafe_allow_html=True)

    if not ticker:
        st.info("Enter a ticker and press **Run DCF Analysis** to begin.")
        return

    if not run_dcf:
        return

    # --- Actually run the DCF once button is clicked ---
    try:
        key = read_api_key_streamlit(api_key_input)
    except Exception:
        return

    try:
        with st.spinner(f"Running DCF for {ticker}..."):
            result = compute_dcf(
                ticker=ticker,
                key=key,
                tax_rate=tax_rate,
                risk_free=risk_free,
                erp=erp,
                beta=beta,
                default_spread=default_spread,
                stable_beta=stable_beta,
                stable_growth=stable_growth,
                forecast_years=int(forecast_years),
                industry_name=industry_name,
                IM=IM,
            )
    except Exception as e:
        st.error(f"Error running DCF: {e}")
        return

    st.success(f"DCF completed for **{ticker}**")

    # ---------- Top metric cards ----------
    intrinsic = result["intrinsic_value_per_share"]
    current = result["current_price"]
    upside = (
        (intrinsic / current - 1.0) * 100.0 if current > 0 else float("nan")
    )

    mc, md, me = st.columns(3)
    with mc:
        st.metric(
            label="Intrinsic Value / Share",
            value=f"${intrinsic:,.2f}",
        )
    with md:
        st.metric(
            label="Current Price",
            value=f"${current:,.2f}",
        )
    with me:
        if current > 0:
            st.metric(
                label="Upside / (Downside)",
                value=f"{upside:,.1f}%",
            )
        else:
            st.metric(
                label="Upside / (Downside)",
                value="N/A",
            )

    st.markdown("---")

    # ---------- Organize outputs into tabs ----------
    tab1, tab2, tab3 = st.tabs(
        ["📌 Valuation Summary", "📑 Financial Statements (last year)", "📈 Sensitivity"]
    )

    # --- TAB 1: Valuation Summary ---
    with tab1:
        st.subheader("Base Case Results")

        # Left: operating metrics
        left_data = pd.DataFrame(
            {
                "Metric": [
                    "EBIT",
                    "After-tax operating income (ATOI)",
                    "CapEx",
                    "Depreciation & Amortization",
                    "Δ Working Capital",
                    "Reinvestment rate",
                    "Return on capital (ROC)",
                    f"Expected growth (yrs 1–{int(forecast_years)})",
                ],
                "Value": [
                    f"{result['EBIT']:,.0f}",
                    f"{result['ATOI']:,.0f}",
                    f"{result['capex']:,.0f}",
                    f"{result['depr']:,.0f}",
                    f"{result['delta_wc']:,.0f}",
                    f"{result['reinvestment_rate']:.4f}",
                    f"{result['ROC']:.4f}",
                    f"{result['expected_growth']:.4f}",
                ],
            }
        )

        # Right: cost of capital & valuation metrics
        right_data = pd.DataFrame(
            {
                "Metric": [
                    "Cost of equity (COE)",
                    "Cost of debt (COD)",
                    "WACC",
                    "Stable WACC",
                    "Terminal value method",
                    "Terminal value (present value)",
                    "Value of operating assets",
                    "Value of firm (equity + debt)",
                    "Value of equity",
                    "Cash (current)",
                    "Total debt (current)",
                    "Implied shares outstanding",
                    "Current price",
                    "Intrinsic value per share",
                ],
                "Value": [
                    f"{result['COE']:.4f}",
                    f"{result['COD']:.4f}",
                    f"{result['WACC']:.4f}",
                    f"{result['stable_WACC']:.4f}",
                    result["terminal_method"],
                    f"{result['Terminal_Value']:,.0f}",
                    f"{result['Value_Operating_Assets']:,.0f}",
                    f"{result['Value_Of_Firm']:,.0f}",
                    f"{result['Value_Of_Equity']:,.0f}",
                    f"{result['cash_current']:,.0f}",
                    f"{result['total_debt']:,.0f}",
                    f"{result['num_shares']:,.0f}",
                    f"${result['current_price']:,.2f}",
                    f"${result['intrinsic_value_per_share']:,.2f}",
                ],
            }
        )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Operating metrics**")
            st.table(left_data)
        with c2:
            st.markdown("**Cost of capital & valuation metrics**")
            st.table(right_data)

    # --- TAB 2: Financial Statements (latest year) ---
    with tab2:
        st.subheader("Normalized Financial Statements (annual, most recent years)")
        st.write(
            "These are the normalized annual statements as pulled from FMP "
            "and sorted by date (oldest → newest)."
        )

        st.markdown("**Income Statement**")
        st.dataframe(result["IS"])

        st.markdown("**Balance Sheet**")
        st.dataframe(result["BS"])

        st.markdown("**Cash Flow Statement**")
        st.dataframe(result["CF"])

    # --- TAB 3: Sensitivity ---
    with tab3:
        st.subheader("Sensitivity: Intrinsic Value per Share (USD)")
        st.write("Rows = terminal growth (g), Columns = beta")

        sens_table = build_sensitivity_table(
            IS=result["IS"],
            BS=result["BS"],
            CF=result["CF"],
            tax_rate=tax_rate,
            risk_free=risk_free,
            erp=erp,
            default_spread=default_spread,
            stable_beta=stable_beta,
            market_cap=result["market_cap"],
            current_price=result["current_price"],
            forecast_years=int(forecast_years),
        )

        st.dataframe(sens_table.round(2))

        # Heatmap with base-case marker
        fig = plot_sensitivity_heatmap_with_base(
            sens_table=sens_table,
            base_beta=beta,
            base_g=stable_growth,
        )
        st.pyplot(fig)


if __name__ == "__main__":
    main()