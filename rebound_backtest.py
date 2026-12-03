#!/usr/bin/env python3
"""
Rebound backtest: "quality company, temporary fall, cheap vs its own history".

Replays the daily scan rules over the last two years (or any window) and
invests GBP 20 on every signal, held to today, against GBP 20 put into the
regional index on the same day.

Rules turned into fixed criteria (all adjustable with command-line flags):
  1. FALL      close is 8%+ below the highest close of the previous 5 sessions
               (first day it happens; then a 20-session cooldown per stock)
  2. QUALITY   using only annual reports published before the signal
               (fiscal year end + 75 days): last up to 3 years all profitable,
               all positive free cash flow, average ROIC >= 15%
               (banks/insurers: average ROE >= 15%), net debt/EBITDA <= 3
  3. VALUATION trailing P/E at least 15% below its own median over the prior
               5 years, OR free cash flow yield at least 15% above its median
  4. CAP       at most 3 signals a day, cheapest vs own history first
  5. BUY       next session's open; GBP 20; Trading 212 costs modelled:
               0.15% FX fee each way on non-GBP shares, 0.5% stamp duty on UK
               shares. Held to the latest close.

What it CANNOT replicate (read before trusting the result):
  * The "temporary vs thesis-breaking" judgement. Every mechanical signal is
    bought. Fill in the 'exclude' column of the Trades sheet with your own
    calls (using only what was known at the time), save it as a CSV and rerun
    with --exclude-file to see the effect.
  * Survivorship bias: the universe is today's index members, so companies
    that collapsed and were dropped are missing. This flatters results.
  * Yahoo only provides ~4-5 years of annual statements, so early signals have
    shorter valuation history (shown in the 'pe_hist_days' column).
  * Trading 212 availability is assumed for all index members.

Usage:
  pip install yfinance pandas numpy openpyxl lxml html5lib beautifulsoup4 requests matplotlib certifi
  python rebound_backtest.py                       # defaults: last 2 years
  python rebound_backtest.py --start 2024-12-02 --end 2026-12-01
  python rebound_backtest.py --regions US UK       # skip Europe
  python rebound_backtest.py --exclude-file my_exclusions.csv
  python rebound_backtest.py --live                # today's signals only
Output: rebound_backtest_results.xlsx (+ rebound_backtest_chart.png), or with
--live: signals/latest.json and signals/log.csv. The live scan calls the same
screening function as the backtest, so it flags exactly what the backtest
would have flagged for that session (the only nuance: the 20-session cooldown
is counted from one year of history rather than from the backtest start).
Research tool only, not investment advice.
"""
from __future__ import annotations

import argparse
import io
import math
import os
import pickle
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

STAKE_GBP = 20.0
REPORT_LAG_DAYS = 75  # assume annual results are public 75 days after year end

BENCHMARKS = {"US": "SPY", "UK": "ISF.L", "EU": "EXSA.DE"}

# Large European names (Stoxx 600 heavyweights). Yahoo tickers.
EUROPE_TICKERS = """
ASML.AS ADYEN.AS PRX.AS WKL.AS HEIA.AS INGA.AS AD.AS ASM.AS BESI.AS IMCD.AS
SAP.DE SIE.DE ALV.DE MUV2.DE DTE.DE DB1.DE ADS.DE IFX.DE RHM.DE BAS.DE
BAYN.DE MBG.DE BMW.DE DHL.DE HNR1.DE SY1.DE MTX.DE NEM.DE SRT3.DE BEI.DE
MC.PA OR.PA RMS.PA KER.PA EL.PA AI.PA SU.PA AIR.PA SAF.PA DG.PA DSY.PA
CAP.PA TTE.PA SAN.PA BN.PA CS.PA BNP.PA RI.PA LR.PA HO.PA ERF.PA TEP.PA
NESN.SW ROG.SW NOVN.SW UBSG.SW ZURN.SW CFR.SW ABBN.SW LONN.SW SIKA.SW
GIVN.SW PGHN.SW SCHP.SW STMN.SW SREN.SW PARG.SW
NOVO-B.CO DSV.CO CARL-B.CO COLO-B.CO ORSTED.CO VWS.CO GMAB.CO NSIS-B.CO
ATCO-A.ST INVE-B.ST VOLV-B.ST ASSA-B.ST SAND.ST HEXA-B.ST EPI-A.ST ATRLJ-B.ST
EVO.ST ALFA.ST
ITX.MC IBE.MC AMS.MC SAN.MC
RACE.MI ENEL.MI ISP.MI UCG.MI MONC.MI PRY.MI RECI.MI
NOKIA.HE KNEBV.HE KNEBV.HE NESTE.HE EQNR.OL DNB.OL
""".split()


# --------------------------------------------------------------------------
# Data source (Yahoo via yfinance, cached to disk)
# --------------------------------------------------------------------------
class YahooSource:
    def __init__(self, cache_dir: str):
        # Point every HTTPS library at certifi's certificates (fixes the
        # "error setting certificate verify locations" error on python.org Macs)
        try:
            import certifi
            for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
                os.environ.setdefault(var, certifi.where())
        except ImportError:
            pass
        import yfinance as yf
        self.yf = yf
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        try:  # own timezone cache avoids "unable to open database file"
            yf.set_tz_cache_location(os.path.abspath(os.path.join(cache_dir, "tz")))
        except Exception:
            pass

    def _path(self, name):
        return os.path.join(self.cache_dir, name + ".pkl")

    def _get(self, name):
        path = self._path(name)
        if os.path.exists(path) and time.time() - os.path.getmtime(path) < 86400 * 3:
            with open(path, "rb") as f:
                return pickle.load(f)
        return None

    def _put(self, name, val):
        with open(self._path(name), "wb") as f:
            pickle.dump(val, f)

    def _download(self, chunk, start, end):
        out = {}
        try:
            df = self.yf.download(chunk, start=start, end=end, auto_adjust=True,
                                  group_by="ticker", threads=4, progress=False)
        except Exception as e:
            print("    download error:", str(e)[:120])
            return out
        if df is None or df.empty:
            return out
        for t in chunk:
            try:
                sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                sub = sub[["Open", "Close"]].dropna()
                if len(sub) > 50:
                    sub = sub.copy()
                    sub.index = pd.to_datetime(sub.index).tz_localize(None)
                    out[t] = sub
            except Exception:
                pass
        return out

    def prices(self, tickers, start, end):
        """Return dict ticker -> DataFrame[Open, Close] (adjusted).
        Each ticker is cached on its own, so a rerun only fetches what failed."""
        tick = sorted(set(tickers))
        out, todo = {}, []
        for t in tick:
            v = self._get(f"px2_{t}_{start}")
            if v is not None:
                out[t] = v
            else:
                todo.append(t)
        if out:
            print(f"  {len(out)} price histories loaded from cache")
        for attempt in range(4):
            if not todo:
                break
            size = 40 if attempt == 0 else 10
            if attempt:
                print(f"  retrying {len(todo)} tickers that failed (pass {attempt + 1})...")
                time.sleep(5 * attempt)
            got = {}
            for i in range(0, len(todo), size):
                chunk = todo[i:i + size]
                if attempt == 0:
                    print(f"  prices {i + 1}-{i + len(chunk)} of {len(todo)}")
                got.update(self._download(chunk, start, end))
                time.sleep(0.5)
            for t, v in got.items():
                self._put(f"px2_{t}_{start}", v)
            out.update(got)
            todo = [t for t in todo if t not in got]
        if todo:
            print(f"  no price data for {len(todo)} tickers (renamed, delisted or blocked): "
                  + ", ".join(todo[:40]) + (" ..." if len(todo) > 40 else ""))
        return out

    def fundamentals(self, ticker):
        """Return dict with annual income, balance, cashflow DataFrames and info."""
        name = "fund2_" + ticker.replace("/", "_")
        cached = self._get(name)
        if cached is not None:
            return cached
        for attempt in range(3):
            try:
                t = self.yf.Ticker(ticker)
                inc = t.income_stmt
                if inc is None or inc.empty:
                    raise ValueError("empty income statement")
                info = {}
                try:
                    info = t.info or {}
                except Exception:
                    pass
                val = {
                    "income": inc,
                    "balance": t.balance_sheet,
                    "cashflow": t.cashflow,
                    "sector": info.get("sector", ""),
                    "name": info.get("shortName", ticker),
                    "currency": info.get("currency", ""),
                }
                self._put(name, val)  # only good results are cached
                return val
            except Exception as e:
                if attempt == 2:
                    print(f"    no fundamentals for {ticker}: {str(e)[:80]}")
                time.sleep(2 + attempt * 3)
        return None


# --------------------------------------------------------------------------
# Universe
# --------------------------------------------------------------------------
def _read_wiki_tables(url):
    import requests
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
    return pd.read_html(io.StringIO(html))


def _find_col(df, names):
    for c in df.columns:
        label = " ".join(map(str, c)) if isinstance(c, tuple) else str(c)
        for n in names:
            if label.strip().lower().startswith(n):
                return c
    return None


def build_universe(regions, extra_file=None):
    uni = {}  # ticker -> region
    if "US" in regions:
        try:
            for url, cols in [
                ("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", ["symbol"]),
                ("https://en.wikipedia.org/wiki/Nasdaq-100", ["ticker", "symbol"]),
            ]:
                for tb in _read_wiki_tables(url):
                    c = _find_col(tb, cols)
                    if c is not None and len(tb) > 90:
                        for s in tb[c].dropna().astype(str):
                            uni[s.strip().replace(".", "-")] = "US"
                        break
        except Exception as e:
            print("  could not read US lists from Wikipedia:", e)
            url = ("https://raw.githubusercontent.com/datasets/"
                   "s-and-p-500-companies/main/data/constituents.csv")
            for s in pd.read_csv(url)["Symbol"].astype(str):
                uni[s.replace(".", "-")] = "US"
    if "UK" in regions:
        for url in ["https://en.wikipedia.org/wiki/FTSE_100_Index",
                    "https://en.wikipedia.org/wiki/FTSE_250_Index"]:
            try:
                for tb in _read_wiki_tables(url):
                    c = _find_col(tb, ["ticker", "epic"])
                    if c is not None and len(tb) > 90:
                        for s in tb[c].dropna().astype(str):
                            s = s.strip().rstrip(".").replace(".", "-")
                            if s and s.upper() == s:
                                uni[s + ".L"] = "UK"
                        break
            except Exception as e:
                print("  could not read", url, e)
    if "EU" in regions:
        for t in EUROPE_TICKERS:
            uni[t] = "EU"
    if extra_file:
        ex = pd.read_csv(extra_file)
        for _, r in ex.iterrows():
            uni[str(r["ticker"]).strip()] = str(r.get("region", "US")).strip()
    return uni


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def currency_of(ticker, region):
    if region == "US":
        return "USD"
    if ticker.endswith(".L"):
        return "GBP"
    suffix = ticker.rsplit(".", 1)[-1]
    return {"SW": "CHF", "CO": "DKK", "ST": "SEK", "OL": "NOK"}.get(suffix, "EUR")


def row(df, names):
    """First matching row of a yfinance statement as a Series indexed by date."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    for n in names:
        if n in df.index:
            s = pd.to_numeric(df.loc[n], errors="coerce")
            s.index = pd.to_datetime(s.index)
            return s.sort_index()
    return None


def annual_table(f):
    """Tidy per-fiscal-year table with the fields the rules need."""
    inc, bal, cf = f.get("income"), f.get("balance"), f.get("cashflow")
    cols = {
        "net_income": row(inc, ["Net Income", "Net Income Common Stockholders"]),
        "eps": row(inc, ["Diluted EPS", "Basic EPS"]),
        "ebit": row(inc, ["EBIT", "Operating Income"]),
        "ebitda": row(inc, ["EBITDA", "Normalized EBITDA"]),
        "tax_rate": row(inc, ["Tax Rate For Calcs"]),
        "equity": row(bal, ["Stockholders Equity", "Common Stock Equity"]),
        "debt": row(bal, ["Total Debt"]),
        "cash": row(bal, ["Cash Cash Equivalents And Short Term Investments",
                          "Cash And Cash Equivalents"]),
        "shares": row(bal, ["Ordinary Shares Number", "Share Issued"]),
        "fcf": row(cf, ["Free Cash Flow"]),
    }
    cols = {k: v for k, v in cols.items() if v is not None}
    if not cols:
        return pd.DataFrame()
    t = pd.DataFrame(cols).sort_index()
    t = t[t.index.notna()]
    t = t.dropna(how="all")
    t["published"] = t.index + pd.Timedelta(days=REPORT_LAG_DAYS)
    return t


@dataclass
class Params:
    drop: float = 0.08
    lookback: int = 5
    cooldown: int = 20
    roic_min: float = 0.15
    nd_ebitda_max: float = 3.0
    val_discount: float = 0.15
    max_per_day: int = 3
    min_hist_days: int = 250
    hist_years: int = 5
    fx_fee: float = 0.0015
    stamp_uk: float = 0.005


def quality_check(t: pd.DataFrame, asof: pd.Timestamp, sector: str, p: Params):
    """Return (passed, details dict, used_lookahead)."""
    known = t[t["published"] <= asof] if not t.empty else t
    lookahead = False
    if known is None or known.empty:
        if t.empty:
            return False, {"q_reason": "no statements"}, False
        known = t.iloc[:1]  # earliest available; flagged as look-ahead
        lookahead = True
    last = known.tail(3)
    d = {}
    ni = last.get("net_income")
    fcf = last.get("fcf")
    if ni is None or ni.isna().all():
        return False, {"q_reason": "no net income data"}, lookahead
    if (ni.dropna() <= 0).any():
        return False, {"q_reason": "loss-making year"}, lookahead
    if fcf is not None and (fcf.dropna() <= 0).any():
        return False, {"q_reason": "negative FCF year"}, lookahead
    financial = "financial" in (sector or "").lower()
    roes, roics = [], []
    for _, r in last.iterrows():
        eq = r.get("equity", np.nan)
        if pd.notna(eq) and eq > 0:
            roes.append(r["net_income"] / eq)
        ebit = r.get("ebit", np.nan)
        if pd.notna(ebit):
            tax = r.get("tax_rate", np.nan)
            tax = tax if pd.notna(tax) and 0 <= tax < 0.6 else 0.21
            ic = (eq if pd.notna(eq) else 0) + (r.get("debt", 0) if pd.notna(r.get("debt", np.nan)) else 0) \
                - (r.get("cash", 0) if pd.notna(r.get("cash", np.nan)) else 0)
            roics.append(ebit * (1 - tax) / ic if ic > 0 else (1.0 if ebit > 0 else -1.0))
    d["roe_avg"] = float(np.mean(roes)) if roes else np.nan
    d["roic_avg"] = float(np.mean(roics)) if roics else np.nan
    if financial:
        ok = pd.notna(d["roe_avg"]) and d["roe_avg"] >= p.roic_min
        if not ok:
            return False, {**d, "q_reason": "ROE below threshold (financial)"}, lookahead
    else:
        ok = pd.notna(d["roic_avg"]) and d["roic_avg"] >= p.roic_min
        if not ok:
            return False, {**d, "q_reason": "ROIC below threshold"}, lookahead
        lr = last.iloc[-1]
        ebitda = lr.get("ebitda", np.nan)
        nd = (lr.get("debt", 0) if pd.notna(lr.get("debt", np.nan)) else 0) - \
             (lr.get("cash", 0) if pd.notna(lr.get("cash", np.nan)) else 0)
        d["net_debt_ebitda"] = nd / ebitda if pd.notna(ebitda) and ebitda > 0 else np.nan
        if pd.notna(d["net_debt_ebitda"]) and d["net_debt_ebitda"] > p.nd_ebitda_max:
            return False, {**d, "q_reason": "too much debt"}, lookahead
    return True, {**d, "q_reason": "pass"}, lookahead


def per_share_series(t: pd.DataFrame, field_name: str, dates: pd.DatetimeIndex, per_share=False):
    """Step series: latest published annual value known on each date."""
    if t.empty or field_name not in t:
        return pd.Series(np.nan, index=dates)
    s = t[field_name].copy()
    if per_share:
        if "shares" not in t:
            return pd.Series(np.nan, index=dates)
        s = s / t["shares"]
    s.index = t["published"]
    s = s.dropna().sort_index()
    if s.empty:
        return pd.Series(np.nan, index=dates)
    return s.reindex(dates.union(s.index)).ffill().reindex(dates)


def valuation_check(t, closes: pd.Series, asof, p: Params):
    """Compare P/E and FCF yield on 'asof' with own history before it."""
    start = asof - pd.DateOffset(years=p.hist_years)
    hist = closes[(closes.index >= start) & (closes.index <= asof)]
    eps = per_share_series(t, "eps", hist.index)
    fcfps = per_share_series(t, "fcf", hist.index, per_share=True)
    pe = (hist / eps).where(eps > 0)
    fy = (fcfps / hist).where(fcfps > 0)
    out = {"pe_now": np.nan, "pe_hist_median": np.nan, "fcf_yield_now": np.nan,
           "fcf_yield_hist_median": np.nan, "pe_hist_days": 0}
    cut = asof - pd.Timedelta(days=30)
    pe_h, fy_h = pe[pe.index < cut].dropna(), fy[fy.index < cut].dropna()
    out["pe_hist_days"] = int(len(pe_h))
    score = []
    if pd.notna(pe.iloc[-1]) and len(pe_h) >= p.min_hist_days:
        out["pe_now"], out["pe_hist_median"] = pe.iloc[-1], pe_h.median()
        score.append(out["pe_now"] / out["pe_hist_median"])
    if pd.notna(fy.iloc[-1]) and len(fy_h) >= p.min_hist_days:
        out["fcf_yield_now"], out["fcf_yield_hist_median"] = fy.iloc[-1], fy_h.median()
        score.append(out["fcf_yield_hist_median"] / out["fcf_yield_now"])
    if not score:
        return False, {**out, "v_reason": "not enough valuation history", "val_ratio": np.nan}
    ratio = min(score)  # <1 means cheaper than usual
    out["val_ratio"] = ratio
    ok = ratio <= 1 - p.val_discount
    return ok, {**out, "v_reason": "pass" if ok else "not cheap vs own history"}


def find_drops(px: pd.DataFrame, p: Params, start, end):
    c = px["Close"]
    prior_max = c.shift(1).rolling(p.lookback, min_periods=1).max()
    fall = c / prior_max - 1
    hits = fall[(fall <= -p.drop) & (fall.index >= start) & (fall.index <= end)]
    out, last_i = [], -10**9
    idx = {d: i for i, d in enumerate(c.index)}
    for d, f in hits.items():
        i = idx[d]
        if i - last_i >= p.cooldown:
            out.append((d, f))
            last_i = i
    return out


def xirr(cashflows):
    """cashflows: list of (date, amount). Negative = paid in."""
    if not cashflows:
        return np.nan
    d0 = min(d for d, _ in cashflows)

    def npv(r):
        return sum(a / (1 + r) ** ((d - d0).days / 365.25) for d, a in cashflows)
    lo, hi = -0.99, 10.0
    try:
        if npv(lo) * npv(hi) > 0:
            return np.nan
        for _ in range(200):
            mid = (lo + hi) / 2
            if npv(lo) * npv(mid) <= 0:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2
    except (OverflowError, ZeroDivisionError):
        return np.nan



def screen_candidates(src, candidates, px, p: Params):
    """Steps 2-4, used identically by the backtest and the live scan.
    candidates: list of dicts with ticker, region, signal_date, fall.
    px: dict ticker -> price DataFrame (needs ~6 years before signal_date).
    Returns (all screened DataFrame, signals DataFrame)."""
    fund_cache, screened = {}, []
    for i, c in enumerate(candidates):
        tkr = c["ticker"]
        if tkr not in fund_cache:
            if len(fund_cache) % 25 == 0:
                print(f"  fundamentals {len(fund_cache) + 1}...")
            f = src.fundamentals(tkr)
            fund_cache[tkr] = (f, annual_table(f) if f else pd.DataFrame())
        f, t = fund_cache[tkr]
        rec = dict(c)
        rec["name"] = (f or {}).get("name", tkr)
        rec["sector"] = (f or {}).get("sector", "")
        if not f or t.empty:
            rec.update(stage="quality", reason="no fundamentals")
            screened.append(rec)
            continue
        qok, qd, look = quality_check(t, c["signal_date"], rec["sector"], p)
        rec.update(qd)
        rec["quality_lookahead"] = look
        if not qok:
            rec.update(stage="quality", reason=qd["q_reason"])
            screened.append(rec)
            continue
        closes = px[tkr]["Close"]
        closes = closes[closes.index <= c["signal_date"]]
        vok, vd = valuation_check(t, closes, c["signal_date"], p)
        rec.update(vd)
        hi52 = closes[closes.index > c["signal_date"] - pd.Timedelta(days=365)]
        rec["pos_in_52w_range"] = (closes.iloc[-1] - hi52.min()) / (hi52.max() - hi52.min()) \
            if hi52.max() > hi52.min() else np.nan
        rec.update(stage="valuation" if not vok else "signal",
                   reason=vd["v_reason"] if not vok else "signal")
        screened.append(rec)

    sc = pd.DataFrame(screened)
    sig = sc[sc["stage"] == "signal"].copy() if not sc.empty else sc
    # 4. max 3 per day, cheapest first
    if not sig.empty:
        sig = sig.sort_values(["signal_date", "val_ratio"])
        sig["rank_in_day"] = sig.groupby("signal_date").cumcount() + 1
        capped = sig[sig["rank_in_day"] > p.max_per_day]
        sc.loc[capped.index, ["stage", "reason"]] = ["cap", "more than 3 signals that day"]
        sig = sig[sig["rank_in_day"] <= p.max_per_day]
    return sc, sig


# --------------------------------------------------------------------------
# Main backtest
# --------------------------------------------------------------------------
def run(src, universe, start, end, p: Params, exclusions=None, out_path="rebound_backtest_results.xlsx"):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    data_start = (start - pd.DateOffset(years=p.hist_years + 1)).strftime("%Y-%m-%d")
    data_end = (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    regions = sorted(set(universe.values()))
    ccys = sorted({currency_of(t, r) for t, r in universe.items()} - {"GBP"})
    fx_tickers = [f"GBP{c}=X" for c in ccys]
    bench = [BENCHMARKS[r] for r in regions if r in BENCHMARKS]
    print(f"Universe: {len(universe)} stocks in {regions}")
    px = src.prices(list(universe) + fx_tickers + bench, data_start, data_end)
    fx = {c: px[f"GBP{c}=X"]["Close"] for c in ccys if f"GBP{c}=X" in px}
    missing = [f"GBP{c}=X" for c in ccys if f"GBP{c}=X" not in px] + [b for b in bench if b not in px]
    if missing:
        sys.exit("Could not download " + ", ".join(missing) + " (exchange rates / index funds). "
                 "This is usually a temporary Yahoo or network hiccup: wait a few minutes and rerun; "
                 "everything already downloaded is cached.")

    def fx_on(ccy, d):
        if ccy == "GBP":
            return 1.0
        s = fx[ccy]
        s = s[s.index <= d]
        return float(s.iloc[-1]) if len(s) else float(fx[ccy].iloc[0])

    # 1. drops
    candidates = []
    for tkr, region in universe.items():
        if tkr not in px:
            continue
        for d, f in find_drops(px[tkr], p, start, end):
            candidates.append({"ticker": tkr, "region": region, "signal_date": d, "fall": f})
    print(f"Step 1: {len(candidates)} falls of {p.drop:.0%}+ found")

    # 2-4. quality, valuation and daily cap (shared with --live)
    sc, sig = screen_candidates(src, candidates, px, p)
    if exclusions is not None and not sig.empty:
        key = set(zip(exclusions["ticker"], pd.to_datetime(exclusions["signal_date"])))
        mask = [(t, d) in key for t, d in zip(sig["ticker"], sig["signal_date"])]
        sig = sig[~np.array(mask)]
        print(f"  {sum(mask)} signals removed by your exclusion file")
    print(f"Steps 2-4: {len(sig)} signals bought")

    # 5. trades
    trades, curves = [], []
    for _, s in sig.iterrows():
        tkr, region = s["ticker"], s["region"]
        ccy = currency_of(tkr, region)
        series = px[tkr]
        after = series[series.index > s["signal_date"]]
        if after.empty:
            continue
        buy_d = after.index[0]
        buy_p = float(after["Open"].iloc[0]) or float(after["Close"].iloc[0])
        last_d, last_p = series.index[-1], float(series["Close"].iloc[-1])
        fx_b, fx_n = fx_on(ccy, buy_d), fx_on(ccy, last_d)
        cost_in = (p.fx_fee if ccy != "GBP" else 0) + (p.stamp_uk if ccy == "GBP" else 0)
        cost_out = p.fx_fee if ccy != "GBP" else 0
        units = STAKE_GBP * (1 - cost_in) * fx_b / buy_p
        value = units * last_p / fx_n * (1 - cost_out)
        # benchmark
        b = BENCHMARKS.get(region)
        bval = np.nan
        bcurve = None
        if b in px:
            bs = px[b]
            ba = bs[bs.index >= buy_d]
            if not ba.empty:
                bccy = {"SPY": "USD", "ISF.L": "GBP", "EXSA.DE": "EUR"}[b]
                bcost = p.fx_fee if bccy != "GBP" else 0
                bu = STAKE_GBP * (1 - bcost) * fx_on(bccy, ba.index[0]) / float(ba["Open"].iloc[0])
                bval = bu * float(bs["Close"].iloc[-1]) / fx_on(bccy, bs.index[-1]) * (1 - bcost)
                bcurve = bu * bs["Close"][bs.index >= buy_d]
                bcurve = bcurve / (fx[bccy].reindex(bcurve.index).ffill().bfill() if bccy != "GBP" else 1)
        curve = units * series["Close"][series.index >= buy_d]
        if ccy != "GBP":
            curve = curve / fx[ccy].reindex(curve.index).ffill().bfill()
        curves.append((curve, bcurve))
        trades.append({
            "signal_date": s["signal_date"].date(), "buy_date": buy_d.date(),
            "ticker": tkr, "name": s["name"], "region": region, "sector": s["sector"],
            "fall_pct": round(s["fall"] * 100, 1),
            "pe_now": s.get("pe_now"), "pe_5y_median": s.get("pe_hist_median"),
            "fcf_yield_now": s.get("fcf_yield_now"),
            "fcf_yield_5y_median": s.get("fcf_yield_hist_median"),
            "val_ratio": s.get("val_ratio"), "pe_hist_days": s.get("pe_hist_days"),
            "roic_avg": s.get("roic_avg"), "roe_avg": s.get("roe_avg"),
            "net_debt_ebitda": s.get("net_debt_ebitda"),
            "pos_in_52w_range": s.get("pos_in_52w_range"),
            "quality_lookahead": s.get("quality_lookahead"),
            "buy_price": buy_p, "last_price": last_p, "currency": ccy,
            "invested_gbp": STAKE_GBP, "value_gbp": round(value, 2),
            "return_pct": round((value / STAKE_GBP - 1) * 100, 1),
            "bench_value_gbp": round(bval, 2) if pd.notna(bval) else np.nan,
            "bench_return_pct": round((bval / STAKE_GBP - 1) * 100, 1) if pd.notna(bval) else np.nan,
            "beat_bench": bool(value > bval) if pd.notna(bval) else None,
            "exclude": "", "your_notes": "",
        })
    tr = pd.DataFrame(trades)
    summary = summarise(tr, last_date=max((px[t].index[-1] for t in universe if t in px), default=None))
    write_outputs(tr, sc, summary, curves, p, out_path, start, end)
    return tr, summary


# --------------------------------------------------------------------------
# Live daily scan (same rules, latest session only)
# --------------------------------------------------------------------------
def to_jsonable(v):
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return str(pd.Timestamp(v).date())
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def live_scan(src, universe, p: Params, out_dir="signals", today=None):
    """Apply the backtest rules to the most recent completed session and write
    out_dir/latest.json plus an appended out_dir/log.csv."""
    import json
    today = pd.Timestamp(today or pd.Timestamp.utcnow().tz_localize(None)).normalize()
    os.makedirs(out_dir, exist_ok=True)
    short_start = (today - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    end = today.strftime("%Y-%m-%d")  # exclusive: ignore any part-day bar for today
    print(f"Live scan: {len(universe)} stocks, recent prices from {short_start}")
    px = src.prices(list(universe), short_start, end)

    # latest completed session per region = most common last date in that region
    sessions = {}
    for r in sorted(set(universe.values())):
        lasts = [px[t].index[-1] for t, rr in universe.items() if rr == r and t in px]
        if lasts:
            sessions[r] = pd.Series(lasts).mode().max()
    print("Sessions:", {r: str(d.date()) for r, d in sessions.items()})

    # Sessions already checked by earlier runs (so a late Yahoo update or a
    # missed run never skips a day). First run: latest session only.
    state_path = os.path.join(out_dir, "state.json")
    done = {}
    if os.path.exists(state_path):
        with open(state_path) as f:
            done = {r: pd.Timestamp(d) for r, d in json.load(f).items()}
    candidates = []
    for tkr, region in universe.items():
        if tkr not in px or region not in sessions:
            continue
        sd = sessions[region]
        prev = done.get(region, sd - pd.Timedelta(days=1))
        prev = max(prev, sd - pd.Timedelta(days=14))  # never reach back more than 2 weeks
        for d, f in find_drops(px[tkr], p, px[tkr].index[0], sd):
            if prev < d <= sd:
                candidates.append({"ticker": tkr, "region": region, "signal_date": d, "fall": f})
    print(f"Falls of {p.drop:.0%}+ in unchecked sessions: {len(candidates)}")

    # full history for the fallers only (valuation needs ~6 years)
    long_start = (today - pd.DateOffset(years=p.hist_years + 1)).strftime("%Y-%m-%d")
    full = src.prices([c["ticker"] for c in candidates], long_start, end) if candidates else {}
    for c in candidates:
        if c["ticker"] not in full:  # fall back to the short history
            full[c["ticker"]] = px[c["ticker"]]
    sc, sig = screen_candidates(src, candidates, full, p) if candidates else (pd.DataFrame(), pd.DataFrame())

    keep = ["ticker", "name", "region", "sector", "signal_date", "fall", "pe_now", "pe_hist_median",
            "fcf_yield_now", "fcf_yield_hist_median", "val_ratio", "pe_hist_days", "roic_avg",
            "roe_avg", "net_debt_ebitda", "pos_in_52w_range", "stage", "reason"]

    def recs(df):
        if df is None or df.empty:
            return []
        out = []
        for _, r in df.iterrows():
            d = {k: to_jsonable(r.get(k)) for k in keep if k in df.columns}
            d["currency"] = currency_of(r["ticker"], r["region"])
            d["last_close"] = to_jsonable(float(full[r["ticker"]]["Close"].iloc[-1]))
            out.append(d)
        return out

    rejected = sc[sc["stage"] != "signal"] if not sc.empty else sc
    result = {
        "generated_utc": datetime.utcnow().strftime("%Y-%m-%d %H:%M"),
        "sessions": {r: str(d.date()) for r, d in sessions.items()},
        "checked_since": {r: str((done[r] + pd.Timedelta(days=1)).date()) if r in done
                          else str(d.date()) for r, d in sessions.items()},
        "universe_size": len(universe),
        "prices_downloaded": len(px),
        "falls_found": len(candidates),
        "signals": recs(sig.sort_values("val_ratio") if not sig.empty else sig),
        "rejected": recs(rejected),
        "rules": {"drop": p.drop, "lookback_sessions": p.lookback, "cooldown_sessions": p.cooldown,
                  "roic_min": p.roic_min, "net_debt_ebitda_max": p.nd_ebitda_max,
                  "valuation_discount": p.val_discount, "max_per_day": p.max_per_day},
    }
    with open(os.path.join(out_dir, "latest.json"), "w") as f:
        json.dump(result, f, indent=1)
    new_state = {r: str(max(d, done.get(r, d)).date()) for r, d in sessions.items()}
    with open(state_path, "w") as f:
        json.dump(new_state, f)
    log_path = os.path.join(out_dir, "log.csv")
    if result["signals"]:
        new = pd.DataFrame(result["signals"])
        if os.path.exists(log_path):
            old = pd.read_csv(log_path)
            new = pd.concat([old, new]).drop_duplicates(["ticker", "signal_date"], keep="last")
        new.to_csv(log_path, index=False)
    print(f"Signals: {[s['ticker'] for s in result['signals']] or 'none'}")
    print(f"Saved {os.path.join(out_dir, 'latest.json')}")
    return result


def summarise(tr, last_date):
    rows = []
    if tr.empty:
        return pd.DataFrame([{"metric": "signals", "value": 0}])

    def block(df, label):
        inv, val = df["invested_gbp"].sum(), df["value_gbp"].sum()
        bdf = df.dropna(subset=["bench_value_gbp"])
        bval = bdf["bench_value_gbp"].sum()
        end_d = pd.Timestamp(last_date) if last_date is not None else pd.Timestamp.today()
        cf = [(pd.Timestamp(d), -STAKE_GBP) for d in df["buy_date"]] + [(end_d, val)]
        bcf = [(pd.Timestamp(d), -STAKE_GBP) for d in bdf["buy_date"]] + [(end_d, bval)]
        return {
            "group": label, "trades": len(df), "invested_gbp": inv,
            "value_gbp": round(val, 2), "profit_gbp": round(val - inv, 2),
            "return_pct": round((val / inv - 1) * 100, 1),
            "annualised_irr_pct": round(xirr(cf) * 100, 1),
            "index_value_gbp": round(bval, 2),
            "index_return_pct": round((bval / (len(bdf) * STAKE_GBP) - 1) * 100, 1) if len(bdf) else np.nan,
            "index_irr_pct": round(xirr(bcf) * 100, 1) if len(bdf) else np.nan,
            "win_rate_pct": round((df["value_gbp"] > df["invested_gbp"]).mean() * 100, 1),
            "beat_index_pct": round(df["beat_bench"].dropna().astype(float).mean() * 100, 1),
            "median_trade_pct": round(df["return_pct"].median(), 1),
            "best_trade": f'{df.loc[df["return_pct"].idxmax(), "ticker"]} {df["return_pct"].max():+.1f}%',
            "worst_trade": f'{df.loc[df["return_pct"].idxmin(), "ticker"]} {df["return_pct"].min():+.1f}%',
        }
    rows.append(block(tr, "ALL"))
    for r, g in tr.groupby("region"):
        rows.append(block(g, f"region {r}"))
    tr = tr.assign(year=pd.to_datetime(tr["buy_date"]).dt.year)
    for y, g in tr.groupby("year"):
        rows.append(block(g, f"bought in {y}"))
    clean = tr[~tr["quality_lookahead"].fillna(False).astype(bool)]
    if len(clean) and len(clean) < len(tr):
        rows.append(block(clean, "excl. look-ahead quality"))
    return pd.DataFrame(rows)


def write_outputs(tr, sc, summary, curves, p, out_path, start, end):
    notes = pd.DataFrame({"Notes": [
        f"Window: signals from {start.date()} to {end.date()}, GBP {STAKE_GBP:.0f} each, held to latest close.",
        f"Fall: close {p.drop:.0%}+ below the max close of the prior {p.lookback} sessions; {p.cooldown}-session cooldown.",
        f"Quality: last <=3 published years profitable, FCF positive, avg ROIC >= {p.roic_min:.0%} "
        f"(financials: ROE), net debt/EBITDA <= {p.nd_ebitda_max}.",
        f"Valuation: P/E or FCF yield at least {p.val_discount:.0%} cheaper than own {p.hist_years}y median "
        f"(min {p.min_hist_days} days of history).",
        f"Max {p.max_per_day} signals per day. Costs: FX {p.fx_fee:.2%} each way, UK stamp duty {p.stamp_uk:.1%}.",
        "Benchmarks: US = SPY, UK = iShares FTSE 100 (ISF.L), Europe = iShares STOXX Europe 600 (EXSA.DE).",
        "NOT replicated: the temporary-vs-thesis-breaking judgement. Mark 'exclude' = Y in Trades, save "
        "ticker+signal_date as CSV and rerun with --exclude-file.",
        "Survivorship bias: today's index members only. Quality uses Yahoo statements (about 4-5 years).",
        "quality_lookahead = TRUE means no report was public before the signal, so later data was used.",
        "Research tool only, not investment advice.",
    ]})
    with pd.ExcelWriter(out_path, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        tr.to_excel(xw, sheet_name="Trades", index=False)
        if not sc.empty:
            cols = [c for c in ["signal_date", "ticker", "name", "region", "sector", "fall", "stage",
                                "reason", "roic_avg", "roe_avg", "net_debt_ebitda", "pe_now",
                                "pe_hist_median", "val_ratio"] if c in sc]
            sc[cols].sort_values("signal_date").to_excel(xw, sheet_name="All falls screened", index=False)
        notes.to_excel(xw, sheet_name="Method & caveats", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                w = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 60)
            ws.freeze_panes = "A2"
    print(f"\nSaved {out_path}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if curves:
            idx = sorted(set().union(*[c.index for c, _ in curves]))
            strat = sum(c.reindex(idx).ffill().fillna(0) for c, _ in curves)
            bench = sum(b.reindex(idx).ffill().fillna(0) for _, b in curves if b is not None)
            invested = sum(pd.Series(STAKE_GBP, index=c.index[:1]).reindex(idx).fillna(0)
                           for c, _ in curves).cumsum()
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(idx, strat, label="Rebound signals", lw=2)
            if not isinstance(bench, int):
                ax.plot(idx, bench, label="Same GBP into index", lw=2)
            ax.plot(idx, invested, label="Cash invested", lw=1, ls="--", color="grey")
            ax.set_ylabel("GBP")
            ax.set_title("GBP 20 per signal, held to today")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            png = os.path.splitext(out_path)[0].replace("results", "chart") + ".png"
            fig.savefig(png, dpi=150)
            print(f"Saved {png}")
    except Exception as e:
        print("Chart skipped:", e)


def print_summary(summary):
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print("\n" + summary.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    today = date.today()
    ap.add_argument("--start", default=(today - timedelta(days=730)).isoformat())
    ap.add_argument("--end", default=(today - timedelta(days=1)).isoformat())
    ap.add_argument("--regions", nargs="+", default=["US", "UK", "EU"], choices=["US", "UK", "EU"])
    ap.add_argument("--extra-tickers", help="CSV with columns ticker,region to add")
    ap.add_argument("--exclude-file", help="CSV with columns ticker,signal_date to skip")
    ap.add_argument("--drop", type=float, default=0.08)
    ap.add_argument("--roic-min", type=float, default=0.15)
    ap.add_argument("--val-discount", type=float, default=0.15)
    ap.add_argument("--max-per-day", type=int, default=3)
    ap.add_argument("--cache-dir", default=".rebound_cache")
    ap.add_argument("--out", default="rebound_backtest_results.xlsx")
    ap.add_argument("--live", action="store_true",
                    help="scan only the latest completed session and write signals/latest.json")
    ap.add_argument("--out-dir", default="signals", help="folder for --live output")
    a = ap.parse_args()
    p = Params(drop=a.drop, roic_min=a.roic_min, val_discount=a.val_discount, max_per_day=a.max_per_day)
    src = YahooSource(a.cache_dir)
    uni = build_universe(a.regions, a.extra_tickers)
    if a.live:
        live_scan(src, uni, p, a.out_dir)
        return
    excl = pd.read_csv(a.exclude_file) if a.exclude_file else None
    tr, summary = run(src, uni, a.start, a.end, p, excl, a.out)
    print_summary(summary)
    print("\nResearch tool only, not investment advice.")


if __name__ == "__main__":
    main()
