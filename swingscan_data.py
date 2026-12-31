#!/usr/bin/env python3
"""
SwingScan data builder + weekly list
------------------------------------
Run: python swingscan_data.py            (add --no-fund for a quick run without fundamentals)
Writes (in --outdir, default this folder):
  swingscan.csv      full table for the SwingScan page (Data tab)
  weekly_list.csv    this week's shortlist: fundamental turnaround / record-profit mid, small and micro caps
  weekly_report.html same shortlist as a phone-friendly page with buy trigger and stop level
Editable files created next to the script:
  themes.csv         keyword -> theme / government scheme tags (edit it, add your own lines)
  holdings.csv       optional: sym,instChg (change in FII+DII+MF holding % vs last quarter)

Data: NSE archives (prices, delivery %, index closes, F&O open interest, Nifty cap lists) and Yahoo Finance
(quarterly results, ROE, industry, all-time high). Prices are not split/bonus adjusted. Educational tool only.
Setup: pip install pandas numpy requests yfinance
"""
import argparse, datetime as dt, html, io, json, os, sys, time, zipfile
import numpy as np, pandas as pd, requests

CACHE = "cache"; os.makedirs(CACHE, exist_ok=True)
ARCH = "https://nsearchives.nseindia.com"
S = requests.Session()
S.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
                  "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9"})
COLS = ("sym,sector,mcap,ltp,h52,ath,vol,deliv,rsN,rsS,revQ,revY,epsQ,epsY,pattern,volx,candle,fno,pchg,oichg,turn,"
        "sma50,sma150,sma200,sma200ago,low52,rsr,epsA,roe,instChg").split(",")
SECTOR_IDX = {"Financial Services": "nifty financial services", "Information Technology": "nifty it",
              "Healthcare": "nifty healthcare index", "Automobile and Auto Components": "nifty auto",
              "Fast Moving Consumer Goods": "nifty fmcg", "Metals & Mining": "nifty metal", "Realty": "nifty realty",
              "Oil Gas & Consumable Fuels": "nifty oil & gas", "Power": "nifty energy",
              "Consumer Durables": "nifty consumer durables", "Construction": "nifty infrastructure"}
TIERS = [("A", {}), ("B", dict(min_deliv=50, rev=20, eps=50, no_ath_profit=True, zone=15)),
         ("C", dict(min_deliv=40, min_vol=50000, rev=10, eps=25, no_ath_profit=True, zone=25))]
TIER_DESC = {"A": "Tier A: strict, all your rules", "B": "Tier B: relaxed (delivery 50%+, revenue +20%, EPS +50%, zone 15%, record profit not required)",
             "C": "Tier C: wide watchlist (delivery 40%+, volume 50k+, revenue +10%, EPS +25%, zone 25%)"}
MCAP_PROXY = {"Large": 100000, "Mid": 30000, "Small": 10000, "Micro": 2000}
CAP_NAME = {v: k for k, v in MCAP_PROXY.items()}
# keyword (matched in Yahoo industry + sector + company name) -> theme, scheme. Examples only: verify each company's real exposure.
THEMES = [("defense", "Defence", "Defence indigenisation / iDEX"), ("defence", "Defence", "Defence indigenisation / iDEX"),
          ("aerospace", "Defence & aerospace", "Defence indigenisation / space reforms"),
          ("solar", "Renewable energy", "PLI solar modules / PM Surya Ghar"),
          ("renewable", "Renewable energy", "National Green Hydrogen Mission / RE capex"),
          ("wind energy", "Renewable energy", "RE capex"), ("semiconductor", "Electronics", "India Semiconductor Mission / PLI"),
          ("electronic", "Electronics & EMS", "PLI electronics / component scheme"),
          ("electrical equipment", "Power & electricals", "RDSS / transmission capex"),
          ("railroad", "Railways", "Rail capex / Kavach / Vande Bharat"), ("railway", "Railways", "Rail capex / Kavach"),
          ("engineering & construction", "Infrastructure", "PM Gati Shakti / National Infrastructure Pipeline"),
          ("infrastructure", "Infrastructure", "PM Gati Shakti"),
          ("shipbuilding", "Shipbuilding", "Maritime Amrit Kaal / shipbuilding assistance"),
          ("auto parts", "Auto & EV components", "PLI auto / PM E-DRIVE"),
          ("drug manufacturers", "Pharma", "PLI pharma / bulk drug parks"), ("biotech", "Biotech", "BioE3 policy"),
          ("specialty chemicals", "Specialty chemicals", "PLI / China+1"), ("textile", "Textiles", "PM MITRA / PLI textiles"),
          ("apparel", "Textiles", "PM MITRA / PLI textiles"), ("real estate", "Housing", "PMAY / affordable housing"),
          ("packaged foods", "Food processing", "PLI food processing"), ("agricultural", "Agri inputs", "Agri infra fund"),
          ("medical", "Medical devices", "PLI medical devices"), ("communication equipment", "Telecom equipment", "PLI telecom")]


def get(url, tries=3):
    for i in range(tries):
        try:
            r = S.get(url, timeout=30)
            if r.status_code == 200:
                return r.content
            if r.status_code in (403, 429):
                time.sleep(2 * (i + 1)); continue
            return None
        except requests.RequestException:
            time.sleep(2)
    return None


def load_day(d):
    f = f"{CACHE}/day_{d:%Y%m%d}.pkl"
    if os.path.exists(f):
        return pd.read_pickle(f)
    raw = get(f"{ARCH}/products/content/sec_bhavdata_full_{d:%d%m%Y}.csv")
    if raw is None:
        return None
    b = pd.read_csv(io.BytesIO(raw), skipinitialspace=True)
    b.columns = [c.strip() for c in b.columns]
    b = b[b["SERIES"].astype(str).str.strip() == "EQ"]
    b = b[["SYMBOL", "PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE",
           "TTL_TRD_QNTY", "TURNOVER_LACS", "DELIV_PER"]].copy()
    b["SYMBOL"] = b["SYMBOL"].astype(str).str.strip()
    for c in b.columns[1:]:
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b["date"] = pd.Timestamp(d)
    idx = None
    ir = get(f"{ARCH}/content/indices/ind_close_all_{d:%d%m%Y}.csv")
    if ir:
        i = pd.read_csv(io.BytesIO(ir)); i.columns = [c.strip() for c in i.columns]
        i = i[["Index Name", "Closing Index Value"]].copy()
        i["Index Name"] = i["Index Name"].astype(str).str.strip().str.lower()
        i["Closing Index Value"] = pd.to_numeric(i["Closing Index Value"], errors="coerce")
        i["date"] = pd.Timestamp(d); idx = i
    pd.to_pickle((b, idx), f)
    time.sleep(0.3)
    return b, idx


def collect(n):
    days, d, today = [], dt.date.today(), dt.date.today()
    while len(days) < n and (today - d).days < n * 1.6 + 15:
        if d.weekday() < 5:
            r = load_day(d)
            if r:
                days.append(r)
                if len(days) % 25 == 0:
                    print(f"  {len(days)}/{n} trading days loaded...")
        d -= dt.timedelta(1)
    return days[::-1]


def index_list(name):
    raw = get(f"{ARCH}/content/indices/{name}")
    if not raw:
        print(f"  warning: could not download {name}"); return pd.DataFrame(columns=["Symbol", "Industry"])
    df = pd.read_csv(io.BytesIO(raw)); df.columns = [c.strip() for c in df.columns]; return df


def futures_oi(d):
    raw = get(f"{ARCH}/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip")
    if not raw:
        print("  warning: F&O bhavcopy not available; fno/oichg will be 0"); return pd.DataFrame()
    z = zipfile.ZipFile(io.BytesIO(raw)); df = pd.read_csv(z.open(z.namelist()[0]))
    df.columns = [c.strip() for c in df.columns]
    df = df[df["FinInstrmTp"].astype(str).str.strip() == "STF"]
    g = df.groupby(df["TckrSymb"].astype(str).str.strip())[["OpnIntrst", "ChngInOpnIntrst"]].sum()
    g["oichg"] = g["ChngInOpnIntrst"] / (g["OpnIntrst"] - g["ChngInOpnIntrst"]).replace(0, np.nan) * 100
    return g


def pattern(c, h, l, v):
    """Rough rules on the last 120 sessions. Returns VCP / CupHandle / RoundBottom / None."""
    if len(c) < 120 or np.isnan(c).any() or np.isnan(h).any() or np.isnan(l).any():
        return "None"
    hi = h.max()
    r = [(h[a:b].max() - l[a:b].min()) / h[a:b].max() for a, b in ((60, 80), (80, 100), (100, 120))]
    if r[0] > r[1] > r[2] and r[2] <= 0.10 and v[-20:].mean() < v[-40:-20].mean() and c[-1] >= 0.92 * hi:
        return "VCP"
    pk = int(np.argmax(h[:60])); tr = pk + int(np.argmin(l[pk:])); depth = (h[pk] - l[tr]) / h[pk]
    if 0.12 <= depth <= 0.35 and tr >= pk + 25 and tr <= 100 and c[-1] >= 0.9 * h[pk] \
            and (h[-10:].max() - l[-10:].min()) / h[-10:].max() <= 0.07:
        return "CupHandle"
    t = int(np.argmin(l)); left = h[:max(t, 1)].max()
    if 35 <= t <= 85 and (left - l[t]) / left >= 0.15 and c[-1] >= 0.88 * left:
        return "RoundBottom"
    return "None"


def growth(s, i):
    s = s.dropna()
    return round(float((s.iloc[0] - s.iloc[i]) / abs(s.iloc[i]) * 100), 1) if len(s) > i and s.iloc[i] != 0 else 0.0


def fundamentals(sym):
    import yfinance as yf
    nan = float("nan")
    out = dict(revQ=0.0, revY=0.0, epsQ=0.0, epsY=0.0, epsA=0.0, roe=0.0, ath=nan, niQ=nan, niPrev=nan, niAgo=nan,
               athProfit=0, turnaround=0, industry="", sector="", name="", qPos=0, aPos=0, qN=0, qP=0, aN=0, aP=0, athAge=nan, revCagr=nan, de=nan, opm=nan,
               insiders=nan, inst=nan, fcf=0, ver=6)
    try:
        t = yf.Ticker(sym + ".NS")
        q = t.quarterly_income_stmt
        if q is not None and not q.empty:
            q = q[sorted(q.columns, reverse=True)]
            if "Total Revenue" in q.index:
                out["revQ"], out["revY"] = growth(q.loc["Total Revenue"], 1), growth(q.loc["Total Revenue"], 4)
            if "Diluted EPS" in q.index:
                out["epsQ"], out["epsY"] = growth(q.loc["Diluted EPS"], 1), growth(q.loc["Diluted EPS"], 4)
            nrow = next((r for r in ("Net Income", "Net Income Common Stockholders") if r in q.index), None)
            if nrow:
                ni = q.loc[nrow].dropna()
                if len(ni):
                    out["niQ"] = float(ni.iloc[0])
                    out["niPrev"] = float(ni.iloc[1]) if len(ni) > 1 else nan
                    out["niAgo"] = float(ni.iloc[4]) if len(ni) > 4 else nan
                    ago, prev = out["niAgo"], out["niPrev"]
                    out["qPos"] = int(len(ni) >= 4 and (ni > 0).all())
                    out["qN"], out["qP"] = int(len(ni)), int((ni > 0).sum())
                    out["athProfit"] = int(len(ni) >= 4 and ni.iloc[0] > 0 and ni.iloc[0] >= ni.max())
                    out["turnaround"] = int(ni.iloc[0] > 0 and ((ago == ago and ago <= 0) or (prev == prev and prev <= 0)
                                                               or (ago == ago and ago > 0 and ni.iloc[0] >= 3 * ago)))
        a = t.income_stmt
        if a is not None and not a.empty:
            a = a[sorted(a.columns, reverse=True)]
            if "Diluted EPS" in a.index:
                out["epsA"] = growth(a.loc["Diluted EPS"], 1)
            arow = next((r for r in ("Net Income", "Net Income Common Stockholders") if r in a.index), None)
            if arow:
                an = a.loc[arow].dropna()
                out["aPos"] = int(len(an) >= 3 and (an > 0).all())
                out["aN"], out["aP"] = int(len(an)), int((an > 0).sum())
            rrow = next((r for r in ("Total Revenue", "Operating Revenue", "Revenue") if r in a.index), None)
            if rrow:
                rv = a.loc[rrow].dropna()
                if len(rv) >= 2 and rv.iloc[-1] > 0 and rv.iloc[0] > 0:
                    out["revCagr"] = round(float((rv.iloc[0] / rv.iloc[-1]) ** (1 / (len(rv) - 1)) - 1) * 100, 1)
        info = t.info or {}
        for k, ik in (("revY", "revenueGrowth"), ("epsY", "earningsQuarterlyGrowth")):  # fallback when Yahoo lacks 5 quarters
            g = info.get(ik)
            if not out[k] and g is not None and g == g:
                out[k] = round(float(g) * 100, 1)
        for k, ik, mult in (("de", "debtToEquity", 1), ("opm", "operatingMargins", 100),
                            ("insiders", "heldPercentInsiders", 100), ("inst", "heldPercentInstitutions", 100)):
            v = info.get(ik)
            if v is not None and v == v:
                out[k] = round(float(v) * mult, 1)
        out["fcf"] = int((info.get("freeCashflow") or 0) > 0)
        roe = info.get("returnOnEquity")
        out["roe"] = round(float(roe) * 100, 1) if roe else 0.0
        out["industry"], out["sector"] = str(info.get("industry") or ""), str(info.get("sector") or "")
        out["name"] = str(info.get("longName") or info.get("shortName") or "")
        hh = t.history(period="max", auto_adjust=False)["High"].dropna()
        out["ath"] = float(hh.max())
        ix = hh.idxmax(); out["athAge"] = float((pd.Timestamp.now(tz=getattr(ix, "tzinfo", None)) - ix).days)
    except Exception as e:
        print(f"  fundamentals failed for {sym}: {type(e).__name__}")
    return out


def load_themes():
    p = "themes.csv"
    if not os.path.exists(p):
        pd.DataFrame(THEMES, columns=["keyword", "theme", "scheme"]).to_csv(p, index=False)
    t = pd.read_csv(p).fillna("")
    return [(str(r.keyword).lower(), str(r.theme), str(r.scheme)) for r in t.itertuples() if str(r.keyword)]


def theme_of(text, themes):
    x = text.lower()
    for k, th, sc in themes:
        if k in x:
            return f"{th} | {sc}"
    return ""


def _trend(df, a, mkt_up):
    d = df.copy()
    d["d52"] = (d.h52 - d.ltp) / d.h52 * 100; d["dath"] = (d.ath - d.ltp) / d.ath * 100
    m = [(d.ltp > d.sma150) & (d.ltp > d.sma200), d.sma150 > d.sma200, d.sma200 > d.sma200ago,
         (d.sma50 > d.sma150) & (d.sma50 > d.sma200), d.ltp > d.sma50, d.ltp >= 1.3 * d.low52, d.d52 <= 25, d.rsr >= 70]
    d["mm"] = sum(x.astype(int) for x in m)
    c = [d.epsY >= 25, (d.epsA >= 25) & (d.roe >= 17), d.d52 <= 5, d.volx >= 1.5, d.rsr >= 80, d.instChg > 0]
    d["cs"] = sum(x.astype(int) for x in c) + int(mkt_up)
    d["ready"] = ((d.mm == 8) & (d.d52 <= a.zone) & (d.dath <= a.zone) & (d.rsN > 0) & (d.rsS > 0)).astype(int)
    return d


def gems(df, a, mkt_up):
    """Consistently profitable, financially sound non-large caps. G1 = strict, G2 = relaxed (fewer data points needed)."""
    d = _trend(df, a, mkt_up)
    base = (d.mcap < MCAP_PROXY["Large"]) & (d.vol5 >= a.min_vol) & (d.deliv5 >= 40)
    strict = ((d.qN >= 4) & (d.qP == d.qN) & (d.aN >= 3) & (d.aP == d.aN) & (d.revCagr >= a.gem_cagr) & (d.roe >= a.gem_roe)
              & ((d.de <= a.gem_de) | d.de.isna()) & (d.opm > 0))
    relaxed = ((d.qN >= 3) & (d.qP == d.qN) & (d.aN >= 2) & (d.aP == d.aN) & (d.revCagr.fillna(d.revY) >= a.gem_cagr * 0.67)
               & (d.roe >= a.gem_roe * 0.8) & ((d.de <= a.gem_de * 1.5) | d.de.isna()) & ((d.opm > 0) | d.opm.isna()))
    d["gtier"] = np.where(strict, 1, np.where(relaxed, 2, 0))
    d = d[base & (d.gtier > 0)].copy()
    d["stakeUp"] = d[["promChg", "fiiChg", "diiChg"]].gt(0).sum(axis=1)
    d["quality"] = ((d.revCagr.fillna(d.revY) >= 25) * 10 + (d.roe >= 20) * 10 + (d.de <= 30) * 5 + (d.opm >= 15) * 5 + (d.fcf == 1) * 10
                    + (d.epsY >= 25) * 10 + (d.revY >= 15) * 10 + d.stakeUp * 5 + (d.theme != "") * 5
                    + d.mm * 2 + d.ready * 5 + (d.gtier == 1) * 10).clip(upper=100)
    d["trigger"] = d.h52.round(2); d["stop"] = (d.h52 * (1 - a.stop / 100)).round(2)
    return d.sort_values(["gtier", "ready", "quality"], ascending=[True, False, False])


def breakouts(df, a, mkt_up):
    """Near all-time high with a strong trend and improving profit and EPS. B1 = every rule, B2 = relaxed."""
    d = _trend(df, a, mkt_up)
    d["multi"] = (d.athAge >= a.multi_years * 365).astype(int)
    z = d.dath <= a.ath_zone
    liq = (d.vol5 >= a.min_vol) & (d.deliv5 >= 40)
    tech1 = z & (d.mm == 8) & (d.rsN > 0) & (d.rsS > 0)
    tech2 = z & (d.mm >= 7) & (d.rsN > 0)
    f1 = (d.niQ > 0) & (d.niQ > d.niPrev) & ((d.niQ > d.niAgo) | d.niAgo.isna()) & (d.epsQ > 0) & (d.epsY > 0)
    f2 = (d.niQ > 0) & ((d.niQ > d.niPrev) | (d.niQ > d.niAgo)) & ((d.epsY > 0) | (d.epsQ > 0))
    x = d[tech1 & liq]
    print(f"  ATH funnel: within {a.ath_zone:g}% of ATH {int(z.sum())}, + Trend Template 8/8 {int(tech1.sum())}, + liquid {int((tech1 & liq).sum())}, "
          f"+ profit and EPS improving {int((tech1 & liq & f1).sum())}; relaxed (7/8 rules, looser earnings) {int((tech2 & liq & f2).sum())}")
    print(f"  Earnings checks on the {len(x)} liquid 8/8 stocks: profit>0 {int((x.niQ > 0).sum())}, profit>previous quarter {int((x.niQ > x.niPrev).sum())}, "
          f"profit>year-ago {int((x.niQ > x.niAgo).sum())}, previous-quarter known {int(x.niPrev.notna().sum())}, year-ago known {int(x.niAgo.notna().sum())}, "
          f"EPS QoQ>0 {int((x.epsQ > 0).sum())}, EPS YoY>0 {int((x.epsY > 0).sum())}")
    t1 = tech1 & liq & f1
    t2 = tech2 & liq & f2 & ~t1
    d["btier"] = np.where(t1, 1, np.where(t2, 2, 0))
    d = d[d.btier > 0].copy()
    d["trigger"] = d.ath.round(2); d["stop"] = (d.ath * (1 - a.stop / 100)).round(2)
    d["score"] = ((d.dath <= 3) * 15 + ((d.dath > 3) & (d.dath <= 6)) * 10 + (d.dath > 6) * 5
                  + (d.tight <= 6) * 10 + ((d.tight > 6) & (d.tight <= 9)) * 5 + (d.dry <= 0.9) * 5 + (d.volx >= 1.5) * 5
                  + (d.pattern != "None") * 8 + (d.rsr >= 90) * 10 + ((d.rsr >= 80) & (d.rsr < 90)) * 6
                  + (d.epsY >= 50) * 8 + ((d.epsY >= 25) & (d.epsY < 50)) * 5 + (d.niQ >= 1.2 * d.niPrev) * 5
                  + (d.turnaround == 1) * 4 + (d.athProfit == 1) * 4 + d.multi * 15 + (d.athAge >= 3 * 365) * 5
                  + (d.btier == 1) * 5 + int(mkt_up) * 5).clip(upper=100)
    return d.sort_values(["btier", "multi", "score"], ascending=[True, False, False])


def weekly(df, a, mkt_up):
    """Shortlist: non-large caps, liquid, strong fundamentals; ranked by a setup score. Not a prediction."""
    d = _trend(df, a, mkt_up)
    fund = (d.revY >= a.rev) & ((d.turnaround == 1) | (d.epsY >= a.eps)) & ((d.athProfit == 1) | a.no_ath_profit)
    d = d[(d.mcap < MCAP_PROXY["Large"]) & (d.vol5 >= a.min_vol) & (d.deliv5 >= a.min_deliv) & fund].copy()
    d["score"] = (d.turnaround * 20 + d.athProfit * 10 + (d.epsY >= 200) * 10 + (d.revY >= 50) * 10
                  + (d.theme != "") * 10 + d.mm * 1.5 + d.cs * 1.5 + (d.pattern != "None") * 8
                  + (d.volx >= 1.5) * 5 + d.ready * 5).clip(upper=100).round(1)
    d["trigger"] = d.h52.round(2); d["stop"] = (d.h52 * (1 - a.stop / 100)).round(2)
    return d.sort_values(["ready", "score"], ascending=False)


def report(w, path, mkt_up, last, a, fnote="", g=None, b=None):
    e = html.escape
    rows, prev = "", None
    for r in w.itertuples():
        if r.tier != prev:
            rows += f'<tr><td class="l" colspan="16"><b>{e(TIER_DESC[r.tier])}</b></td></tr>'; prev = r.tier
        flags = " ".join(f for f, ok in (("TURNAROUND", r.turnaround), ("RECORD PROFIT", r.athProfit), ("READY", r.ready)) if ok)
        cr = lambda x: "n/a" if x != x else f"{x / 1e7:,.1f}"
        rows += (f"<tr><td><b>{e(r.sym)}</b><br><span class=mu>{e(str(r.name))[:28]}</span></td><td>{e(CAP_NAME.get(r.mcap, ''))}</td>"
                 f"<td>{r.score}</td><td>{e(flags)}</td><td>{r.ltp}</td><td>{r.trigger}</td><td>{r.stop}</td>"
                 f"<td>{r.revY}</td><td>{r.epsY}</td><td>{cr(r.niQ)} / {cr(r.niAgo)}</td><td>{r.mm}/8</td><td>{r.cs}/7</td>"
                 f"<td>{e(r.pattern)}</td><td>{r.deliv5:.0f}</td><td>{r.vol5:,.0f}</td><td class=l>{e(r.theme)}</td></tr>")
    head = ("Stock,Cap,Score,Flags,LTP,Buy above,Stop,Rev YoY %,EPS YoY %,Net profit Q / year-ago (₹Cr),Trend T,CANSLIM,"
            "Pattern,Deliv 5d %,Vol 5d avg,Theme | scheme").split(",")
    th = "".join(f"<th>{e(h)}</th>" for h in head)
    btable = ""
    if b is not None:
        bhead = ("Stock,Cap,Score,Flags,LTP,% below ATH,Years since ATH,Buy above ATH,Stop,Profit Q / prev Q (\u20b9Cr),"
                 "EPS QoQ / YoY %,Trend T,RS rtg,15d range %,Vol dry-up,Theme | scheme").split(",")
        bth = "".join(f"<th>{e(h)}</th>" for h in bhead)
        crr = lambda x: "n/a" if x != x else f"{x / 1e7:,.1f}"
        brows = ""
        for r in b.itertuples():
            pat = "" if r.pattern == "None" else r.pattern
            fl = " ".join(f for f, ok in (("B1", r.btier == 1), ("B2", r.btier == 2), ("MULTI-YEAR", r.multi), (pat, bool(pat)), ("READY", r.ready)) if ok)
            yrs = "n/a" if r.athAge != r.athAge else f"{r.athAge / 365:.1f}"
            brows += (f"<tr><td><b>{e(r.sym)}</b><br><span class=mu>{e(str(r.name))[:28]}</span></td><td>{e(CAP_NAME.get(r.mcap, ''))}</td>"
                      f"<td>{r.score:.0f}</td><td>{e(fl)}</td><td>{r.ltp}</td><td>{r.dath:.1f}</td><td>{yrs}</td><td>{r.trigger}</td><td>{r.stop}</td>"
                      f"<td>{crr(r.niQ)} / {crr(r.niPrev)}</td><td>{r.epsQ} / {r.epsY}</td><td>{r.mm}/8</td><td>{r.rsr:.0f}</td>"
                      f"<td>{r.tight:.1f}</td><td>{r.dry:.2f}</td><td class=l>{e(r.theme)}</td></tr>")
        btable = (f"<h3>All-time-high breakout watchlist ({len(b)})</h3><div class=mu>Within {a.ath_zone:g}% of the all-time high, all 8 Trend Template rules, "
                  f"relative strength above 0 versus Nifty 500 and sector, latest quarter profit above the previous quarter and the year-ago quarter, EPS up "
                  f"quarter on quarter and year on year. B1 meets every rule; B2 is relaxed (7 of 8 Trend Template rules, profit above the previous or the year-ago quarter, EPS up on either measure). MULTI-YEAR means the previous all-time high is at least {a.multi_years:g} years old. "
                  f"Score ranks breakout readiness (closeness, tight range, volume dry-up, pattern, strength, earnings); it is not a probability. "
                  f"Buy only on a breakout above the all-time high with volume 1.5x average or more.</div>"
                  f"<div class=w><table><tr>{bth}</tr>{brows}</table></div>")
    gtable = ""
    if g is not None:
        ghead = ("Stock,Cap,Quality,Flags,LTP,Buy above,Stop,ROE %,Debt/Eq %,Op margin %,Rev CAGR %,Trend T,"
                 "Stake change P / F / D (pp),Theme | scheme").split(",")
        gth = "".join(f"<th>{e(h)}</th>" for h in ghead)
        na = lambda x: "n/a" if x != x else x
        sg = lambda x: "n/a" if x != x else f"{x:+.1f}"
        grows = ""
        for r in g.itertuples():
            fl = " ".join(f for f, ok in (("G1", r.gtier == 1), ("G2", r.gtier == 2), ("READY", r.ready), ("FCF+", r.fcf)) if ok)
            grows += (f"<tr><td><b>{e(r.sym)}</b><br><span class=mu>{e(str(r.name))[:28]}</span></td><td>{e(CAP_NAME.get(r.mcap, ''))}</td>"
                      f"<td>{r.quality:.0f}</td><td>{e(fl)}</td><td>{r.ltp}</td><td>{r.trigger}</td><td>{r.stop}</td><td>{r.roe}</td>"
                      f"<td>{na(r.de)}</td><td>{na(r.opm)}</td><td>{na(r.revCagr)}</td><td>{r.mm}/8</td>"
                      f"<td>{sg(r.promChg)} / {sg(r.fiiChg)} / {sg(r.diiChg)}</td><td class=l>{e(r.theme)}</td></tr>")
        gtable = (f"<h3>Fundamental gems ({len(g)})</h3><div class=mu>Profitable in every available quarter and year, revenue CAGR, ROE and debt "
                  f"within limits, positive operating margin. Stake change columns (promoter / FII / DII, percentage points) come from "
                  f"holdings.csv; n/a means not filled in. Fill holdings_todo.csv from NSE or BSE shareholding patterns.</div>"
                  f"<div class=w><table><tr>{gth}</tr>{grows}</table></div>")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SwingScan weekly list</title><style>body{{font:14px system-ui,sans-serif;margin:10px;background:#f6f7f9;color:#12161c}}
.w{{overflow-x:auto}}table{{border-collapse:collapse;font-size:12px;white-space:nowrap}}th,td{{padding:5px 7px;border-bottom:1px solid #dfe3e8;text-align:right}}
td:first-child,th:first-child,.l{{text-align:left}}.mu{{color:#5d6673;font-size:11px}}.c{{background:#fff;border:1px solid #dfe3e8;border-radius:8px;padding:8px;margin:8px 0}}
@media(prefers-color-scheme:dark){{body{{background:#07090d;color:#e8ecf1}}.c{{background:#10151c;border-color:#222b36}}th,td{{border-color:#222b36}}}}</style></head><body>
<h2>SwingScan weekly list</h2><div class=mu>Data as of {last:%d %b %Y} | {len(w)} stocks | {fnote} | Market trend (Nifty above 50 &amp; 200 DMA): <b>{'UP' if mkt_up else 'NOT UP'}</b></div>
{btable}<div class=c>Tier A filters (B and C are looser, see the section headings): mid/small/micro caps; 5-day avg volume ≥ {a.min_vol:,}; 5-day avg delivery ≥ {a.min_deliv}%; revenue YoY ≥ {a.rev}%; EPS YoY ≥ {a.eps}% or loss-to-profit turnaround{'' if a.no_ath_profit else '; latest quarter profit is the highest of the quarters available'}.
READY = full Minervini Trend Template and within {a.zone}% of 52-week and all-time high. Buy above = 52-week high pivot; stop = {a.stop}% below it (adjust to your own rules).
Enter only on a breakout with volume at least 1.5x average, and only if the market trend is up.</div>
<div class=w><table><tr>{th}</tr>{rows}</table></div>
{gtable}
<div class="c mu">Education only, not advice. The score ranks setups; it does not predict multibaggers. Theme tags come from the industry name, not from company filings: verify scheme exposure yourself. Profit history uses only the last ~5 quarters Yahoo provides.</div></body></html>"""
    open(path, "w", encoding="utf-8").write(page)


def high52(P, a):
    """Fresh 52-week highs and lows. Strict list: volume, delivery and market cap filters. Near misses: looser volume and delivery.
    ETFs and funds are removed. Market cap comes from Yahoo Finance."""
    Hh = P.pivot(index="date", columns="SYMBOL", values="HIGH_PRICE"); Ll = P.pivot(index="date", columns="SYMBOL", values="LOW_PRICE")
    V = P.pivot(index="date", columns="SYMBOL", values="TTL_TRD_QNTY")
    last = Hh.index[-1]; day = P[P["date"] == last].set_index("SYMBOL").copy(); cache = {}
    try:
        import yfinance as yf
    except ImportError:
        yf = None; print("  yfinance not installed: market cap filter skipped")

    def lookup(sym):
        if sym in cache:
            return cache[sym]
        out = (np.nan, "", "")
        if yf is not None:
            try:
                info = yf.Ticker(sym + ".NS").info or {}
                mc = info.get("marketCap")
                out = (float(mc) / 1e7 if mc else np.nan, str(info.get("longName") or info.get("shortName") or ""), str(info.get("quoteType") or ""))
            except Exception as e:
                print(f"  market cap lookup failed for {sym}: {type(e).__name__}")
            time.sleep(0.4)
        cache[sym] = out; return out

    def fresh(side):
        d = day.copy()
        if side == "high":
            prior = Hh.iloc[-251:-1]; d["prior"] = prior.max().reindex(d.index); m = d.HIGH_PRICE >= d.prior
        else:
            prior = Ll.iloc[-251:-1]; d["prior"] = prior.min().reindex(d.index); m = d.LOW_PRICE <= d.prior
        d["nhist"] = prior.notna().sum().reindex(d.index); d = d[(d.nhist >= 200) & m]; n_all = len(d)
        d = d[~d.index.str.contains("BEES|ETF|LIQUID|GOLD|SILVER", regex=True)]
        d = d[(d.TTL_TRD_QNTY > a.h_vol2) & (d.DELIV_PER > a.h_deliv2)].copy()
        d["strict"] = (d.TTL_TRD_QNTY > a.h_vol) & (d.DELIV_PER > a.h_deliv)
        d["avgvol20"] = V.iloc[-21:-1].mean().reindex(d.index); d["volx"] = d.TTL_TRD_QNTY / d.avgvol20
        d["chg"] = (d.CLOSE_PRICE / d.PREV_CLOSE - 1) * 100; d["turn_cr"] = d.TURNOVER_LACS / 100
        d["extreme"] = d.HIGH_PRICE if side == "high" else d.LOW_PRICE
        d["away"] = ((d.HIGH_PRICE - d.CLOSE_PRICE) / d.HIGH_PRICE * 100) if side == "high" else ((d.CLOSE_PRICE - d.LOW_PRICE) / d.LOW_PRICE * 100)
        print(f"  Fresh 52-week {side}s today: {n_all}; with volume > {a.h_vol2:,} and delivery > {a.h_deliv2:g}%: {len(d)}; strict: {int(d.strict.sum())}")
        look = [lookup(x) for x in d.index]
        d["mcap_cr"] = [x[0] for x in look]; d["name"] = [x[1] for x in look]; d["qtype"] = [x[2] for x in look]
        d = d[~d.qtype.isin(["ETF", "MUTUALFUND", "INDEX"])]
        ok = d[d.strict & (d.mcap_cr >= a.h_mcap)].sort_values("turn_cr", ascending=False)
        near = d[~d.strict & (d.mcap_cr >= a.h_mcap)].sort_values("turn_cr", ascending=False)
        unk = d[d.strict & d.mcap_cr.isna()].sort_values("turn_cr", ascending=False)
        return ok, near, unk, n_all

    hok, hnear, hunk, hn = fresh("high"); lok, lnear, lunk, ln = fresh("low")
    cols = ["name", "CLOSE_PRICE", "chg", "extreme", "prior", "TTL_TRD_QNTY", "volx", "DELIV_PER", "turn_cr", "mcap_cr", "away"]
    os.makedirs(os.path.join(a.outdir, "history"), exist_ok=True)
    for nm, df in (("high52_today", hok), ("high52_near", hnear), ("low52_today", lok), ("low52_near", lnear)):
        df[cols].round(2).to_csv(os.path.join(a.outdir, nm + ".csv"))
    hok[cols].round(2).to_csv(os.path.join(a.outdir, "history", f"high52_{last:%Y%m%d}.csv"))
    lok[cols].round(2).to_csv(os.path.join(a.outdir, "history", f"low52_{last:%Y%m%d}.csv"))
    e = html.escape

    def rows(df):
        out = ""
        for sym, r in df.iterrows():
            mc = "n/a" if r.mcap_cr != r.mcap_cr else f"{r.mcap_cr:,.0f}"
            out += (f"<tr><td><b>{e(sym)}</b><br><span class=mu>{e(str(r['name']))[:30]}</span></td><td>{r.CLOSE_PRICE:g}</td>"
                    f"<td class={'up' if r.chg >= 0 else 'dn'}>{r.chg:+.1f}</td><td>{r.extreme:g}</td><td>{r.prior:g}</td>"
                    f"<td>{r.TTL_TRD_QNTY:,.0f}</td><td>{r.volx:.1f}x</td><td>{r.DELIV_PER:.0f}</td><td>{r.turn_cr:,.1f}</td><td>{mc}</td><td>{r.away:.1f}</td></tr>")
        return out

    def table(df, side):
        lab = ("Day high (new 52W high)", "Previous 52W high", "Close below day high %") if side == "high" else ("Day low (new 52W low)", "Previous 52W low", "Close above day low %")
        th = "".join(f"<th>{h}</th>" for h in ["Stock", "Close", "Chg %", lab[0], lab[1], "Volume", "Vol vs 20d avg", "Delivery %",
                                               "Turnover (\u20b9Cr)", "Mkt cap (\u20b9Cr)", lab[2]])
        return f"<div class=w><table><tr>{th}</tr>{rows(df)}</table></div>"

    def block(title, note, df, side):
        return f"<h3>{title} ({len(df)})</h3><div class=mu>{note}</div>{table(df, side)}"
    strict_note = f"Volume above {a.h_vol:,}, delivery above {a.h_deliv:g}%, market cap above \u20b9{a.h_mcap:g} Cr."
    near_note = f"Market cap above \u20b9{a.h_mcap:g} Cr, volume above {a.h_vol2:,} and delivery above {a.h_deliv2:g}%, but below the strict limits."
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NSE 52-week high and low list</title><style>body{{font:14px system-ui,sans-serif;margin:10px;background:#f6f7f9;color:#12161c}}.w{{overflow-x:auto}}
table{{border-collapse:collapse;font-size:12px;white-space:nowrap}}th,td{{padding:5px 7px;border-bottom:1px solid #dfe3e8;text-align:right}}
td:first-child,th:first-child{{text-align:left}}.mu{{color:#5d6673;font-size:11px}}.up{{color:#0a7d3e}}.dn{{color:#c0262d}}
@media(prefers-color-scheme:dark){{body{{background:#07090d;color:#e8ecf1}}th,td{{border-color:#222b36}}.up{{color:#3ddc84}}.dn{{color:#ff6b6b}}}}</style></head><body>
<h2>NSE 52-week highs and lows</h2><div class=mu>Session {last:%d %b %Y} | fresh 52-week highs on NSE (before any filter): {hn} | fresh 52-week lows: {ln}. ETFs and funds are removed.</div>
<div class=mu>A fresh 52-week high means today's high is at or above the highest high of the previous 250 sessions; a low is the reverse. NSE bhavcopy, prices not adjusted
for splits or bonuses. Market cap comes from Yahoo Finance. Education only, not advice: check the chart and news before trading.</div>
<h2>52-week highs</h2>{block("Strict list", strict_note, hok, "high")}{block("Near misses", near_note, hnear, "high")}
{block("Market cap not found", "Pass the strict volume and delivery filters; check market cap yourself.", hunk, "high") if len(hunk) else ""}
<h2>52-week lows</h2>{block("Strict list", strict_note, lok, "low")}{block("Near misses", near_note, lnear, "low")}
{block("Market cap not found", "Pass the strict volume and delivery filters; check market cap yourself.", lunk, "low") if len(lunk) else ""}
</body></html>"""
    open(os.path.join(a.outdir, "high52.html"), "w", encoding="utf-8").write(page)
    print(f"52-week highs: {len(hok)} strict, {len(hnear)} near; lows: {len(lok)} strict, {len(lnear)} near -> high52.html")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=270, help="trading days of history (need >= 253)")
    ap.add_argument("--no-fund", action="store_true", help="skip Yahoo fundamentals and the weekly list")
    ap.add_argument("--holdings", default="holdings.csv"); ap.add_argument("--out", default="swingscan.csv")
    ap.add_argument("--outdir", default=".", help="folder for the output files (e.g. a OneDrive/Google Drive folder)")
    ap.add_argument("--min-vol", type=int, default=100000); ap.add_argument("--min-deliv", type=float, default=65)
    ap.add_argument("--rev", type=float, default=25, help="min revenue growth YoY %%")
    ap.add_argument("--eps", type=float, default=100, help="min EPS growth YoY %% (100 = EPS doubled)")
    ap.add_argument("--zone", type=float, default=10); ap.add_argument("--stop", type=float, default=8)
    ap.add_argument("--gem-cagr", type=float, default=15, help="gems: min 3-4 year revenue CAGR %%")
    ap.add_argument("--gem-roe", type=float, default=15); ap.add_argument("--gem-de", type=float, default=100, help="gems: max debt/equity %%")
    ap.add_argument("--highs-only", action="store_true", help="daily mode: only the 52-week high list (fast)")
    ap.add_argument("--h-vol", type=int, default=500000, help="highs: minimum day volume")
    ap.add_argument("--h-deliv", type=float, default=50, help="highs: minimum delivery %%")
    ap.add_argument("--h-vol2", type=int, default=250000, help="highs: near-miss minimum day volume")
    ap.add_argument("--h-deliv2", type=float, default=40, help="highs: near-miss minimum delivery %%")
    ap.add_argument("--h-mcap", type=float, default=500, help="highs: minimum market cap in crore rupees")
    ap.add_argument("--ath-zone", type=float, default=10, help="breakouts: max %% below all-time high")
    ap.add_argument("--multi-years", type=float, default=1.5, help="breakouts: previous ATH must be at least this many years old")
    ap.add_argument("--no-ath-profit", action="store_true", help="do not require record quarterly profit")
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)

    print("Downloading NSE daily files (cached after the first run)...")
    days = collect(a.days)
    if len(days) < 210:
        sys.exit(f"Only {len(days)} trading days loaded; need about 210+. Check your connection or NSE access.")
    P = pd.concat([x[0] for x in days]).sort_values("date")
    piv = lambda col: P.pivot(index="date", columns="SYMBOL", values=col)
    C, Hh, Ll, V, Dv = piv("CLOSE_PRICE"), piv("HIGH_PRICE"), piv("LOW_PRICE"), piv("TTL_TRD_QNTY"), piv("DELIV_PER")
    last = C.index[-1]; print("Latest session:", last.date())
    if a.highs_only:
        high52(P, a); return
    I = pd.concat([x[1] for x in days if x[1] is not None]).pivot(index="date", columns="Index Name",
                                                                   values="Closing Index Value").ffill()
    ok = C.columns[(C.notna().sum() >= 200) & C.iloc[-1].notna()]
    C, Hh, Ll, V, Dv = C[ok], Hh[ok], Ll[ok], V[ok], Dv[ok]
    nm = next((n for n in ("nifty 50", "nifty 500") if n in I), None)
    mkt_up = False
    if nm:
        ix = I[nm].dropna()
        mkt_up = bool(len(ix) >= 200 and ix.iloc[-1] > ix.rolling(50).mean().iloc[-1] and ix.iloc[-1] > ix.rolling(200).mean().iloc[-1])
    print("Market trend up (Nifty above 50 and 200 DMA):", mkt_up)

    ret = lambda df, n: df.iloc[-1] / df.iloc[-1 - n] - 1 if len(df) > n else df.iloc[-1] * np.nan
    wr = 0.4 * ret(C, 63) + 0.2 * ret(C, 126) + 0.2 * ret(C, 189) + 0.2 * ret(C, 252)
    rsr = (wr.rank(pct=True) * 98 + 1).round()
    r63 = ret(C, 63) * 100
    n500 = ret(I[["nifty 500"]], 63).iloc[0] * 100 if "nifty 500" in I else 0
    sma = lambda n: C.rolling(n).mean()
    s50, s150, s200, s200ago = sma(50).iloc[-1], sma(150).iloc[-1], sma(200).iloc[-1], sma(200).iloc[-22]

    n500l, n100, mid, small = (index_list(n) for n in ("ind_nifty500list.csv", "ind_nifty100list.csv",
                                                       "ind_niftymidcap150list.csv", "ind_niftysmallcap250list.csv"))
    ind = dict(zip(n500l["Symbol"], n500l["Industry"]))
    big, mids, smalls = set(n100["Symbol"]), set(mid["Symbol"]), set(small["Symbol"])
    cap = lambda s: "Large" if s in big else "Mid" if s in mids else "Small" if s in smalls else "Micro"
    oi = futures_oi(last.date()); fno = set(oi.index) if len(oi) else set()
    day = P[P["date"] == last].set_index("SYMBOL")
    hd = pd.read_csv(a.holdings).set_index("sym") if os.path.exists(a.holdings) else pd.DataFrame()
    for c in ("promChg", "fiiChg", "diiChg", "instChg"):
        if c not in hd:
            hd[c] = np.nan
    hg = lambda c, s: float(pd.to_numeric(hd[c].get(s, np.nan), errors="coerce"))

    def inst_of(s):
        i = hg("instChg", s)
        if i == i:
            return i
        f, d_ = hg("fiiChg", s), hg("diiChg", s)
        return 0.0 if (f != f and d_ != d_) else float(np.nansum([f, d_]))

    rows = []
    for s in ok:
        d = day.loc[s]; sec = ind.get(s, "Other")
        sidx = SECTOR_IDX.get(sec, "nifty 500")
        sret = ret(I[[sidx]], 63).iloc[0] * 100 if sidx in I else n500
        rng = d.HIGH_PRICE - d.LOW_PRICE
        body = abs(d.CLOSE_PRICE - d.OPEN_PRICE) / rng * 100 if rng > 0 and d.CLOSE_PRICE > d.OPEN_PRICE else 0
        pat = pattern(C[s].values[-120:], Hh[s].values[-120:], Ll[s].values[-120:], V[s].values[-120:])
        rows.append(dict(sym=s, sector=str(sec).replace(",", " "), mcap=MCAP_PROXY[cap(s)], ltp=d.CLOSE_PRICE,
                         h52=Hh[s].tail(250).max(), ath=Hh[s].tail(250).max(), vol=d.TTL_TRD_QNTY,
                         deliv=d.DELIV_PER, rsN=r63[s] - n500, rsS=r63[s] - sret, revQ=0, revY=0, epsQ=0, epsY=0,
                         pattern=pat, volx=d.TTL_TRD_QNTY / V[s].iloc[-21:-1].mean(), candle=body,
                         fno=int(s in fno), pchg=(d.CLOSE_PRICE / d.PREV_CLOSE - 1) * 100,
                         oichg=float(oi.loc[s, "oichg"]) if s in fno else 0, turn=d.TURNOVER_LACS / 100,
                         sma50=s50[s], sma150=s150[s], sma200=s200[s], sma200ago=s200ago[s],
                         low52=Ll[s].tail(250).min(), rsr=rsr[s], epsA=0, roe=0, instChg=inst_of(s), promChg=hg("promChg", s), fiiChg=hg("fiiChg", s), diiChg=hg("diiChg", s),
                         vol5=V[s].tail(5).mean(), deliv5=Dv[s].tail(5).mean(),
                         tight=(Hh[s].tail(15).max() - Ll[s].tail(15).min()) / Hh[s].tail(15).max() * 100,
                         dry=V[s].tail(10).mean() / V[s].tail(50).mean()))
    df = pd.DataFrame(rows)
    for k in ("revQ", "revY", "epsQ", "epsY", "epsA", "roe", "instChg", "ath", "niQ", "niPrev", "niAgo", "revCagr", "de", "opm", "insiders", "inst", "athAge"):
        df[k] = df[k].astype(float) if k in df else np.nan
    for k in ("athProfit", "turnaround", "qPos", "aPos", "fcf", "qN", "qP", "aN", "aP"):
        df[k] = 0
    for k in ("industry", "name", "theme"):
        df[k] = ""

    if not a.no_fund:
        themes = load_themes()
        cand = df[(df.rsN > 0) & (df.vol >= a.min_vol) & (df.ltp > df.sma200) & (df.ltp >= 0.75 * df.h52)]
        print(f"Fetching fundamentals for {len(cand)} candidates (cached 7 days)...")
        fp = f"{CACHE}/fund.json"; fc = json.load(open(fp)) if os.path.exists(fp) else {}
        for n, s in enumerate(cand.sym, 1):
            e = fc.get(s)
            if not e or time.time() - e["t"] > 7 * 86400 or "turnaround" not in e["v"] or e["v"].get("ver") != 6:
                e = {"t": time.time(), "v": fundamentals(s)}; fc[s] = e; time.sleep(0.6)
            v = e["v"]; m = df.sym == s
            for k in ("revQ", "revY", "epsQ", "epsY", "epsA", "roe", "niQ", "niPrev", "niAgo"):
                df.loc[m, k] = float(v.get(k, 0) or 0) if k not in ("niQ", "niPrev", "niAgo") else float(v.get(k, np.nan))
            for k in ("athProfit", "turnaround", "qPos", "aPos", "fcf", "qN", "qP", "aN", "aP"):
                df.loc[m, k] = int(v.get(k, 0))
            for k in ("revCagr", "de", "opm", "insiders", "inst", "athAge"):
                x = v.get(k)
                df.loc[m, k] = float(x) if x is not None else np.nan
            for k in ("industry", "name"):
                df.loc[m, k] = str(v.get(k, ""))
            df.loc[m, "theme"] = theme_of(f"{v.get('industry', '')} {v.get('sector', '')} {v.get('name', '')}", themes)
            if v.get("ath") == v.get("ath") and v.get("ath"):
                df.loc[m, "ath"] = max(v["ath"], df.loc[m, "h52"].iloc[0])
            if n % 20 == 0:
                json.dump(fc, open(fp, "w")); print(f"  {n}/{len(cand)}")
        json.dump(fc, open(fp, "w"))
        nl = df.loc[cand.index]; nl = nl[nl.mcap < MCAP_PROXY["Large"]]
        print(f"  Funnel (non-large candidates {len(nl)}): vol5>=50k {int((nl.vol5 >= 50000).sum())}, deliv5>=40 {int((nl.deliv5 >= 40).sum())}, "
              f"revY known {int((nl.revY != 0).sum())}, revY>=10 {int((nl.revY >= 10).sum())}, epsY>=25 {int((nl.epsY >= 25).sum())}, "
              f"turnaround {int((nl.turnaround == 1).sum())}, record profit {int((nl.athProfit == 1).sum())}")
        parts = []
        for tn, ov in TIERS:
            t = weekly(df, argparse.Namespace(**{**vars(a), **ov}), mkt_up); t["tier"] = tn; parts.append(t)
            print(f"  Tier {tn}: {len(t)} stocks")
        w = pd.concat(parts).drop_duplicates("sym", keep="first")
        got = int(((df.industry != "") | df.niQ.notna()).sum())
        fnote = f"fundamentals found for {got} of {len(cand)} candidates"
        w.to_csv(os.path.join(a.outdir, "weekly_list.csv"), index=False)
        gm = gems(df, a, mkt_up)
        gm.to_csv(os.path.join(a.outdir, "gems_list.csv"), index=False)
        pd.DataFrame({"sym": gm.sym, "promChg": "", "fiiChg": "", "diiChg": ""}).to_csv(os.path.join(a.outdir, "holdings_todo.csv"), index=False)
        g0 = df[(df.mcap < MCAP_PROXY["Large"]) & (df.vol5 >= a.min_vol) & (df.deliv5 >= 40) & (df.industry != "")]
        print(f"  Gem funnel ({len(g0)} non-large liquid stocks with data): quarters>=4 {int((g0.qN >= 4).sum())}, all quarters profit "
              f"{int(((g0.qN >= 3) & (g0.qP == g0.qN)).sum())}, years>=3 {int((g0.aN >= 3).sum())}, all years profit "
              f"{int(((g0.aN >= 2) & (g0.aP == g0.aN)).sum())}, revCagr known {int(g0.revCagr.notna().sum())}, revCagr>={a.gem_cagr:g} "
              f"{int((g0.revCagr >= a.gem_cagr).sum())}, roe>={a.gem_roe:g} {int((g0.roe >= a.gem_roe).sum())}, "
              f"debt ok {int(((g0.de <= a.gem_de) | g0.de.isna()).sum())}, op margin>0 {int((g0.opm > 0).sum())}")
        print(f"Gems: {len(gm)} stocks ({int((gm.gtier == 1).sum())} strict, {int(gm.ready.sum())} READY)")
        bk = breakouts(df, a, mkt_up)
        bk.to_csv(os.path.join(a.outdir, "ath_breakouts.csv"), index=False)
        print(f"ATH breakouts: {len(bk)} stocks ({int(bk.multi.sum())} multi-year)")
        report(w, os.path.join(a.outdir, "weekly_report.html"), mkt_up, last, a, fnote, gm, bk)
        print(f"Weekly list: {len(w)} stocks ({int(w.ready.sum())} READY); {fnote}")
    else:
        print("Skipped fundamentals: no weekly list; growth/ROE are 0 in the CSV.")

    out = df[COLS].replace([np.inf, -np.inf], np.nan).fillna(0).round(2)
    out.to_csv(os.path.join(a.outdir, a.out), index=False)
    print(f"Wrote {len(out)} stocks to {os.path.join(a.outdir, a.out)}.")


if __name__ == "__main__":
    main()
