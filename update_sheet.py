import csv
import io
import json
import os
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import gspread
import numpy as np
import pandas as pd
import requests
from google.oauth2.service_account import Credentials

IST = timezone(timedelta(hours=5, minutes=30))
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}


def get_nse_session():
    s = requests.Session()
    s.headers.update(HEADERS)
    try:
        s.get("https://www.nseindia.com", timeout=10)
    except Exception:
        pass
    return s


def fetch_universe(session):
    """Fetch Nifty 500 + F&O symbols and industry sectors."""
    sectors = {}
    universe = set()
    fo_set = set()

    # 1. Nifty 500
    try:
        r = session.get("https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv", timeout=15)
        if r.status_code == 200:
            for row in csv.DictReader(io.StringIO(r.text)):
                sym = (row.get("Symbol") or "").strip().upper()
                ind = (row.get("Industry") or "Other").strip()
                if sym:
                    universe.add(sym)
                    sectors[sym] = ind
    except Exception as e:
        print("Nifty500 fetch warning:", e)

    # 2. F&O Market Lots
    try:
        r = session.get("https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv", timeout=15)
        if r.status_code == 200:
            for line in r.text.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[1].isalpha() and parts[1].isupper():
                    sym = parts[1]
                    if sym not in ("SYMBOL", "NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"):
                        fo_set.add(sym)
                        universe.add(sym)
                        sectors.setdefault(sym, "F&O (Non-Nifty 500)")
    except Exception as e:
        print("F&O list fetch warning:", e)

    return sorted(universe), sectors, fo_set


def fetch_ban_list(session):
    ban = set()
    try:
        r = session.get("https://nsearchives.nseindia.com/content/fo/fo_secban.csv", timeout=15)
        if r.status_code == 200:
            for line in r.text.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[0].isdigit():
                    ban.add(parts[1].upper())
    except Exception as e:
        print("Ban list warning:", e)
    return ban


def fetch_delivery_map(session, lookback_days=10):
    """Fetch latest NSE sec_bhavdata_full CSV for Delivery %."""
    today = datetime.now(IST)
    deliv_5d = defaultdict(list)
    deliv_3m = {}
    latest_date = None

    found_dates = []
    for d in range(0, 75):
        dt = today - timedelta(days=d)
        if dt.weekday() >= 5:
            continue
        ddmmyyyy = dt.strftime("%d%m%Y")
        url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"
        try:
            r = session.get(url, timeout=10)
            if r.status_code == 200 and "SYMBOL" in r.text[:200]:
                if latest_date is None:
                    latest_date = dt.strftime("%Y-%m-%d")
                found_dates.append((dt.strftime("%Y-%m-%d"), r.text))
                if len(found_dates) >= 20:  # Fast 1M rolling average on GitHub Actions
                    break
        except Exception:
            continue

    accum_map = defaultdict(list)
    for idx, (_, txt) in enumerate(found_dates):
        reader = csv.DictReader(io.StringIO(txt))
        for row in reader:
            row = {k.strip(): (v.strip() if v else "") for k, v in row.items() if k}
            if row.get("SERIES") != "EQ":
                continue
            sym = row.get("SYMBOL", "").upper()
            try:
                dp = float(row.get("DELIV_PER", "0") or 0)
            except ValueError:
                dp = 0.0
            if sym and dp > 0:
                accum_map[sym].append(dp)
                if idx < 5:
                    deliv_5d[sym].append(dp)

    for sym, vals in accum_map.items():
        avg_base = float(np.mean(vals)) if vals else 0.0
        avg5 = float(np.mean(deliv_5d[sym])) if deliv_5d[sym] else avg_base
        flag = "NORMAL"
        if avg5 >= avg_base * 1.15 and avg5 >= 40:
            flag = "ACCUMULATION"
        elif avg5 <= avg_base * 0.85 and avg5 <= 30:
            flag = "DISTRIBUTION"
        deliv_3m[sym] = {"avg3m_dp": round(avg_base, 1), "avg5_dp": round(avg5, 1), "deliv_flag": flag}

    return deliv_3m, latest_date or today.strftime("%Y-%m-%d")


def fetch_fo_oi_map(session):
    """Fetch latest NSE F&O BhavCopy zip for OI buildup classification."""
    today = datetime.now(IST)
    fo_map = {}
    for d in range(0, 10):
        dt = today - timedelta(days=d)
        if dt.weekday() >= 5:
            continue
        ymd = dt.strftime("%Y%m%d")
        url = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
        try:
            r = session.get(url, timeout=15)
            if r.status_code == 200 and len(r.content) > 5000:
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    fname = zf.namelist()[0]
                    with zf.open(fname) as f:
                        df = pd.read_csv(f)
                df = df[df["FinInstrmTp"] == "STF"]  # Stock Futures only
                df["ChgOI"] = pd.to_numeric(df["ChngInOpnIntrst"], errors="coerce").fillna(0)
                df["OI"] = pd.to_numeric(df["OpnIntrst"], errors="coerce").fillna(0)
                df["Cls"] = pd.to_numeric(df["ClsPric"], errors="coerce").fillna(0)
                df["Prv"] = pd.to_numeric(df["PrvsClsgPric"], errors="coerce").fillna(0)
                for sym, grp in df.groupby("TckrSymb"):
                    oi_chg = grp["ChgOI"].sum()
                    p_row = grp.sort_values("OI", ascending=False).iloc[0]
                    pchg = (p_row["Cls"] - p_row["Prv"]) if p_row["Prv"] > 0 else 0
                    if pchg >= 0 and oi_chg > 0:
                        b = "LONG BUILDUP"
                    elif pchg >= 0 and oi_chg <= 0:
                        b = "SHORT COVERING"
                    elif pchg < 0 and oi_chg > 0:
                        b = "SHORT BUILDUP"
                    else:
                        b = "LONG UNWINDING"
                    fo_map[str(sym).strip().upper()] = {"buildup": b}
                print(f"F&O OI loaded from {ymd}: {len(fo_map)} symbols")
                break
        except Exception:
            continue
    return fo_map


def fetch_yahoo_ohlcv(sym):
    ticker = "^NSEI" if sym == "^NSEI" else f"{sym}.NS"
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=1y&interval=1d"
    try:
        r = requests.get(url, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=12)
        if r.status_code != 200:
            return sym, None
        res = r.json()["chart"]["result"][0]
        q = res["indicators"]["quote"][0]
        df = pd.DataFrame({
            "open": q["open"], "high": q["high"], "low": q["low"],
            "close": q["close"], "volume": q["volume"],
        }).dropna()
        if len(df) < 60:
            return sym, None
        return sym, df
    except Exception:
        return sym, None


def compute_indicators(df, bench_ret_3m):
    c = df["close"]
    h = df["high"]
    l = df["low"]
    o = df["open"]
    v = df["volume"]

    cl = float(c.iloc[-1])
    op = float(o.iloc[-1])
    hi = float(h.iloc[-1])
    lo = float(l.iloc[-1])
    vol_latest = float(v.iloc[-1])
    vol_3m = float(v.tail(63).mean())
    avg_turn_cr = float((c.tail(20) * v.tail(20)).mean() / 1e7)

    ema20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
    dma50 = float(c.tail(50).mean())
    dma200 = float(c.tail(200).mean()) if len(c) >= 200 else float(c.mean())

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = float((100 - 100 / (1 + rs)).iloc[-1])
    if np.isnan(rsi):
        rsi = 50.0

    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr14 = float(tr.tail(14).mean())
    atr_pct = atr14 / cl if cl > 0 else 0.0

    ret_3m = (cl / float(c.iloc[-63]) - 1) if len(c) >= 63 else 0.0
    ret_6m = (cl / float(c.iloc[-126]) - 1) if len(c) >= 126 else 0.0
    ret_1y = (cl / float(c.iloc[0]) - 1) if len(c) >= 20 else 0.0
    rs_3m = ret_3m - bench_ret_3m

    hi_52w = float(h.tail(252).max())
    dist_52w = (cl - hi_52w) / hi_52w if hi_52w > 0 else 0.0
    swing_lo_10 = float(l.tail(10).min())
    base_depth = (cl - swing_lo_10) / cl if cl > 0 else 0.05

    rng = hi - lo
    close_pos = (cl - lo) / rng if rng > 0 else 0.5
    upper_wick = (hi - max(op, cl)) / rng if rng > 0 else 0.0
    vr = vol_latest / vol_3m if vol_3m > 0 else 0.0
    vcp = (base_depth <= 0.08 and atr_pct <= 0.035)
    retest = (cl > ema20 and float(l.tail(3).min()) <= ema20 * 1.015)

    return {
        "op": round(op, 2), "hi": round(hi, 2), "lo": round(lo, 2), "cl": round(cl, 2),
        "ema20": round(ema20, 2), "dma50": round(dma50, 2), "dma200": round(dma200, 2),
        "rsi": round(rsi, 1), "atr14": round(atr14, 2), "avg_turn_cr": round(avg_turn_cr, 2),
        "ret_3m": round(ret_3m, 4), "ret_6m": round(ret_6m, 4), "ret_1y": round(ret_1y, 4),
        "rs_3m": round(rs_3m, 4), "dist_52w": round(dist_52w, 4),
        "vr": round(vr, 2), "cpos": round(close_pos, 2), "uwick": round(upper_wick, 2),
        "vcp": "YES" if vcp else "NO", "retest": "YES" if retest else "NO",
        "sl_long": round(max(cl - 1.25 * atr14, cl * 0.965), 2),
        "sl_short": round(min(cl + 1.25 * atr14, cl * 1.035), 2),
        "is_dn_dom": (cl < dma50 and dma50 < dma200 and rs_3m < 0),
    }


def send_telegram(msg):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": msg, "parse_mode": "HTML"},
            timeout=10,
        )
    except Exception as e:
        print("Telegram warning:", e)


def main():
    gsheet_id = os.environ["GSHEET_ID"].strip()
    creds_json = os.environ["GOOGLE_CREDENTIALS"].strip()
    today_str = datetime.now(IST).strftime("%Y-%m-%d")

    print("1. Connecting to NSE & fetching universe...")
    session = get_nse_session()
    universe, sectors, fo_set = fetch_universe(session)
    ban_set = fetch_ban_list(session)
    deliv_map, deliv_date = fetch_delivery_map(session)
    fo_map = fetch_fo_oi_map(session)
    print(f"Universe: {len(universe)} | Ban: {len(ban_set)} | Deliv date: {deliv_date}")

    print("2. Fetching Nifty 50 & 1Y OHLCV...")
    _, nifty_df = fetch_yahoo_ohlcv("^NSEI")
    bench_ret_3m = 0.0
    if nifty_df is not None and len(nifty_df) >= 63:
        bench_ret_3m = float(nifty_df["close"].iloc[-1] / nifty_df["close"].iloc[-63] - 1)

    ohlc_map = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(fetch_yahoo_ohlcv, sym): sym for sym in universe}
        for fut in as_completed(futs):
            sym, df = fut.result()
            if df is not None:
                ohlc_map[sym] = df

    rows = []
    for sym, df in ohlc_map.items():
        ind = compute_indicators(df, bench_ret_3m)
        if ind["avg_turn_cr"] < 15.0:
            continue
        sec = sectors.get(sym, "Other")
        in_fo = sym in fo_set
        d = deliv_map.get(sym, {"avg3m_dp": 0.0, "avg5_dp": 0.0, "deliv_flag": "NORMAL"})
        buildup = fo_map.get(sym, {}).get("buildup", "CASH" if not in_fo else "N/A")
        is_ban = sym in ban_set
        sc = (
            (30 if (ind["cl"] > ind["ema20"] > ind["dma50"] > ind["dma200"]) else (15 if ind["cl"] > ind["dma50"] > ind["dma200"] else 0))
            + (20 if ind["rs_3m"] > 0.05 else (10 if ind["rs_3m"] > 0 else 0))
            + (15 if ind["vr"] >= 1.0 else (7 if ind["vr"] >= 0.8 else 0))
            + (15 if d["deliv_flag"] == "ACCUMULATION" else (6 if d["deliv_flag"] == "NORMAL" else 0))
            + (10 if buildup in ("LONG BUILDUP", "SHORT COVERING") else (4 if not in_fo else 0))
            + (5 if ind["vcp"] == "YES" else 0) + (5 if ind["retest"] == "YES" else 0)
        )
        rows.append({"sym": sym, "sector": sec, "in_fo": in_fo, "ban": "BAN" if is_ban else "OK",
                     "d": d, "buildup": buildup, "sc": min(100, sc), **ind})

    sec_rets = defaultdict(list)
    for x in rows:
        sec_rets[x["sector"]].append(x["ret_3m"])
    sec_ranked = sorted({k: sum(v) / len(v) for k, v in sec_rets.items()}.items(), key=lambda z: -z[1])
    sec_rank = {k: i + 1 for i, (k, _) in enumerate(sec_ranked)}
    rows.sort(key=lambda x: (-x["sc"], -abs(x["rs_3m"])))
    print(f"Liquid stocks >= 15 Cr: {len(rows)} | Sectors: {len(sec_ranked)}")

    print("3. Updating Google Sheet in-place (preserving formulas & 5_TRADE_LOG)...")
    creds_dict = json.loads(creds_json)
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
    gc = gspread.authorize(creds)
    sh = gc.open_by_key(gsheet_id)

    ws_sc = sh.worksheet("3_SCANNER_477")
    ws_ss = sh.worksheet("4_SECTOR_STRENGTH")
    sec_last_r = len(sec_ranked) + 3
    last_r = len(rows) + 3

    # Update row 2 metadata safely
    ws_sc.update(values=[[len(rows)], ], range_name="B2")
    ws_sc.update(values=[[deliv_date]], range_name="N2")
    ws_sc.update(values=[[today_str]], range_name="P2")

    # Build batch rows for 3_SCANNER_477!A4:AU{last_r}
    grid = []
    for idx, s in enumerate(rows):
        r = idx + 4
        d = s["d"]
        d_lbl = "ACCUM" if d["deliv_flag"] == "ACCUMULATION" else ("DISTRIB" if d["deliv_flag"] == "DISTRIBUTION" else "NORMAL")
        deliv_txt = f"{d_lbl} ({d['avg5_dp']:.0f}% vs {d['avg3m_dp']:.0f}%)"
        vol_txt = f"{'EXPLODE' if s['vr'] >= 1.8 else ('HIGH' if s['vr'] >= 1.25 else ('OK' if s['vr'] >= 0.85 else 'DRY'))} ({s['vr']:.2f}x)"
        sl_val = s["sl_short"] if s["is_dn_dom"] else s["sl_long"]
        note = f"{s['buildup']} | Sec#{sec_rank.get(s['sector'],99)} | RS {s['rs_3m']*100:+.1f}%" + (" | VCP" if s["vcp"] == "YES" else "") + (" | Retest" if s["retest"] == "YES" else "")

        grid.append([
            s["sym"], s["sector"],
            f'=IF(G{r}="PURE UPTREND",IF(AU{r}="BULLISH","BULL ALIGN ✓",IF(AU{r}="BEARISH","AGAINST SEC !","BULL NEUTRAL")),IF(G{r}="PURE DOWNTREND",IF(AU{r}="BEARISH","BEAR ALIGN ✓",IF(AU{r}="BULLISH","COUNTER !","BEAR NEUTRAL")),"SEC: "&AU{r}))',
            f'=IFERROR(GOOGLEFINANCE(T{r},"price"),X{r})',
            f'=IF(G{r}="PURE DOWNTREND",W{r},V{r})',
            f'=IF(G{r}="PURE DOWNTREND",ROUND(X{r}*(1-1_SWING_BUY!$F$2),2),ROUND(X{r}*(1+1_SWING_BUY!$F$2),2))',
            f'=IF(AN{r}="BAN","BLOCKED-BAN",IF(AND(D{r}>Y{r},Y{r}>=Z{r}*1.005,Z{r}>=AA{r}*1.015,AD{r}>0.03,AE{r}>0.05,AF{r}>0,AC{r}>0,AG{r}>=-0.2,AB{r}>=50,AB{r}<=72,AH{r}>=0.85,AJ{r}<0.4,AL{r}<>"SHORT BUILDUP"),"PURE UPTREND",IF(AND(D{r}<Y{r},Y{r}<=Z{r}*0.995,Z{r}<=AA{r}*0.985,AD{r}<-0.03,AE{r}<-0.02,AC{r}<0,AG{r}<=-0.15,AB{r}>=28,AB{r}<=50,AH{r}>=0.85,AI{r}<=0.4,AL{r}<>"LONG BUILDUP"),"PURE DOWNTREND","FILTERED OUT")))',
            deliv_txt, vol_txt,
            f'=IF(1_SWING_BUY!$N$2<=0,"HEAT FULL (3%)",IF(G{r}="PURE UPTREND",IF(IFERROR((U{r}-X{r})/X{r},0)>1_SWING_BUY!$F$2,"SKIP-GAP",IF(AND(AS{r}<=0.06,AH{r}>=1,AB{r}<=68,AJ{r}<0.3,L{r}<=0.035,AU{r}="BULLISH"),"A+ SWING+SEC",IF(AND(AS{r}<=0.06,AH{r}>=1,AB{r}<=68,AJ{r}<0.3,L{r}<=0.035,AU{r}<>"BEARISH"),"A+ SWING BUY",IF(AU{r}="BEARISH","WAIT (SEC BEAR)",IF(L{r}<=0.04,"SWING BUY","PRE-BO WATCH"))))),IF(G{r}="PURE DOWNTREND","EXIT/AVOID","WAIT")))',
            sl_val,
            f'=IFERROR(ABS(D{r}-K{r})/D{r},0)',
            f'=IF(G{r}="PURE DOWNTREND",ROUND(D{r}-2*MAX(K{r}-D{r},D{r}*0.01),2),ROUND(D{r}+2*MAX(D{r}-K{r},D{r}*0.01),2))',
            f'=IF(G{r}="PURE DOWNTREND",ROUND(D{r}-2.5*MAX(K{r}-D{r},D{r}*0.01),2),ROUND(D{r}+2.5*MAX(D{r}-K{r},D{r}*0.01),2))',
            f'=IF(G{r}="PURE DOWNTREND",ROUND(D{r}-3*MAX(K{r}-D{r},D{r}*0.01),2),ROUND(D{r}+3*MAX(D{r}-K{r},D{r}*0.01),2))',
            f'=IFERROR(INT((1_SWING_BUY!$B$2*1_SWING_BUY!$D$2)/MAX(ABS(D{r}-K{r}),D{r}*0.01)),0)',
            f'=IF(COUNTIFS(5_TRADE_LOG!$M$4:$M$53,"OPEN",5_TRADE_LOG!$C$4:$C$53,B{r})>=2,"FULL (2/2)","OK ("&COUNTIFS(5_TRADE_LOG!$M$4:$M$53,"OPEN",5_TRADE_LOG!$C$4:$C$53,B{r})&"/2)")',
            note,
            f'=IF(AND(G{r}="PURE UPTREND",D{r}>=V{r},D{r}>=U{r},IFERROR((U{r}-X{r})/X{r},0)<=1_SWING_BUY!$F$2,AU{r}<>"BEARISH"),IF(AU{r}="BULLISH","INTRA BUY+SEC","INTRA BUY"),IF(AND(G{r}="PURE DOWNTREND",AO{r}="YES",D{r}<=W{r},D{r}<=U{r},IFERROR((U{r}-X{r})/X{r},0)>=-1_SWING_BUY!$F$2,AU{r}<>"BULLISH"),IF(AU{r}="BEARISH","INTRA SELL+SEC","INTRA SELL"),"WAIT"))',
            f'="NSE:"&A{r}',
            f'=IFERROR(GOOGLEFINANCE(T{r},"priceopen"),D{r})',
            s["hi"], s["lo"], s["cl"], s["ema20"], s["dma50"], s["dma200"],
            s["rsi"], s["rs_3m"], s["ret_3m"], s["ret_6m"], s["ret_1y"], s["dist_52w"],
            s["vr"], s["cpos"], s["uwick"], d["deliv_flag"], s["buildup"], "NONE",
            s["ban"], "YES" if s["in_fo"] else "NO", s["vcp"], s["retest"], sec_rank.get(s["sector"], 99),
            f'=IFERROR((D{r}-Y{r})/Y{r},0)',
            f'=IFERROR((D{r}-X{r})/X{r},0)',
            f'=IFERROR(INDEX(4_SECTOR_STRENGTH!$J$4:$J${sec_last_r},MATCH(B{r},4_SECTOR_STRENGTH!$B$4:$B${sec_last_r},0)),"NEUTRAL")',
        ])

    ws_sc.batch_clear([f"A4:AU550"])
    ws_sc.update(values=grid, range_name=f"A4:AU{last_r}", value_input_option="USER_ENTERED")

    # Update 4_SECTOR_STRENGTH!A4:J{sec_last_r}
    sec_grid = []
    for idx, (sec_name, avg_r) in enumerate(sec_ranked, start=1):
        r = idx + 3
        sec_grid.append([
            idx, sec_name, round(avg_r, 4),
            f'=IFERROR(AVERAGEIF(3_SCANNER_477!$B$4:$B${last_r},B{r},3_SCANNER_477!$AT$4:$AT${last_r}),0)',
            f'=COUNTIF(3_SCANNER_477!$B$4:$B${last_r},B{r})',
            f'=COUNTIFS(3_SCANNER_477!$B$4:$B${last_r},B{r},3_SCANNER_477!$G$4:$G${last_r},"PURE UPTREND")',
            f'=COUNTIFS(3_SCANNER_477!$B$4:$B${last_r},B{r},3_SCANNER_477!$G$4:$G${last_r},"PURE DOWNTREND")',
            f'=IFERROR((F{r}-G{r})/E{r},0)',
            f'=MAX(0,MIN(100,ROUND(50+IF(C{r}>0.05,15,IF(C{r}>0,8,IF(C{r}<-0.02,-15,-5)))+IF(D{r}>=0.005,15,IF(D{r}>0,8,IF(D{r}<=-0.005,-15,-8)))+(H{r}*100),0)))',
            f'=IF(I{r}>=65,"BULLISH",IF(I{r}<=35,"BEARISH","NEUTRAL"))',
        ])
    ws_ss.update(values=[[round(bench_ret_3m, 4)]], range_name="C3")
    ws_ss.update(values=[[len(rows)]], range_name="E3")
    ws_ss.batch_clear(["A4:J35"])
    ws_ss.update(values=sec_grid, range_name=f"A4:J{sec_last_r}", value_input_option="USER_ENTERED")

    top_secs = ", ".join(f"{k} ({v*100:+.1f}%)" for k, v in sec_ranked[:3])
    send_telegram(
        f"<b>✅ NSE Auto Google Sheet Updated ({today_str})</b>\n"
        f"Liquid: {len(rows)} | Deliv Base: {deliv_date}\n"
        f"F&O Ban ({len(ban_set)}): {', '.join(sorted(ban_set)) or 'None'}\n"
        f"Top Sectors: {top_secs}"
    )
    print("DONE! Google Sheet updated cleanly.")


if __name__ == "__main__":
    main()
