#!/usr/bin/env python3
"""Genera data.json (cierre diario) para el Radar Sweet Spot.

Toma data/base.json (fundamentos, nombres, CEDEARs) y refresca precio y
tecnicos con la serie diaria de Yahoo (yfinance). Los fundamentos NO se
tocan: quedan con la fecha de la base. Si un ticker falla, conserva sus
valores viejos; si fallan demasiados, el script termina con error y no se
publica nada.
"""
import json, sys, time, datetime as dt
import numpy as np, pandas as pd, yfinance as yf

BASE, OUT = "data/base.json", "data.json"
MAX_FALLA = 0.30

def rsi(c, n=14):
    d = c.diff(); up = d.clip(lower=0); dn = -d.clip(upper=0)
    ru = up.ewm(alpha=1/n, adjust=False).mean(); rd = dn.ewm(alpha=1/n, adjust=False).mean()
    return float(100 - 100/(1 + ru.iloc[-1]/rd.iloc[-1])) if rd.iloc[-1] else 100.0

def calcular(df):
    df = df.dropna(subset=["Close"])
    if len(df) < 30: return None
    c, v, h = df["Close"], df["Volume"].fillna(0), df["High"]
    r = {"n": int(len(c)), "px": float(c.iloc[-1])}
    r["chg"] = float((c.iloc[-1]/c.iloc[-2]-1)*100)
    r["hi"] = float(h.iloc[-252:].max())
    r["s50"] = float(c.iloc[-50:].mean()) if len(c) >= 50 else None
    r["s200"] = float(c.iloc[-200:].mean()) if len(c) >= 200 else None
    r["rsi"] = rsi(c)
    r["e21"] = float(c.ewm(span=21, adjust=False).mean().iloc[-1])
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    r["macd"] = float(macd.iloc[-1]); r["sig"] = float(macd.ewm(span=9, adjust=False).mean().iloc[-1])
    prev = v.iloc[-31:-1].mean()
    r["rv"] = float(v.iloc[-1]/prev) if prev > 0 else None
    r["rvchg"] = r["chg"]
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    s20 = v.iloc[-20:].sum()
    r["obv"] = float((obv.iloc[-1]-obv.iloc[-21])/s20) if len(c) > 21 and s20 > 0 else None
    sma = c.rolling(20).mean(); w = (4*c.rolling(20).std()/sma).dropna()
    r["bb"] = float(w.iloc[-1]/w.iloc[-252:].median()) if len(w) >= 60 else None
    r["fecha"] = df.index[-1]
    return r

def main():
    base = json.load(open(BASE, encoding="utf-8"))
    activos = base["a"]
    syms = {d["t"]: d["t"].replace(".", "-") for d in activos if d.get("cur") == "USD"}
    tick = list(syms.values()); inv = {v: k for k, v in syms.items()}
    datos = {}
    for i in range(0, len(tick), 40):
        lote = tick[i:i+40]
        for intento in range(3):
            try:
                df = yf.download(lote, period="15mo", interval="1d", group_by="ticker",
                                 auto_adjust=True, progress=False, threads=False)
                break
            except Exception as e:
                print("lote", i, "intento", intento, e, file=sys.stderr); time.sleep(20*(intento+1)); df = None
        if df is None: continue
        for s in lote:
            try:
                sub = df[s] if len(lote) > 1 else df
                r = calcular(sub)
                if r: datos[inv[s]] = r
            except Exception as e:
                print("falla", s, e, file=sys.stderr)
        time.sleep(3)
    falla = 1 - len(datos)/max(len(syms), 1)
    print(f"{len(datos)}/{len(syms)} actualizados ({falla:.0%} fallaron)")
    if falla > MAX_FALLA:
        print("Demasiadas fallas: no se publica nada.", file=sys.stderr); sys.exit(1)
    for d in activos:
        r = datos.get(d["t"])
        if not r: continue
        f = r.pop("fecha")
        d.update(r); d["at"] = f"cierre {f.day}/{f.month}"
    base["gen"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    base["fallaron"] = sorted(set(syms) - set(datos))
    json.dump(base, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

if __name__ == "__main__":
    main()
