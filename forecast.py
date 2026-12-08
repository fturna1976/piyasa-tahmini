#!/usr/bin/env python3
"""Günlük piyasa tahmini — Google TimesFM 3.0.

GitHub Actions her gün çalıştırır; sonucu tahmin.json olarak yazar.
Kullanım: python forecast.py tahmin.json
Test için: TIMESFM_CHECKPOINT=/yol/model.pth python forecast.py out.json
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

MODEL_ID = os.environ.get("TIMESFM_CHECKPOINT", "google/timesfm-3.0-pytorch")
HORIZON = 120            # adım; sayfa 5–120 arası seçtirir
MAX_CONTEXT = 2048       # gün
HIST_DAYS = 250          # sayfada gösterilecek geçmiş
BT_HORIZONS = [5, 20, 60]
BT_ORIGINS = 8
OZ_TO_GRAM = 31.1034768
PARAPUSULA = os.environ.get("PARAPUSULA_URL") or "https://raw.githubusercontent.com/fturna1976/parapusula/main/data.json"

ASSETS = [
    # key, ad, birim, kripto mu
    ("usdtry", "Dolar / TL", "₺", False),
    ("eurtry", "Euro / TL", "₺", False),
    ("gram", "Gram Altın", "₺", False),
    ("ons", "Ons Altın", "$", False),
    ("btcusd", "Bitcoin ($)", "$", True),
    ("btctry", "Bitcoin (₺)", "₺", True),
    ("bist", "BIST 100", "", False),
]


# ---------------------------------------------------------------- veri
def yahoo(ticker: str) -> pd.Series:
    import yfinance as yf

    for attempt in range(3):
        try:
            df = yf.download(ticker, period="10y", interval="1d", progress=False, auto_adjust=False)
            if df is not None and not df.empty:
                c = df["Close"]
                if isinstance(c, pd.DataFrame):
                    c = c.iloc[:, 0]
                s = c.dropna().astype(float)
                s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                s = s[~s.index.duplicated(keep="last")]
                if len(s) > 100:
                    return s
        except Exception as e:  # noqa: BLE001
            print(f"  yahoo {ticker} deneme {attempt + 1}: {e}")
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Yahoo verisi yok: {ticker}")


_pp = None


def parapusula(col: int) -> pd.Series:
    """ParaPusula data.json yedeği: [tarih, USD, EUR, BTC₺, gram₺]."""
    global _pp
    if _pp is None:
        with urllib.request.urlopen(PARAPUSULA, timeout=60) as r:
            _pp = json.load(r)["fx"]
    s = pd.Series({pd.Timestamp(row[0]): float(row[col]) for row in _pp if row[col]}).sort_index()
    return s


def first_ok(*fns) -> tuple[pd.Series, str]:
    errs = []
    for name, fn in fns:
        try:
            s = fn()
            s = s[s > 0].dropna()
            if len(s) > 100:
                return s, name
            errs.append(f"{name}: az veri")
        except Exception as e:  # noqa: BLE001
            errs.append(f"{name}: {str(e)[:100]}")
    raise RuntimeError(" | ".join(errs))


def combine(a: pd.Series, b: pd.Series, fn) -> pd.Series:
    df = pd.concat([a.rename("a"), b.rename("b")], axis=1).sort_index()
    df["b"] = df["b"].ffill()
    df = df.loc[a.index].dropna()
    return fn(df["a"], df["b"])


def load_all() -> dict[str, tuple[pd.Series, str]]:
    out: dict[str, tuple[pd.Series, str]] = {}

    def put(key, *fns):
        try:
            out[key] = first_ok(*fns)
            print(f"  {key}: {len(out[key][0])} gün ({out[key][1]})")
        except Exception as e:  # noqa: BLE001
            print(f"  {key}: ATLANDI — {e}")

    put("usdtry", ("Yahoo", lambda: yahoo("USDTRY=X")), ("ParaPusula", lambda: parapusula(1)))
    put("eurtry", ("Yahoo", lambda: yahoo("EURTRY=X")), ("ParaPusula", lambda: parapusula(2)))
    usd = out.get("usdtry", (None,))[0]
    put("ons", ("Yahoo", lambda: yahoo("GC=F")))
    put("gram",
        ("Yahoo", lambda: combine(yahoo("GC=F"), usd, lambda oz, u: oz * u / OZ_TO_GRAM)),
        ("ParaPusula", lambda: parapusula(4)))
    put("btcusd", ("Yahoo", lambda: yahoo("BTC-USD")))
    put("btctry",
        ("Yahoo", lambda: combine(yahoo("BTC-USD"), usd, lambda b, u: b * u)),
        ("ParaPusula", lambda: parapusula(3)))
    put("bist", ("Yahoo", lambda: yahoo("XU100.IS")))
    return out


# ---------------------------------------------------------------- model
def load_model():
    from timesfm3 import TimesFM3Evaluator
    from timesfm3 import ModelConfig

    cfg = ModelConfig(checkpoint_path=MODEL_ID, device="cpu", per_core_batch_size=16)
    return TimesFM3Evaluator(cfg)


def predict(model, contexts: list[np.ndarray], horizon: int):
    outs = list(model.predict_batch([c.astype(np.float32) for c in contexts],
                                    horizon=horizon, return_quantiles=True))
    med = np.stack([np.asarray(o.forecast).reshape(-1)[:horizon] for o in outs])
    qs = []
    for o in outs:
        q = np.asarray(o.quantiles)
        qs.append(q.reshape(-1, q.shape[-1])[:horizon])
    qs = np.stack(qs)
    return med, qs


def backtest(model, v: np.ndarray, h: int) -> dict | None:
    n = len(v)
    origins = [n - h * k for k in range(1, BT_ORIGINS + 1)]
    origins = [o for o in origins if o >= 256]
    if len(origins) < 3:
        return None
    L = min(MAX_CONTEXT, min(origins))
    med, qs = predict(model, [v[o - L:o] for o in origins], h)
    em, en, hit, inside = [], [], 0, 0
    for i, o in enumerate(origins):
        act = v[o:o + h]
        last = v[o - 1]
        em.append(np.mean(np.abs(med[i] - act) / act))
        en.append(np.mean(np.abs(last - act) / act))
        hit += int(np.sign(med[i][-1] - last) == np.sign(act[-1] - last))
        inside += int(qs[i][-1, 0] <= act[-1] <= qs[i][-1, -1])
    return {"n": len(origins), "model": round(float(np.mean(em)) * 100, 2),
            "naive": round(float(np.mean(en)) * 100, 2), "hit": hit, "inside": inside}


def r(x, nd=None):
    a = np.asarray(x, dtype=float)
    if nd is None:
        mag = np.nanmedian(np.abs(a)) if a.size else 1
        nd = 4 if mag < 10 else 2 if mag < 10_000 else 0
    return [round(float(t), nd) for t in a]


def main(path: str):
    t0 = time.time()
    print("Veri çekiliyor…")
    data = load_all()
    print("Model yükleniyor…")
    model = load_model()

    result = {"updated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
              "model": "TimesFM 3.0", "horizon": HORIZON, "assets": []}
    for key, name, unit, crypto in ASSETS:
        if key not in data:
            continue
        s, src = data[key]
        v = s.values.astype(np.float32)
        med, qs = predict(model, [v[-MAX_CONTEXT:]], HORIZON)
        last = s.index[-1]
        if crypto:
            fd = pd.date_range(last + pd.Timedelta(days=1), periods=HORIZON, freq="D")
        else:
            fd = pd.bdate_range(last + pd.Timedelta(days=1), periods=HORIZON)
        bt = {}
        for h in BT_HORIZONS:
            try:
                b = backtest(model, v, h)
                if b:
                    bt[str(h)] = b
            except Exception as e:  # noqa: BLE001
                print(f"  {key} geçmiş testi {h}: {e}")
        hist = s.iloc[-HIST_DAYS:]
        result["assets"].append({
            "key": key, "name": name, "unit": unit, "crypto": crypto, "source": src,
            "context": int(min(len(v), MAX_CONTEXT)),
            "hist": {"d": [d.strftime("%Y-%m-%d") for d in hist.index], "v": r(hist.values)},
            "fc": {"d": [d.strftime("%Y-%m-%d") for d in fd],
                   "q": [r(qs[0][:, j]) for j in range(qs.shape[-1])]},
            "backtest": bt,
        })
        print(f"  {key}: tamam ({len(bt)} geçmiş testi)")

    if not result["assets"]:
        raise SystemExit("Hiçbir varlık için veri alınamadı.")
    result["seconds"] = round(time.time() - t0)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, separators=(",", ":"))
    print(f"Yazıldı: {path} ({os.path.getsize(path) // 1024} KB, {result['seconds']} sn)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tahmin.json")
