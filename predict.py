
import json
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import collect
import features as F

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE_PATH = os.path.join(BASE_DIR, "model", "bundle.pkl")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
PANEL_CACHE = os.path.join(CACHE_DIR, "market.pkl")
NAMES_CACHE = os.path.join(CACHE_DIR, "names.json")

CACHE_TTL = 3 * 3600
HISTORY_DAYS = 560
CHART_DAYS = 250

class NotTrained(Exception):
    pass

def load_bundle(path=BUNDLE_PATH):
    if not os.path.exists(path):
        raise NotTrained(
            "Модель не обучена.\n\n"
            "Один раз выполните в папке проекта:\n"
            "    python collect.py --from 2015-01-01 --horizon 5\n"
            "    python train.py\n\n"
            "Дальше приложение работает без обучения.")
    with open(path, "rb") as handle:
        return pickle.load(handle)

def ticker_name(ticker, cache):
    if ticker in cache:
        return cache[ticker]
    name = ticker
    try:
        import requests
        response = requests.get(f"https://iss.moex.com/iss/securities/{ticker}.json",
                                params={"iss.meta": "off"}, timeout=12)
        payload = json.loads(response.content.decode("utf-8"))
        for row in payload["description"]["data"]:
            if row[0] == "SHORTNAME" and row[2]:
                name = str(row[2])
                break
    except Exception:
        name = ticker
    cache[ticker] = name
    return name

def load_names():
    if os.path.exists(NAMES_CACHE):
        try:
            with open(NAMES_CACHE, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, json.JSONDecodeError):
            return {}
    return {}

def save_names(names):
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(NAMES_CACHE, "w", encoding="utf-8") as handle:
            json.dump(names, handle, ensure_ascii=False)
    except OSError:
        pass

def _fetch_one(ticker, date_from):
    try:
        prices = collect.get_history(ticker, date_from)
        if prices is None or prices.empty:
            return None
        frame = collect.build_frame(prices)
        return frame
    except Exception:
        return None
    finally:
        collect.close_session()

def build_panel(tickers, days=HISTORY_DAYS, progress=None):
    date_from = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    frames, done = [], 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(_fetch_one, ticker, date_from): ticker for ticker in tickers}
        for future in futures:
            frame = future.result()
            done += 1
            ticker = futures[future]
            if frame is not None and not frame.empty:
                frames.append(frame)
            if progress:
                progress(done, len(tickers), ticker)
    if not frames:
        raise RuntimeError("Биржа не отдала данные. Проверьте интернет и повторите.")
    panel = pd.concat(frames, ignore_index=True)
    return panel.dropna(subset=["close"]).sort_values(["date", "secid"]).reset_index(drop=True)

def _cache_valid(panel_path, tickers, ttl=CACHE_TTL):
    if not os.path.exists(panel_path):
        return False
    try:
        if time.time() - os.path.getmtime(panel_path) > ttl:
            return False
        with open(panel_path, "rb") as handle:
            cached = pickle.load(handle)
        return set(tickers).issubset(set(cached.get("tickers", [])))
    except (OSError, pickle.PickleError, AttributeError):
        return False

def market_panel(tickers, force=False, progress=None):
    tickers = sorted({ticker for ticker in tickers if ticker})
    if not force and _cache_valid(PANEL_CACHE, tickers):
        try:
            with open(PANEL_CACHE, "rb") as handle:
                cached = pickle.load(handle)
            return cached["panel"]
        except (OSError, pickle.PickleError, KeyError):
            pass

    panel = build_panel(tickers, progress=progress)
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(PANEL_CACHE, "wb") as handle:
            pickle.dump({"created": time.time(), "tickers": tickers, "panel": panel}, handle)
    except OSError:
        pass
    return panel

def add_ticker(panel, ticker):
    if ticker in set(panel["secid"]):
        return panel
    frame = _fetch_one(ticker, (datetime.now() - timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d"))
    if frame is None or frame.empty:
        raise LookupError(
            f"Не нашёл «{ticker}» на Московской бирже.\n"
            f"Проверьте тикер: он пишется латиницей, например SBER, GAZP, LKOH.")
    return pd.concat([panel, frame], ignore_index=True).sort_values(["date", "secid"]).reset_index(drop=True)

def spec_of(bundle, horizon=None):
    horizons = bundle.get("horizons") or {}
    if not horizons:
        return bundle
    key = str(int(horizon)) if horizon else str(bundle.get("default_horizon",
                                                          bundle.get("horizon", 5)))
    if key not in horizons:
        key = str(bundle.get("default_horizon", bundle.get("horizon", 5)))
    spec = dict(bundle)
    spec.update(horizons[key])
    return spec

def available_horizons(bundle):
    horizons = bundle.get("horizons") or {}
    values = sorted(int(key) for key in horizons) or [int(bundle.get("horizon", 5))]
    return values

def _probs(bundle, matrix):
    scaled = bundle["scaler"].transform(matrix) if bundle["scaler"] is not None else matrix
    values = bundle["model"].predict_proba(scaled)[:, 1]
    calibrator = bundle.get("calibrator")
    if calibrator is not None and bundle.get("calibrator_kind") == "platt":
        clipped = np.clip(values, 1e-4, 1 - 1e-4)
        logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        values = calibrator.predict_proba(logits)[:, 1]
    return np.clip(values, 0.01, 0.99)

def _prob(bundle, matrix):
    return float(_probs(bundle, matrix)[0])

def contributions(bundle, matrix):
    names = bundle["features"]
    reference = bundle.get("x_reference")
    if reference is None or len(reference) != matrix.shape[1]:
        reference = np.zeros(matrix.shape[1])
    reference = np.asarray(reference, dtype=float)
    probes = np.tile(matrix, (len(names) + 1, 1))
    for index in range(len(names)):
        probes[index + 1, index] = reference[index]
    values = _probs(bundle, probes)
    full = float(values[0])
    per_feature = {name: full - float(values[index + 1]) for index, name in enumerate(names)}

    grouped, labels = {}, {}
    for name, delta in per_feature.items():
        if name.startswith("m_"):
            key, label = "market:" + name[2:], F.label_of(name)
        else:
            for prefix in ("z_", "cs_"):
                if name.startswith(prefix):
                    key = name[len(prefix):]
                    break
            else:
                key = name
            label = F.label_of("z_" + key)
        grouped[key] = grouped.get(key, 0.0) + delta
        labels.setdefault(key, label)
    ranked = sorted(grouped.items(), key=lambda item: abs(item[1]), reverse=True)
    return [(labels[key], value) for key, value in ranked], full

def forecast_of(bundle, matrix):
    scaled = bundle["scaler"].transform(matrix) if bundle["scaler"] is not None else matrix
    levels = bundle.get("quantile_levels", (0.05, 0.5, 0.95))
    models = bundle.get("quantiles")
    if not models:
        return 0.0, -0.05, 0.05
    values = {level: float(model.predict(scaled)[0]) for level, model in zip(levels, models)}
    low, high = values[levels[0]], values[levels[-1]]
    if low > high:
        low, high = high, low
    center = (low + high) / 2
    scale = float((bundle.get("quantile_metrics") or {}).get("band_scale", 1.0))
    low = center - (center - low) * scale
    high = center + (high - center) * scale
    return center, low, high

def verdict(prob, threshold, low, high, days):
    band = f"за {days} дней цена обычно ходит в пределах {low:+.0%} … {high:+.0%}"
    margin = prob - threshold
    if margin >= 0.10:
        return ("Заметный перевес в пользу роста",
                f"Рост вероятнее снижения: {prob:.0%}. Это не обещание, а перевес — "
                f"{band}.", "up")
    if margin >= 0.04:
        return ("Слабый перевес в пользу роста",
                f"Рост чуть вероятнее обычного ({prob:.0%}), но преимущество небольшое: "
                f"{band}.", "warn")
    if margin <= -0.10:
        return ("Перевес в пользу снижения",
                f"Рост маловероятен ({prob:.0%}). На {days} дней бумага выглядит слабее "
                f"рынка.", "down")
    return ("Ясного сигнала нет",
            f"Вероятность роста {prob:.0%} — почти середина шкалы, перевеса нет: {band}.",
            "warn")

def predict(bundle, ticker, panel=None, progress=None, horizon=None):
    ticker = ticker.strip().upper()
    if not ticker:
        raise ValueError("Введите тикер, например SBER")
    spec = spec_of(bundle, horizon)
    if panel is None:
        panel = market_panel(bundle["universe"], progress=progress)
    panel = add_ticker(panel, ticker)

    date, vector, names = F.latest_row(panel, ticker)
    matrix = np.asarray(vector, dtype=float).reshape(1, -1)
    expected = spec["features"]
    if list(names) != list(expected):
        position = {name: index for index, name in enumerate(names)}
        matrix = np.array([[matrix[0, position[name]] if name in position else 0.0
                            for name in expected]])

    prob = _prob(spec, matrix)
    center, low, high = forecast_of(spec, matrix)
    ranked, _ = contributions(spec, matrix)

    rows = panel[panel["secid"] == ticker].sort_values("date")
    last_row = rows.iloc[-1]
    chart = rows.tail(CHART_DAYS)

    names_cache = load_names()
    title, text, tone = verdict(prob, spec["threshold"], low, high, spec["horizon"])
    coverage = (spec.get("quantile_metrics") or {}).get("coverage")

    drivers = []
    for label, value in ranked[:6]:
        points = value * 100
        if abs(points) < 0.5:
            note = "0%"
        elif points > 0:
            note = f"+{points:.0f}%"
        else:
            note = f"{points:.0f}%"
        drivers.append({"label": label, "value": value, "text": note})

    facts = []
    for label, key, formatter, tone_key in (
            ("Цена сейчас", "close", lambda v: f"{v:,.1f} ₽".replace(",", " "), None),
            ("За месяц", "ret_20", lambda v: f"{v:+.1%}", "sign"),
            ("За квартал", "ret_60", lambda v: f"{v:+.1%}", "sign"),
            ("От годового максимума", "drawdown_252", lambda v: f"{v:.0%}", "sign"),
            ("Разброс в день", "vol_20", lambda v: f"{v:.1%}", None),
            ("Оборот в день", "turnover_20", _money, None)):
        value = last_row.get(key)
        if value is None or pd.isna(value):
            continue
        item = {"label": label, "value": formatter(float(value))}
        if tone_key == "sign":
            item["tone"] = "up" if float(value) > 0 else "down"
        facts.append(item)

    return {
        "ticker": ticker,
        "name": ticker_name(ticker, names_cache),
        "date": date,
        "price": float(last_row["close"]),
        "prob": prob,
        "threshold": float(spec["threshold"]),
        "median": center,
        "low": low,
        "high": high,
        "days": int(spec["horizon"]),
        "verdict": {"title": title, "text": text, "tone": tone},
        "drivers": drivers,
        "facts": facts,
        "history": {"dates": list(chart["date"]), "prices": list(chart["close"])},
        "metrics": spec.get("metrics", {}),
        "quantile_metrics": spec.get("quantile_metrics", {}),
        "coverage": coverage,
        "horizons": available_horizons(bundle),
        "trained_at": bundle.get("trained_at", ""),
        "date_to": bundle.get("date_to", ""),
    }

def _money(value):
    if value >= 1e9:
        return f"{value / 1e9:.1f} млрд ₽"
    if value >= 1e6:
        return f"{value / 1e6:.0f} млн ₽"
    return f"{value:,.0f} ₽".replace(",", " ")

def warm_cache(bundle, progress=None):
    market_panel(bundle["universe"], progress=progress)
    names = load_names()
    for ticker in bundle["universe"]:
        ticker_name(ticker, names)
    save_names(names)