import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import predict as P

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="MOEX AI Forecast Terminal", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE_LOCK = threading.Lock()
_REFRESH_LOCK = threading.Lock()
_REFRESHING = False
BUNDLE: dict[str, Any] | None = None
MARKET_PANEL = None
FORECAST_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
CACHE_TTL_SEC = 600


def get_bundle() -> dict[str, Any]:
    global BUNDLE
    if BUNDLE is None:
        try:
            BUNDLE = P.load_bundle()
        except P.NotTrained as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Ошибка загрузки bundle.pkl: {exc}") from exc
    return BUNDLE


def get_panel(force: bool = False):
    global MARKET_PANEL
    bundle = get_bundle()
    with STATE_LOCK:
        if MARKET_PANEL is None or force:
            MARKET_PANEL = P.market_panel(bundle["universe"], force=force)
        return MARKET_PANEL


def build_forecast_corridor(
    last_date_str: str,
    last_price: float,
    horizon: int,
    low_ret: float,
    mid_ret: float,
    high_ret: float,
) -> dict[str, list[dict[str, Any]]]:
    try:
        cur_dt = datetime.strptime(last_date_str[:10], "%Y-%m-%d")
    except ValueError:
        cur_dt = datetime.now()

    target_mid = last_price * (1.0 + mid_ret)
    target_low = last_price * (1.0 + low_ret)
    target_high = last_price * (1.0 + high_ret)

    mid_line = [{"time": last_date_str[:10], "value": round(last_price, 4)}]
    low_line = [{"time": last_date_str[:10], "value": round(last_price, 4)}]
    high_line = [{"time": last_date_str[:10], "value": round(last_price, 4)}]

    steps_added = 0
    while steps_added < horizon:
        cur_dt += timedelta(days=1)
        if cur_dt.weekday() >= 5:
            continue
        steps_added += 1
        alpha = steps_added / horizon
        d_str = cur_dt.strftime("%Y-%m-%d")
        mid_line.append({"time": d_str, "value": round(last_price + (target_mid - last_price) * alpha, 4)})
        low_line.append({"time": d_str, "value": round(last_price + (target_low - last_price) * alpha, 4)})
        high_line.append({"time": d_str, "value": round(last_price + (target_high - last_price) * alpha, 4)})

    return {"mid": mid_line, "low": low_line, "high": high_line}


def flatten_metrics(raw_metrics: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, val in (raw_metrics or {}).items():
        if isinstance(val, (int, float, str, bool)):
            flat[str(key)] = val
        elif isinstance(val, dict):
            for sub_k, sub_v in val.items():
                if isinstance(sub_v, (int, float, str, bool)):
                    flat[f"{key}.{sub_k}"] = sub_v
    return flat


@app.get("/api/meta")
def get_meta() -> dict[str, Any]:
    bundle = get_bundle()
    names = P.load_names()
    universe = sorted(bundle.get("universe", []))
    tickers = []
    changed = False

    for code in universe:
        if code not in names:
            changed = True
        tickers.append({"ticker": code, "name": P.ticker_name(code, names)})

    if changed:
        P.save_names(names)

    horizons = P.available_horizons(bundle)
    default_h = int(bundle.get("default_horizon", bundle.get("horizon", horizons[0])))
    if default_h not in horizons:
        default_h = horizons[0]

    return {
        "tickers": tickers,
        "horizons": horizons,
        "default_horizon": default_h,
        "trained_at": str(bundle.get("trained_at", "")),
        "date_to": str(bundle.get("date_to", "")),
    }


@app.get("/api/forecast/{ticker}")
def get_forecast(
    ticker: str,
    horizon: int | None = Query(None, ge=1, le=60),
    days: int = Query(180, ge=30, le=250),
    force: bool = Query(False),
) -> dict[str, Any]:
    global MARKET_PANEL
    clean_ticker = ticker.strip().upper()
    if not clean_ticker:
        raise HTTPException(status_code=400, detail="Укажите тикер акции, например SBER")

    bundle = get_bundle()
    horizons = P.available_horizons(bundle)
    active_horizon = horizon if (horizon in horizons) else horizons[0]
    cache_key = f"{clean_ticker}:{active_horizon}:{days}"
    now = time.time()

    if not force and cache_key in FORECAST_CACHE:
        ts, cached_payload = FORECAST_CACHE[cache_key]
        if now - ts < CACHE_TTL_SEC:
            return cached_payload

    panel = get_panel(force=force)

    try:
        with STATE_LOCK:
            updated_panel = P.add_ticker(panel, clean_ticker)
            MARKET_PANEL = updated_panel
            raw = P.predict(bundle, clean_ticker, panel=updated_panel, horizon=active_horizon)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка расчёта прогноза: {exc}") from exc

    raw_dates = raw["history"]["dates"]
    raw_prices = raw["history"]["prices"]

    seen_dates = set()
    candles_line = []
    for d, p in zip(raw_dates, raw_prices):
        d_str = str(d)[:10]
        if d_str in seen_dates:
            continue
        seen_dates.add(d_str)
        candles_line.append({"time": d_str, "value": round(float(p), 4)})

    sliced_history = candles_line[-days:] if len(candles_line) > days else candles_line
    last_point = sliced_history[-1]
    corridor = build_forecast_corridor(
        last_date_str=last_point["time"],
        last_price=raw["price"],
        horizon=raw["days"],
        low_ret=raw["low"],
        mid_ret=raw["median"],
        high_ret=raw["high"],
    )

    payload = {
        "ticker": raw["ticker"],
        "name": raw["name"],
        "date": str(raw["date"])[:10],
        "updated_at": datetime.now().strftime("%H:%M:%S"),
        "price": raw["price"],
        "prob": raw["prob"],
        "threshold": raw["threshold"],
        "median": raw["median"],
        "low": raw["low"],
        "high": raw["high"],
        "days": raw["days"],
        "verdict": raw["verdict"],
        "drivers": raw["drivers"],
        "facts": raw["facts"],
        "history": sliced_history,
        "corridor": corridor,
        "metrics": flatten_metrics(raw.get("metrics", {})),
        "quantile_metrics": flatten_metrics(raw.get("quantile_metrics", {})),
        "coverage": raw.get("coverage"),
        "trained_at": str(raw.get("trained_at", "")),
    }

    FORECAST_CACHE[cache_key] = (now, payload)
    return payload


@app.post("/api/refresh")
def refresh_market() -> dict[str, str]:
    global _REFRESHING, MARKET_PANEL
    bundle = get_bundle()

    def _bg_refresh():
        global _REFRESHING, MARKET_PANEL
        try:
            fresh = P.market_panel(bundle["universe"], force=True)
            with STATE_LOCK:
                MARKET_PANEL = fresh
                FORECAST_CACHE.clear()
        except Exception:
            pass
        finally:
            with _REFRESH_LOCK:
                _REFRESHING = False

    with _REFRESH_LOCK:
        if not _REFRESHING:
            _REFRESHING = True
            threading.Thread(target=_bg_refresh, daemon=True).start()

    return {"status": "ok", "updated_at": datetime.now().strftime("%H:%M:%S")}


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Файл static/index.html не найден")
    return FileResponse(str(index_file))