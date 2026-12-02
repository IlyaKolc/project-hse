
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

try:
    import requests
    import pandas as pd
except ImportError as exc:
    print(f"Ошибка импорта: {exc}")
    sys.exit(1)

ISS = "http://iss.moex.com/iss"
BOARD = "engines/stock/markets/shares/boards/TQBR"
INDEX = "engines/stock/markets/index/boards/SNDX/securities/IMOEX"
UNIVERSE = "statistics/engines/stock/markets/index/analytics/IMOEX"

HISTORY_COLUMNS = ("TRADEDATE,OPEN,LOW,HIGH,CLOSE,WAPRICE,VOLUME,VALUE,NUMTRADES")

_sessions = threading.local()

def http_session():
    if not hasattr(_sessions, "session"):
        session = requests.Session()
        session.headers["User-Agent"] = "Mozilla/5.0 (student project)"
        _sessions.session = session
    return _sessions.session

def close_session():
    if hasattr(_sessions, "session"):
        _sessions.session.close()
        del _sessions.session

def emit(ticker, state, detail=""):
    print("PROGRESS:" + json.dumps({"ticker": ticker, "state": state, "detail": detail},
                                   ensure_ascii=False), flush=True)

def fetch_json(url, params, attempts=4):
    last = None
    for attempt in range(attempts):
        try:
            response = http_session().get(url, params=params, timeout=20)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.SSLError:
            raise
        except Exception as exc:
            last = exc
            time.sleep(0.3 * (attempt + 1))
    raise last

def iss_table(path, block, params=None, paged=True):
    params = dict(params or {}, **{"iss.meta": "off"})
    rows, cols, start = [], None, 0
    while True:
        params["start"] = start
        part = fetch_json(f"{ISS}/{path}.json", params)[block]
        cols = part["columns"]
        if not part["data"]:
            break
        rows += part["data"]
        start += len(part["data"])
        time.sleep(0.04)
        if not paged:
            break
    return pd.DataFrame(rows, columns=cols)

def get_universe(limit=60, min_weight=0.0):
    data = iss_table(UNIVERSE, "analytics", {"limit": 100, "tradedate": ""}, paged=False)
    if data.empty:
        return []
    data = data.drop_duplicates("secids")
    data["weight"] = pd.to_numeric(data["weight"], errors="coerce").fillna(0.0)
    data = data[data["weight"] >= min_weight].sort_values("weight", ascending=False)
    return data["secids"].head(limit).tolist()

def get_history(secid, date_from):
    frame = iss_table(f"history/{BOARD}/securities/{secid}", "history",
                      {"from": date_from, "history.columns": HISTORY_COLUMNS})
    frame["secid"] = secid
    frame["TRADEDATE"] = pd.to_datetime(frame["TRADEDATE"], errors="coerce")
    frame = frame.dropna(subset=["TRADEDATE"])
    frame = frame.drop_duplicates(subset=["TRADEDATE"], keep="last")
    return frame

def get_benchmark(date_from):
    frame = iss_table(f"history/{INDEX}", "history",
                      {"from": date_from, "history.columns": "TRADEDATE,CLOSE"})
    frame["TRADEDATE"] = pd.to_datetime(frame["TRADEDATE"])
    return frame.dropna().set_index("TRADEDATE")["CLOSE"].sort_index()

def price_features(px):
    px = px.dropna(subset=["CLOSE"]).sort_values("TRADEDATE").reset_index(drop=True)
    close = pd.to_numeric(px["CLOSE"], errors="coerce").astype(float)
    ret = close.pct_change()

    def numeric(column):
        if column not in px:
            return pd.Series([float("nan")] * len(px))
        return pd.to_numeric(px[column], errors="coerce").astype(float)

    high, low = numeric("HIGH"), numeric("LOW")
    open_ = numeric("OPEN")
    waprice, volume, value = numeric("WAPRICE"), numeric("VOLUME"), numeric("VALUE")
    trades = numeric("NUMTRADES")

    f = pd.DataFrame({"date": pd.to_datetime(px["TRADEDATE"]),
                      "secid": px.get("secid"), "close": close})
    f["ret_1"] = ret
    f["ret_5"] = close.pct_change(5)
    f["ret_20"] = close.pct_change(20)
    f["ret_60"] = close.pct_change(60)
    f["ret_120"] = close.pct_change(120)
    f["vol_5"] = ret.rolling(5).std()
    f["vol_20"] = ret.rolling(20).std()
    f["vol_60"] = ret.rolling(60).std()
    f["vol_ratio"] = f["vol_5"] / f["vol_20"]
    f["sma_ratio_20"] = close / close.rolling(20).mean() - 1
    f["sma_ratio_50"] = close / close.rolling(50).mean() - 1
    f["sma_ratio_200"] = close / close.rolling(200, min_periods=60).mean() - 1
    f["drawdown_252"] = close / close.rolling(252, min_periods=60).max() - 1
    f["turnover_5"] = value.rolling(5).mean()
    f["turnover_20"] = value.rolling(20).mean()
    f["turnover_ratio"] = f["turnover_5"] / f["turnover_20"]
    f["trades_ratio"] = trades / trades.rolling(20).mean()
    f["volume_ratio"] = volume / volume.rolling(20).mean()
    day_range = (high - low) / close
    f["range_20"] = day_range.rolling(20).mean()
    f["range_z"] = day_range / day_range.rolling(60).mean()
    span = (high - low).replace(0.0, float("nan"))
    f["close_pos_10"] = ((close - low) / span).rolling(10).mean()
    f["gap_5"] = ((open_ - close.shift(1)) / close.shift(1)).rolling(5).mean()
    f["wap_gap"] = waprice / close - 1
    f["value_z"] = (value - value.rolling(60).mean()) / value.rolling(60).std()
    return f

def build_frame(px, horizons=None, bench=None):
    frame = price_features(px)
    if not horizons:
        return frame
    if isinstance(horizons, int):
        horizons = (horizons,)
    close = frame["close"]
    single = len(horizons) == 1
    for horizon in horizons:
        suffix = "" if single else f"_{horizon}"
        frame["fwd_ret" + suffix] = close.shift(-horizon) / close - 1
        if bench is not None and len(bench):
            forward = bench.shift(-horizon) / bench - 1
            frame["fwd_excess" + suffix] = frame["fwd_ret" + suffix] - frame["date"].map(forward)
        else:
            frame["fwd_excess" + suffix] = frame["fwd_ret" + suffix]
        known = frame["fwd_excess" + suffix].notna()
        frame["target" + suffix] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
        frame.loc[known, "target" + suffix] = (
            frame.loc[known, "fwd_excess" + suffix] > 0).astype("Int64")
    return frame

def collect_ticker(secid, date_from, bench, horizons, min_rows=300):
    emit(secid, "loading")
    try:
        px = get_history(secid, date_from)
        if px.empty or len(px) < min_rows:
            emit(secid, "empty", f"строк {len(px)}")
            return None
        frame = build_frame(px, horizons, bench)
        frame = frame.dropna(subset=["close", "ret_60", "vol_20",
                                     "turnover_20", "sma_ratio_20"])
        if len(frame) < min_rows:
            emit(secid, "empty", f"строк {len(frame)}")
            return None
        emit(secid, "done", str(len(frame)))
        return frame
    except Exception as exc:
        emit(secid, "error", str(exc))
        return None
    finally:
        close_session()

def write_dataset(data, path, meta):
    folder = os.path.dirname(os.path.abspath(path)) or "."
    temp_path = os.path.join(folder, f".{os.path.basename(path)}.tmp")
    with open(temp_path, "w", encoding="utf-8", newline="") as handle:
        handle.write("# " + json.dumps(meta, ensure_ascii=False) + "\n")
        data.to_csv(handle, index=False)
    for attempt in range(6):
        try:
            os.replace(temp_path, path)
            return path, None
        except PermissionError:
            time.sleep(0.7 * (attempt + 1))
    alternative = os.path.join(folder, f"{os.path.splitext(os.path.basename(path))[0]}_new.csv")
    try:
        os.replace(temp_path, alternative)
        return alternative, "original_locked"
    except OSError:
        os.remove(temp_path)
        raise

def parse_horizons(value):
    if not value:
        return None
    try:
        result = tuple(sorted({int(part) for part in value.replace(" ", "").split(",") if part}))
    except ValueError:
        raise argparse.ArgumentTypeError("сроки задаются числами через запятую, например 5,20,60")
    if not result or min(result) < 1 or max(result) > 250:
        raise argparse.ArgumentTypeError("сроки должны быть от 1 до 250 торговых дней")
    return result

def parse_tickers(value):
    tickers = list(dict.fromkeys(item.strip().upper()
                                 for item in re.split(r"[,;\s]+", value) if item.strip()))
    if not tickers or any(not re.fullmatch(r"[A-Z0-9_-]{1,20}", item) for item in tickers):
        raise argparse.ArgumentTypeError("Укажите тикеры латиницей через запятую, например SBER,GAZP")
    return tickers

def parse_date(value):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise argparse.ArgumentTypeError("Дата должна быть в формате ГГГГ-ММ-ДД")
    try:
        pd.Timestamp(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Некорректная дата") from exc
    return value

def main():
    parser = argparse.ArgumentParser(description="Сбор датасета с MOEX ISS")
    parser.add_argument("--from", dest="date_from", type=parse_date, default="2015-01-01")
    parser.add_argument("--horizon", type=int, default=5,
                        help="на сколько торговых дней вперёд считается метка (по умолчанию 5)")
    parser.add_argument("--horizons", type=parse_horizons, default=None,
                        help="несколько сроков сразу, через запятую: 5,20,60 — "
                             "тогда в файле появятся колонки target_5, target_20, target_60")
    parser.add_argument("--tickers", type=parse_tickers, default=None,
                        help="список акций; пусто — весь индекс IMOEX")
    parser.add_argument("--universe-size", type=int, default=50,
                        help="сколько акций брать из индекса (по весу)")
    parser.add_argument("--out", default="DATASET.csv")
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("Горизонт должен быть положительным")
    horizons = tuple(args.horizons or (args.horizon,))

    tickers = args.tickers
    if not tickers:
        try:
            tickers = get_universe(limit=args.universe_size)
            emit("__index__", "done", f"в индексе {len(tickers)} акций")
        except requests.exceptions.SSLError:
            raise
        except Exception as exc:
            emit("__index__", "error", f"состав индекса не получен: {exc}")
            tickers = ["SBER", "GAZP", "LKOH", "GMKN", "ROSN", "NVTK", "TATN", "MTSS",
                       "MGNT", "CHMF", "NLMK", "ALRS", "PLZL", "MOEX", "VTBR"]
    if not tickers:
        print("Не удалось определить список акций.")
        return 1

    try:
        emit("__index__", "loading")
        bench = get_benchmark(args.date_from)
        emit("__index__", "done", str(len(bench)))
    except Exception as exc:
        emit("__index__", "error", str(exc))
        print("Индекс не скачался, метка будет по абсолютной доходности:", exc, flush=True)
        bench = None
    finally:
        close_session()

    started = time.time()
    parts = []
    with ThreadPoolExecutor(max_workers=min(8, len(tickers))) as pool:
        futures = {pool.submit(collect_ticker, ticker, args.date_from, bench, horizons): ticker
                   for ticker in tickers}
        results = {future: future.result() for future in as_completed(futures)}
        parts = [results[future] for future in futures if results[future] is not None
                 and not results[future].empty]

    if not parts:
        print("Нет данных для сохранения. Существующий файл не тронут.")
        return 1

    data = pd.concat(parts, ignore_index=True)
    meta = {
        "horizon": horizons[0],
        "horizons": list(horizons),
        "from": args.date_from,
        "tickers": int(data["secid"].nunique()),
        "rows": int(len(data)),
        "last_date": str(pd.to_datetime(data["date"]).max().date()),
        "benchmark": bool(bench is not None),
        "collected": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        saved_path, problem = write_dataset(data, args.out, meta)
    except OSError as exc:
        print(f"Не удалось записать файл: {exc}")
        return 1
    if problem:
        print(f"Файл {args.out} занят другой программой — сохранил в {saved_path}")
        print("Закройте его (обычно Excel) и запустите сбор ещё раз.", flush=True)
    share = data["target" if "target" in data.columns else "target_%d" % horizons[0]].mean()
    print(f"Готово: {len(data)} строк, {data['secid'].nunique()} акций, "
          f"{time.time() - started:.0f} c, сроки: {', '.join(map(str, horizons))} дн., "
          f"доля «обогнала рынок»: {float(share):.2f}")
    print(f"Файл: {saved_path}")
    return 0

if __name__ == "__main__":
    sys.exit(main())