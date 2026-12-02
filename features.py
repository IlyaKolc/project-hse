
import numpy as np
import pandas as pd

RAW_FEATURES = [
    ("ret_1", "Вчерашнее движение", "Изменение цены за прошлый торговый день", "price"),
    ("ret_5", "Движение за неделю", "Изменение цены за 5 торговых дней", "price"),
    ("ret_20", "Движение за месяц", "Изменение цены за 20 торговых дней", "price"),
    ("ret_60", "Движение за квартал", "Изменение цены за 60 торговых дней", "price"),
    ("ret_120", "Движение за полгода", "Изменение цены за 120 торговых дней", "price"),
    ("vol_5", "Короткий разброс", "Разброс дневных движений за неделю", "risk"),
    ("vol_20", "Разброс за месяц", "Разброс дневных движений за месяц", "risk"),
    ("vol_60", "Разброс за квартал", "Разброс дневных движений за квартал", "risk"),
    ("vol_ratio", "Разброс растёт", "Короткий разброс против месячного", "risk"),
    ("sma_ratio_20", "Выше средней 20 дней", "Отклонение от средней цены за 20 дней", "trend"),
    ("sma_ratio_50", "Выше средней 50 дней", "Отклонение от средней цены за 50 дней", "trend"),
    ("sma_ratio_200", "Выше средней за год", "Отклонение от средней цены за 200 дней", "trend"),
    ("drawdown_252", "Просадка от максимума", "Насколько цена ниже годового максимума", "trend"),
    ("turnover_ratio", "Обороты растут", "Недельные обороты против месячных", "flow"),
    ("trades_ratio", "Сделок больше", "Число сделок против обычного", "flow"),
    ("volume_ratio", "Объём больше", "Объём торгов против обычного", "flow"),
    ("range_20", "Дневной размах", "Средний размах дня внутри месяца", "risk"),
    ("range_z", "Размах необычный", "Дневной размах против обычного", "risk"),
    ("close_pos_10", "Закрытие у максимума", "Где закрылся день: у минимума или у максимума", "flow"),
    ("gap_5", "Гэпы на открытии", "Средний разрыв между закрытием и открытием", "flow"),
    ("wap_gap", "Цена против средневзвешенной", "Закрытие против средневзвешенной цены дня", "flow"),
    ("value_z", "Оборот необычный", "Насколько денежный оборот отличается от обычного", "flow"),
]
RAW_KEYS = [key for key, _, _, _ in RAW_FEATURES]
RAW_LABELS = {key: label for key, label, _, _ in RAW_FEATURES}
RAW_HINTS = {key: hint for key, _, hint, _ in RAW_FEATURES}

MARKET_KEYS = ["ret_5", "ret_20", "ret_60", "vol_20", "sma_ratio_50", "drawdown_252"]
MARKET_LABELS = {
    "m_ret_5": "Рынок: неделя",
    "m_ret_20": "Рынок: месяц",
    "m_ret_60": "Рынок: квартал",
    "m_vol_20": "Рынок: разброс",
    "m_sma_ratio_50": "Рынок: выше средней",
    "m_drawdown_252": "Рынок: просадка",
    "m_breadth": "Рынок: ширина",
}

Z_WINDOW = 252
Z_MIN_PERIODS = 60
MIN_UNIVERSE = 3

def feature_names(cross_section=True, market=True):
    names = [f"z_{key}" for key in RAW_KEYS]
    if cross_section:
        names += [f"cs_{key}" for key in RAW_KEYS]
    if market:
        names += [f"m_{key}" for key in MARKET_KEYS] + ["m_breadth"]
    return names

def label_of(name):
    if name in MARKET_LABELS:
        return MARKET_LABELS[name]
    for prefix in ("z_", "cs_"):
        if name.startswith(prefix):
            return RAW_LABELS.get(name[len(prefix):], name)
    return RAW_LABELS.get(name, name)

def hint_of(name):
    return RAW_HINTS.get(name.lstrip("z_cs_") if name.startswith(("z_", "cs_")) else name, "")

def _rolling_z(series, secid, window=Z_WINDOW, min_periods=Z_MIN_PERIODS):
    values = pd.Series(np.asarray(series, dtype=float))
    grouped = values.groupby(pd.Series(np.asarray(secid)).values)
    mean = grouped.transform(lambda part: part.rolling(window, min_periods=min_periods).mean())
    std = grouped.transform(lambda part: part.rolling(window, min_periods=min_periods).std())
    z = (values - mean) / std.replace(0.0, np.nan)
    constant = std.eq(0) & mean.notna()
    if constant.any():
        z = z.mask(constant, 0.0)
    return z.to_numpy(dtype=float)

def build(panel, cross_section=True, market=True):
    panel = panel.sort_values(["date", "secid"]).reset_index(drop=True)
    secid = panel["secid"].to_numpy()
    dates = panel["date"]

    columns, masks = [], []
    for key in RAW_KEYS:
        if key not in panel:
            continue
        raw = pd.to_numeric(panel[key], errors="coerce").astype(float).to_numpy()
        z = _rolling_z(raw, secid)
        columns.append(("z_" + key, np.clip(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0),
                                            -4.0, 4.0)))
        masks.append(np.asarray(pd.notna(z)))

    if cross_section and panel["date"].nunique() > 1 and panel["secid"].nunique() >= MIN_UNIVERSE:
        for key in RAW_KEYS:
            if key not in panel:
                continue
            raw = pd.to_numeric(panel[key], errors="coerce")
            rank = raw.groupby(dates).rank(pct=True)
            columns.append(("cs_" + key, np.nan_to_num(rank.to_numpy(dtype=float), nan=0.5)))
            masks.append(np.asarray(rank.notna()))

    if market:
        keys = [key for key in MARKET_KEYS if key in panel]
        if keys:
            agg = panel.groupby(dates)[keys].mean()
            agg.columns = ["m_" + key for key in keys]
            above = panel.assign(flag=(pd.to_numeric(panel["sma_ratio_50"], errors="coerce") > 0)
                                 .astype(int))
            agg["m_breadth"] = above.groupby(dates)["flag"].transform("mean").groupby(dates).first()
            joined = panel[["date"]].join(agg, on="date")
            for column in agg.columns:
                values = joined[column].to_numpy(dtype=float)
                scale = np.nanstd(values) or 1.0
                columns.append((column, np.clip(np.nan_to_num(values / scale, nan=0.0,
                                                              posinf=0.0, neginf=0.0), -6, 6)))
                masks.append(np.ones(len(panel), dtype=bool))

    matrix = np.column_stack([values for _, values in columns]) if columns else np.zeros((len(panel), 0))
    valid = np.logical_and.reduce(masks) if masks else np.zeros(len(panel), dtype=bool)
    return matrix, valid

def matrix_frame(panel, cross_section=True, market=True):
    matrix, valid = build(panel, cross_section, market)
    names = feature_names(cross_section, market)
    return pd.DataFrame(matrix, columns=names[:matrix.shape[1]]), valid

_BUILD_CACHE = {"key": None, "value": None}

def build_cached(panel, cross_section=True, market=True):
    key = (id(panel), len(panel), str(panel["date"].iloc[-1]) if len(panel) else "",
           panel["secid"].iloc[-1] if len(panel) else "", cross_section, market)
    if _BUILD_CACHE["key"] == key and _BUILD_CACHE["value"] is not None:
        return _BUILD_CACHE["value"]
    value = build(panel, cross_section, market)
    _BUILD_CACHE["key"] = key
    _BUILD_CACHE["value"] = value
    return value

def latest_row(panel, ticker, cross_section=True, market=True):
    matrix, valid = build_cached(panel, cross_section, market)
    names = feature_names(cross_section, market)[:matrix.shape[1]]
    subset = panel.assign(_row=np.arange(len(panel)))
    subset = subset[subset["secid"] == ticker]
    subset = subset[valid[subset["_row"].to_numpy()]]
    if subset.empty:
        if ticker not in set(panel["secid"]):
            raise ValueError(f"Бумаги {ticker} нет на бирже — проверьте тикер")
        raise ValueError(f"У бумаги {ticker} слишком короткая история — "
                         f"нужно хотя бы несколько месяцев торгов")
    row = subset.iloc[-1]
    return row["date"], matrix[row["_row"]], names