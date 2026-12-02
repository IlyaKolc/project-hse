
import argparse
import json
import os
import pickle
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import features as F

try:
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
BUNDLE_PATH = os.path.join(MODEL_DIR, "bundle.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")
REPORT_PATH = os.path.join(MODEL_DIR, "report.txt")

PURGE_EXTRA_DAYS = 5
QUANTILES = (0.05, 0.5, 0.95)

class TrainError(Exception):
    pass

def load_dataset(path):
    if not os.path.exists(path):
        raise TrainError(f"Файл не найден: {path}\nСначала соберите данные: "
                         f"python collect.py --from 2015-01-01 --horizon 5")
    meta = {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            first = handle.readline()
        if first.startswith("#"):
            meta = json.loads(first[1:].strip())
    except (OSError, json.JSONDecodeError):
        meta = {}

    data = pd.read_csv(path, comment="#")
    if not any(column.startswith("target") for column in data.columns):
        raise TrainError("В файле нет колонки target — это не датасет из collect.py.")
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"]).sort_values(["date", "secid"]).reset_index(drop=True)
    numeric = [c for c in data.columns if c not in ("date", "secid")]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if len(data) < 5000:
        raise TrainError(f"Слишком мало строк ({len(data)}). Для нормальной модели нужно "
                         f"несколько десятков тысяч: соберите больше акций и лет.")
    meta.setdefault("horizon", 5)
    if not meta.get("horizons"):
        meta["horizons"] = [int(meta["horizon"])]
    return data, meta

def prepare(data):
    matrix, valid = F.build(data)
    names = F.feature_names()[:matrix.shape[1]]
    data = data.loc[valid].reset_index(drop=True)
    matrix = matrix[valid]
    if len(data) < 5000:
        raise TrainError("После прогрева признаков осталось слишком мало строк.")
    return data, matrix, names

def label_columns(horizon, multi):
    suffix = f"_{horizon}" if multi else ""
    return "fwd_ret" + suffix, "fwd_excess" + suffix, "target" + suffix

def metrics_of(y, prob, dates, excess, threshold):
    y = np.asarray(y, dtype=int)
    prob = np.asarray(prob, dtype=float)
    predicted = (prob >= threshold).astype(int)
    recall_pos = float((predicted[y == 1] == 1).mean()) if (y == 1).any() else float("nan")
    recall_neg = float((predicted[y == 0] == 0).mean()) if (y == 0).any() else float("nan")
    result = {
        "auc": float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else float("nan"),
        "accuracy": float((predicted == y).mean()),
        "balanced_accuracy": float(np.nanmean([recall_pos, recall_neg])),
        "recall_up": recall_pos,
        "recall_down": recall_neg,
        "signal_share": float(predicted.mean()),
        "base_rate": float(y.mean()),
        "rows": int(len(y)),
    }

    frame = pd.DataFrame({"date": pd.to_datetime(dates), "prob": prob, "y": y,
                          "excess": np.asarray(excess, dtype=float)})
    top_share, top_edge, ic = [], [], []
    for _, group in frame.groupby("date"):
        if len(group) < 5:
            continue
        ranked = group.sort_values("prob", ascending=False)
        k = max(1, int(round(len(ranked) * 0.2)))
        top = ranked.head(k)
        top_share.append(top["y"].mean())
        top_edge.append(top["excess"].mean() - group["excess"].mean())
        if group["prob"].nunique() > 1:
            ic.append(group["prob"].corr(group["excess"], method="spearman"))
    result["top_share"] = float(np.mean(top_share)) if top_share else float("nan")
    result["top_edge"] = float(np.mean(top_edge)) if top_edge else float("nan")
    result["ic"] = float(np.nanmean(ic)) if ic else float("nan")
    return result

def choose_threshold(y, prob, min_share=0.25, max_share=0.55):
    best, best_score = 0.5, -1.0
    for candidate in np.unique(np.quantile(prob, np.linspace(0.1, 0.9, 61))):
        predicted = (prob >= candidate).astype(int)
        share = predicted.mean()
        if not (min_share <= share <= max_share):
            continue
        positives = (y == 1)
        negatives = ~positives
        recall_pos = (predicted[positives] == 1).mean() if positives.any() else 0.0
        recall_neg = (predicted[negatives] == 0).mean() if negatives.any() else 0.0
        score = (recall_pos + recall_neg) / 2
        if score > best_score:
            best, best_score = float(candidate), score
    return best

def sample_weights(y, strength=1.0):
    positives = max(int(y.sum()), 1)
    negatives = max(int(len(y) - positives), 1)
    weights = np.where(y > 0, len(y) / (2.0 * positives), len(y) / (2.0 * negatives))
    return 1.0 + (weights - 1.0) * strength

def make_candidates(quick=False):
    candidates = []
    if HAS_SKLEARN:
        candidates.append((
            "logistic",
            lambda: LogisticRegression(C=0.05, max_iter=4000, solver="lbfgs"),
            True))
        candidates.append((
            "extratrees",
            lambda: ExtraTreesClassifier(
                n_estimators=160 if not quick else 90, max_depth=None,
                min_samples_leaf=40, max_features=0.35, n_jobs=-1, random_state=0),
            False))
        candidates.append((
            "mlp",
            lambda: MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                  learning_rate_init=3e-3, max_iter=120 if quick else 300,
                                  early_stopping=True, n_iter_no_change=15, random_state=0),
            True))
    if HAS_LGBM:
        candidates.append((
            "lightgbm",
            lambda: lgb.LGBMClassifier(
                n_estimators=200 if quick else 700,
                learning_rate=0.05,
                num_leaves=15,
                max_depth=5,
                min_child_samples=80,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_lambda=5.0,
                n_jobs=-1,
                random_state=0,
                verbose=-1),
            False))
    if not candidates:
        raise TrainError("Нет ни sklearn, ни lightgbm. Установите:\n"
                         "  .venv\\Scripts\\pip install scikit-learn lightgbm")
    return candidates

def fit_model(name, factory, needs_scaling, x_train, y_train, x_valid=None, y_valid=None):
    model = factory()
    weights = sample_weights(y_train)
    if name == "lightgbm":
        model.fit(x_train, y_train, sample_weight=weights,
                  eval_set=[(x_valid, y_valid)] if x_valid is not None else None,
                  callbacks=[lgb.early_stopping(50, verbose=False)] if x_valid is not None else None)
    elif name == "mlp":
        model.fit(x_train, y_train)
    else:
        try:
            model.fit(x_train, y_train, sample_weight=weights)
        except TypeError:
            model.fit(x_train, y_train)
    return model

def folds(dates, count=4, first=0.5, purge_days=10):
    unique = np.sort(pd.unique(dates))
    edges = np.linspace(first, 0.95, count + 1)
    result = []
    for index in range(count):
        train_end = pd.Timestamp(unique[int(len(unique) * edges[index])])
        test_end = pd.Timestamp(unique[int(len(unique) * edges[index + 1])])
        cut = train_end - pd.Timedelta(int(purge_days), unit="D")
        train_mask = (dates < cut).to_numpy()
        test_mask = ((dates >= train_end) & (dates < test_end)).to_numpy()
        if train_mask.sum() < 3000 or test_mask.sum() < 200:
            continue
        result.append((train_mask, test_mask,
                       f"{cut.date()} → {train_end.date()} / тест до {test_end.date()}"))
    return result

def evaluate(candidates, x, y, dates, excess, purge_days, quick=False):
    splits = folds(dates, count=3 if quick else 4, purge_days=purge_days)
    if not splits:
        raise TrainError("Не хватает данных для проверки на будущем.")

    table = []
    out_of_sample = {}
    for name, factory, needs_scaling in candidates:
        probs = np.full(len(y), np.nan)
        started = time.time()
        for train_mask, test_mask, _ in splits:
            scaler = StandardScaler()
            x_train = x[train_mask]
            x_test = x[test_mask]
            if needs_scaling:
                x_train = scaler.fit_transform(x_train)
                x_test = scaler.transform(x_test)
            model = fit_model(name, factory, needs_scaling, x_train, y[train_mask],
                              x_test, y[test_mask])
            probs[test_mask] = model.predict_proba(x_test)[:, 1]
        mask = ~np.isnan(probs)
        out_of_sample[name] = probs
        threshold = choose_threshold(y[mask], probs[mask])
        result = metrics_of(y[mask], probs[mask], dates[mask], excess[mask], threshold)
        result["model"] = name
        result["seconds"] = round(time.time() - started, 1)
        result["threshold"] = threshold
        table.append(result)
        print(f"  {name:<11} AUC {result['auc']:.4f}  точность {result['accuracy']:.3f}  "
              f"баланс {result['balanced_accuracy']:.3f}  топ {result['top_share']:.3f}  "
              f"IC {result['ic']:+.3f}  сигналов «рост» {result['signal_share']:.2f}  "
              f"({result['seconds']} c)")
    return table, splits, out_of_sample

def quantile_models():
    if not HAS_LGBM:
        return None
    return [lgb.LGBMRegressor(objective="quantile", alpha=level, n_estimators=500,
                              learning_rate=0.05, num_leaves=15, max_depth=5,
                              min_child_samples=100, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.6, reg_lambda=5.0, n_jobs=-1,
                              random_state=0, verbose=-1)
            for level in QUANTILES]

def fit_quantiles(x, ret, splits=None):
    models = quantile_models()
    if models is None:
        return None, {}
    metrics = {}
    if splits:
        predicted = {level: np.full(len(ret), np.nan) for level in QUANTILES}
        for train_mask, test_mask, _ in splits:
            for level, model in zip(QUANTILES, models):
                model.fit(x[train_mask], ret[train_mask])
                predicted[level][test_mask] = model.predict(x[test_mask])
        mask = ~np.isnan(predicted[QUANTILES[1]])
        low, middle, high = (predicted[level][mask] for level in QUANTILES)
        actual = ret[mask]

        center = (low + high) / 2
        scale, best_gap = 1.0, 9.9
        for candidate in np.arange(0.6, 3.01, 0.05):
            inside = ((actual >= center - (center - low) * candidate)
                      & (actual <= center + (high - center) * candidate))
            gap = abs(float(inside.mean()) - 0.80)
            if gap < best_gap:
                scale, best_gap = float(candidate), gap
        metrics["band_scale"] = scale
        scaled_low = center - (center - low) * scale
        scaled_high = center + (high - center) * scale
        metrics["coverage"] = float(((actual >= scaled_low) & (actual <= scaled_high)).mean())
        metrics["band"] = float(np.median(scaled_high - scaled_low))
        metrics["middle_positive_share"] = float((middle > 0).mean())
        metrics["gain_when_positive"] = float(np.median(actual[middle > 0])) if (middle > 0).any() else 0.0
        metrics["gain_when_negative"] = float(np.median(actual[middle < 0])) if (middle < 0).any() else 0.0
        if len(np.unique(actual > middle)) > 1:
            from sklearn.metrics import roc_auc_score as _auc
            metrics["direction_auc"] = float(_auc((actual > 0).astype(int), middle))
    for level, model in zip(QUANTILES, models):
        model.fit(x, ret)
    return models, metrics

def per_fold_auc(name, factory, needs_scaling, x, y, splits):
    scores = []
    for train_mask, test_mask, label in splits:
        scaler = StandardScaler()
        x_train, x_test = x[train_mask], x[test_mask]
        if needs_scaling:
            x_train = scaler.fit_transform(x_train)
            x_test = scaler.transform(x_test)
        model = fit_model(name, factory, needs_scaling, x_train, y[train_mask], x_test, y[test_mask])
        prob = model.predict_proba(x_test)[:, 1]
        scores.append((roc_auc_score(y[test_mask], prob), label))
    return scores

def train_horizon(data, matrix, names, horizon, multi, quick=False):
    ret_column, excess_column, target_column = label_columns(horizon, multi)
    for column in (ret_column, excess_column, target_column):
        if column not in data.columns:
            raise TrainError(f"В датасете нет колонки {column}: соберите данные "
                             f"с параметром --horizons {horizon}")

    mask = (data[target_column].notna() & data[ret_column].notna()
            & data[excess_column].notna()).to_numpy()
    frame = data.loc[mask].reset_index(drop=True)
    x = matrix[mask]
    y = (frame[target_column] > 0).astype(int).to_numpy()
    dates = frame["date"]
    excess = frame[excess_column].to_numpy(dtype=float)
    if len(np.unique(y)) < 2:
        raise TrainError(f"Для срока {horizon} дн. в данных только один исход.")

    purge = horizon * 2 + PURGE_EXTRA_DAYS
    print(f"   проверка на будущем (зазор {purge} дн., строк {len(frame)})...")
    candidates = make_candidates(quick=quick)
    table, splits, out_of_sample = evaluate(candidates, x, y, dates, excess, purge, quick=quick)

    table.sort(key=lambda row: (round(row["auc"], 3), row["top_share"]), reverse=True)
    best = table[0]
    print(f"   лучшая: {best['model']} (AUC {best['auc']:.4f}, точность {best['accuracy']:.3f})")

    spec_by_name = {name: (factory, scaling) for name, factory, scaling in candidates}
    factory, needs_scaling = spec_by_name[best["model"]]
    fold_scores = per_fold_auc(best["model"], factory, needs_scaling, x, y, splits)

    quantiles, quantile_metrics = fit_quantiles(
        x, frame[ret_column].to_numpy(dtype=float), splits)
    if quantile_metrics:
        print(f"   коридор накрывает факт в {quantile_metrics['coverage']:.2f} случаев, "
              f"ширина {quantile_metrics['band']:.1%}")

    scaler = StandardScaler()
    x_all = scaler.fit_transform(x) if needs_scaling else x
    final = fit_model(best["model"], factory, needs_scaling, x_all, y)

    oos = out_of_sample[best["model"]]
    oos_mask = ~np.isnan(oos)
    calibrator = None
    if HAS_SKLEARN and oos_mask.sum() > 500:
        clipped = np.clip(oos[oos_mask], 1e-4, 1 - 1e-4)
        logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        calibrator = LogisticRegression(C=1e6, max_iter=1000)
        calibrator.fit(logits, y[oos_mask])
        calibrated = np.clip(calibrator.predict_proba(logits)[:, 1], 0.01, 0.99)
    else:
        calibrated = oos[oos_mask]
    threshold = choose_threshold(y[oos_mask], calibrated)

    calibration_error = 0.0
    edges = np.quantile(calibrated, np.linspace(0, 1, 11))
    for index in range(10):
        low, high = edges[index], edges[index + 1]
        group = (calibrated >= low) & (calibrated <= high if index == 9 else calibrated < high)
        if group.sum() > 50:
            calibration_error += (abs(calibrated[group].mean() - y[oos_mask][group].mean())
                                  * group.mean())

    return {
        "kind": best["model"],
        "model": final,
        "quantiles": quantiles,
        "calibrator": calibrator,
        "calibrator_kind": "platt",
        "x_reference": np.median(x_all, axis=0),
        "calibration_error": calibration_error,
        "base_rate": float(y.mean()),
        "quantile_levels": QUANTILES,
        "quantile_metrics": quantile_metrics,
        "scaler": scaler if needs_scaling else None,
        "features": names,
        "threshold": threshold,
        "horizon": horizon,
        "rows": int(len(frame)),
        "metrics": {key: value for key, value in best.items() if key != "model"},
        "fold_auc": [round(score, 4) for score, _ in fold_scores],
        "comparison": [{k: v for k, v in row.items() if k != "model"} | {"model": row["model"]}
                       for row in table],
    }

def main():
    parser = argparse.ArgumentParser(description="Обучение модели прогноза")
    parser.add_argument("--data", default=os.path.join(BASE_DIR, "DATASET.csv"))
    parser.add_argument("--quick", action="store_true", help="быстрый режим без тяжёлых моделей")
    parser.add_argument("--out", default=BUNDLE_PATH)
    args = parser.parse_args()

    started = time.time()
    print("1. Читаю датасет...")
    data, meta = load_dataset(args.data)
    horizons = tuple(int(value) for value in meta["horizons"])
    multi = len(horizons) > 1
    print("   строк {0}, акций {1}, {2} — {3}, сроки: {4}".format(
        len(data), data["secid"].nunique(), data["date"].min().date(),
        data["date"].max().date(), ", ".join(str(h) + " дн." for h in horizons)))

    print("2. Считаю признаки...")
    data, matrix, names = prepare(data)
    print(f"   готовых строк {len(data)}, признаков {matrix.shape[1]}")

    specs = {}
    for horizon in horizons:
        print(f"3. Срок {horizon} дн.: сравниваю модели...")
        specs[horizon] = train_horizon(data, matrix, names, horizon, multi, quick=args.quick)

    default = 5 if 5 in specs else horizons[0]
    base = specs[default]
    bundle = {
        "horizons": {str(horizon): spec for horizon, spec in specs.items()},
        "default_horizon": default,
        "features": names,
        "universe": sorted(data["secid"].unique().tolist()),
        "date_from": str(data["date"].min().date()),
        "date_to": str(data["date"].max().date()),
        "rows": int(len(data)),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "notes": "Обучено офлайн. Признаки считаются по последним данным на момент прогноза.",
    }
    bundle.update(base)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as handle:
        pickle.dump(bundle, handle, protocol=5)

    light = {key: value for key, value in bundle.items()
             if key not in ("model", "scaler", "quantiles", "calibrator",
                            "x_reference", "horizons")}
    light["horizons"] = {
        str(horizon): {key: value for key, value in spec.items()
                       if key not in ("model", "scaler", "quantiles", "calibrator", "x_reference")}
        for horizon, spec in specs.items()}
    with open(METRICS_PATH, "w", encoding="utf-8") as handle:
        json.dump(light, handle, ensure_ascii=False, indent=2, default=str)

    report = [f"Модель обучена: {bundle['trained_at']}, данные до {bundle['date_to']}",
              f"Строк: {bundle['rows']}, акций: {len(bundle['universe'])}, "
              f"признаков: {len(names)}", ""]
    for horizon, spec in specs.items():
        metrics = spec["metrics"]
        report.append(f"=== Срок {horizon} дн. ({spec['kind']}) ===")
        for row in spec["comparison"]:
            report.append(f"  сравнение {row['model']:<11} AUC {row['auc']:.4f}  "
                          f"точность {row['accuracy']:.3f}  баланс {row['balanced_accuracy']:.3f}  "
                          f"топ-20% {row['top_share']:.3f}  IC {row['ic']:+.3f}")
        report.append(f"  выбрана: {spec['kind']} AUC {metrics['auc']:.4f} "
                      f"точность {metrics['accuracy']:.3f} "
                      f"баланс {metrics['balanced_accuracy']:.3f}")
        report.append("  точность по фолдам: "
                      + ", ".join(f"{score:.3f}" for score in spec["fold_auc"]))
        report.append(f"  порог «рост»: {spec['threshold']:.3f}, "
                      f"базовая частота: {spec['base_rate']:.3f}, "
                      f"ошибка калибровки: {spec['calibration_error']:.3f}")
        quantile_metrics = spec["quantile_metrics"]
        if quantile_metrics:
            report.append(f"  коридор 10-90%: накрывает {quantile_metrics['coverage']:.3f} "
                          f"(цель 0.80), ширина {quantile_metrics['band']:.1%}")
            report.append("  направление по медиане коридора (AUC): "
                          f"{quantile_metrics.get('direction_auc', 0):.3f} — поэтому "
                          "направление берётся из классификатора")
        report.append("")
    with open(REPORT_PATH, "w", encoding="utf-8") as handle:
        handle.write("\n".join(report))

    print(f"\nГотово за {time.time() - started:.0f} c.")
    print(f"Модель: {args.out}")
    print(f"Отчёт:  {REPORT_PATH}")
    for horizon, spec in specs.items():
        metrics = spec["metrics"]
        print(f"  {horizon:>2} дн.: {spec['kind']}, порог {spec['threshold']:.3f}, "
              f"точность {metrics['accuracy']:.3f}, баланс {metrics['balanced_accuracy']:.3f}")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except TrainError as error:
        print(f"Ошибка: {error}")
        sys.exit(1)