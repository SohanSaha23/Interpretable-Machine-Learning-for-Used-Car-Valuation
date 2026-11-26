"""
bench.py -- the locked benchmark. Every experiment goes through here.

Rules it enforces:
  * The HOLDOUT (15% of listings) is never loaded for experiments. It is used
    exactly once, at the very end, through final_holdout().
  * Every experiment is scored on the SAME saved cross-validation folds.
  * Every result is appended to data/v2/experiments.csv -- nothing is lost,
    nothing is cherry-picked.
  * A leak guard refuses features that are CarDekho's own judgements (b_),
    status/history (s_), or anything derived from the asking price.

Typical use in a notebook:
    import bench
    dev = bench.load_dev()
    oof = bench.evaluate("lgbm + new price", bench.lgbm_factory(), features, cat=cat_cols)
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

V2 = Path("data/v2")
DATASET = V2 / "dataset.csv"
SPLITS = V2 / "splits.csv"
BENCH = V2 / "benchmark.csv"
STATUS = V2 / "status.csv"
LOG = V2 / "experiments.csv"
FINAL_LOG = V2 / "final_holdout.csv"
OOF_DIR = V2 / "oof"
FOLD_COLS = {"random": "fold", "group": "group_fold", "dealer": "dealer_fold"}
SEED = 42
ERROR_RATIO = 1.5
# CarDekho "anchoring" rule, fixed from CarDekho's own figures before scoring our models on it:
# a listing is anchored when their range midpoint / asking price rounds to exactly one of these.
ANCHOR_RATIOS = (1.045, 1.050)

# Listing state -> RTO codes that count as "registered in this state".
# Includes older codes: AP for Telangana (pre-2014 split), OR for Odisha, UA for Uttarakhand,
# CT for Chhattisgarh, TG alongside TS.
STATE_CODES = {
    "andhra pradesh": {"AP"}, "arunachal pradesh": {"AR"}, "assam": {"AS"}, "bihar": {"BR"},
    "chhattisgarh": {"CG", "CT"}, "goa": {"GA"}, "gujarat": {"GJ"}, "haryana": {"HR"},
    "himachal pradesh": {"HP"}, "jharkhand": {"JH"}, "karnataka": {"KA"}, "kerala": {"KL"},
    "madhya pradesh": {"MP"}, "maharashtra": {"MH"}, "manipur": {"MN"}, "meghalaya": {"ML"},
    "mizoram": {"MZ"}, "nagaland": {"NL"}, "odisha": {"OD", "OR"}, "orissa": {"OD", "OR"},
    "punjab": {"PB"}, "rajasthan": {"RJ"}, "sikkim": {"SK"}, "tamil nadu": {"TN"},
    "telangana": {"TS", "TG", "AP"}, "tripura": {"TR"}, "uttar pradesh": {"UP"},
    "uttarakhand": {"UK", "UA"}, "west bengal": {"WB"}, "delhi": {"DL"}, "new delhi": {"DL"},
    "chandigarh": {"CH"}, "jammu and kashmir": {"JK"}, "jammu & kashmir": {"JK"},
    "ladakh": {"LA"}, "puducherry": {"PY"}, "pondicherry": {"PY"},
}

# ------------------------------------------------------------------ leak guard
FORBIDDEN = {"price", "log_price", "listing_id", "source_url", "title_raw", "meta_description",
             "vehicle_raw", "scrape_date", "holdout", "fold", "group_fold", "dealer_fold", "unavailable",
             "data_error"}
ALLOWED_PRICE_COLS = {"f_new_price_variant", "f_new_price_model_min",   # new-car prices are facts
                      "new_price", "new_price_source"}


def check_features(cols):
    bad = [c for c in cols
           if c in FORBIDDEN or c.startswith(("b_", "s_"))
           or ("price" in c.lower() and c not in ALLOWED_PRICE_COLS)]
    if bad:
        raise ValueError(f"Leak guard: these columns may not be used as features: {bad}")


# ------------------------------------------------------------------ data
_cache = {}


def _col(d, name):
    """Column if present, otherwise an all-missing column (so derive() never crashes)."""
    return d[name] if name in d else pd.Series(np.nan, index=d.index)


def derive(d):
    """Derived columns, computed identically for every experiment and the final test.
    Uses only listing facts -- never the asking price."""
    npv = pd.to_numeric(d["f_new_price_variant"], errors="coerce").where(lambda x: x > 0)
    npm = (pd.to_numeric(d["f_new_price_model_min"], errors="coerce").where(lambda x: x > 0)
           if "f_new_price_model_min" in d else pd.Series(np.nan, index=d.index))
    by_model = npv.groupby(d["model_base"]).transform("median")
    by_brand = npv.groupby(d["brand"]).transform("median")
    d["new_price"] = npv.fillna(by_model).fillna(npm).fillna(by_brand)
    d["new_price_source"] = np.select(
        [npv.notna(), by_model.notna(), npm.notna(), by_brand.notna()],
        ["variant", "model median", "model entry price", "brand median"], "missing")
    # A used car asking more than ERROR_RATIO x its new price is treated as a data error
    # (e.g. Rs 7.75 lakh typed as 77.5 lakh). Rule fixed in advance, applied to every row alike.
    d["data_error"] = (d["price"] > ERROR_RATIO * d["new_price"]).astype(int)

    # ---- registration & paperwork (Experiment 5)
    scrape = pd.to_datetime(d["scrape_date"], errors="coerce")
    ry = pd.to_numeric(_col(d, "f_reg_year"), errors="coerce").fillna(d["year"])
    rm = pd.to_numeric(_col(d, "f_reg_month"), errors="coerce")
    d["reg_month_known"] = rm.notna().astype(int)
    d["age_months"] = (scrape.dt.year - ry) * 12 + (scrape.dt.month - rm.fillna(6))
    mfg = pd.to_numeric(_col(d, "f_ov_year_of_manufacture")
                        .astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    d["mfg_gap"] = ry - mfg

    # ---- effective registration year (Experiment 9)
    # Re-registered cars (registration 2+ years after manufacture) carry the NEW registration date,
    # but their physical age -- and the NCR age limit -- count from the ORIGINAL registration,
    # approximated by the manufacture year. New columns only: earlier experiments stay reproducible.
    eff_year = pd.Series(np.where(d["mfg_gap"] >= 2, mfg, ry), index=d.index).fillna(ry)
    d["reregistered"] = (d["mfg_gap"] >= 2).astype(int)
    reg_age = scrape.dt.year - ry
    d["age_eff"] = (scrape.dt.year - eff_year).clip(lower=0)
    shift = d["age_eff"] - reg_age
    d["age_months_eff"] = d["age_months"] + 12 * shift
    d["years_to_eol_eff"] = pd.to_numeric(_col(d, "years_to_eol"), errors="coerce") - shift
    d["km_per_year_eff"] = pd.to_numeric(_col(d, "km_driven"), errors="coerce") / d["age_eff"].clip(lower=1)
    code = _col(d, "f_reg_state_code").fillna("").astype(str).str.upper()
    state = _col(d, "f_listing_state").fillna("").astype(str).str.strip().str.lower()
    allowed = state.map(STATE_CODES)
    known = allowed.notna() & code.str.fullmatch(r"[A-Z]{2}")
    d["out_of_state"] = np.where(known, [c not in a if isinstance(a, set) else 0
                                         for c, a in zip(code, allowed)], np.nan)
    ins = _col(d, "f_ov_insurance").fillna("").astype(str).str.strip()
    d["insurance"] = ins.where(~ins.isin(["-", "", "nan", "None"]), "not stated")

    # ---- equipment & presentation (Experiment 6)
    first = pd.to_datetime(_col(d, "f_first_photo_date"), errors="coerce")
    last = pd.to_datetime(_col(d, "f_last_photo_date"), errors="coerce")
    d["days_listed"] = (scrape - first).dt.days          # pricing-BEHAVIOUR signal: side tests only
    d["photo_span_days"] = (last - first).dt.days
    d["cng_kit"] = _col(d, "f_ov_alternate_fuel").fillna("").astype(str).str.upper().eq("CNG").astype(int)

    # ---- document status (Experiment 7b)
    doc = _col(d, "doc_text").fillna("").astype(str).str.lower()
    def status(word, good, bad):
        return np.select([doc.str.contains(f"{word}[^|]*{bad}", regex=True),
                          doc.str.contains(f"{word}[^|]*{good}", regex=True)],
                         [bad, good], "not listed")
    d["puc_status"] = status("puc certificate", "valid", "expired")
    d["fitness_status"] = status("fitness certificate", "valid", "expired")
    d["insurance_status"] = status("insurance", "active", "lapsed")
    rto = _col(d, "f_rto_code").fillna("").astype(str).str.upper()
    d["bh_series"] = (doc.str.contains(r"registered in \d{2}\s*-?\s*\d{2}\s*b", regex=True)
                      | rto.str.contains(r"^\d{2}\s*BH", regex=True)).astype(int)
    d.loc[d["bh_series"] == 1, "out_of_state"] = 0          # BH plates are valid in every state

    # ---- dealer profile (Experiment 8a) -- counts only, no prices
    # dealer id 0 (or blank) means "no dealer": private sellers
    dealer = pd.to_numeric(_col(d, "f_dealer_id"), errors="coerce")
    dealer = dealer.where(dealer > 0)
    d["dealer_id"] = dealer
    has = dealer.notna()
    d["dealer_listings"] = dealer.map(dealer[has].value_counts()).where(has)
    d["dealer_n_models"] = dealer.map(d[has].groupby(dealer[has])["model_base"].nunique()).where(has)
    return d


def _full():
    if "full" not in _cache:
        d = pd.read_csv(DATASET, encoding="utf-8-sig", low_memory=False)
        s = pd.read_csv(SPLITS)
        d = d.merge(s, on="listing_id", how="inner", validate="1:1")
        # RECLASSIFIED: the document list on each page (registration, fitness, PUC and insurance
        # status) is a fact about the car's paperwork, not about its price. This one text field --
        # and ONLY this one -- is brought over from the status file, renamed. Everything else stays blocked.
        # (It was first mistaken for an ownership timeline: see Experiment 7 in the notebook.)
        if STATUS.exists():
            st = pd.read_csv(STATUS, encoding="utf-8-sig", low_memory=False)
            if "s_events_text" in st:
                st = st[["listing_id", "s_events_text"]].rename(columns={"s_events_text": "doc_text"})
                d = d.merge(st, on="listing_id", how="left", validate="1:1")
        _cache["full"] = derive(d)
    return _cache["full"]


def load_dev():
    """All listings EXCEPT the holdout, with their fold numbers."""
    d = _full()
    dev = d[(d["holdout"] == 0) & (d["data_error"] == 0)].reset_index(drop=True).copy()
    # Unseen-dealer folds: all of a dealer's listings are held out together.
    # Private sellers / listings without a dealer id are their own group. Deterministic.
    from sklearn.model_selection import GroupKFold
    grp = dev["dealer_id"].astype(str).where(dev["dealer_id"].notna(),
                                             "L_" + dev["listing_id"].astype(str))
    dev["dealer_fold"] = -1
    for k, (_, te) in enumerate(GroupKFold(5).split(dev, groups=grp)):
        dev.loc[te, "dealer_fold"] = k
    return dev


def categories(col):
    """Category levels from the full dataset (no target information involved)."""
    return sorted(_full()[col].dropna().astype(str).unique())


def make_X(df, features, cat=()):
    X = df[features].copy()
    for c in cat:
        X[c] = pd.Categorical(X[c].astype(str).where(X[c].notna(), None), categories=categories(c))
    return X


# ------------------------------------------------------------------ metrics
BANDS = [(0, 3e5, "<3L"), (3e5, 10e5, "3-10L"), (10e5, 1e12, "10L+")]


def metrics(y_log, p_log):
    y, p = np.exp(np.asarray(y_log)), np.exp(np.asarray(p_log))
    ape = np.abs(p - y) / y
    out = {"median_ape": np.median(ape) * 100,
           "mape": np.mean(ape) * 100,                                   # mean absolute % error
           "within_10": (ape <= 0.10).mean() * 100,
           "mae_rs": np.mean(np.abs(p - y)),
           "rmse_rs": float(np.sqrt(np.mean((p - y) ** 2))),            # dominated by expensive cars
           "rmse_log": float(np.sqrt(np.mean((np.asarray(p_log) - np.asarray(y_log)) ** 2))),
           "r2_log": r2_score(y_log, p_log),
           "signed_median": np.median(p / y - 1) * 100}
    for lo, hi, name in BANDS:
        m = (y >= lo) & (y < hi)
        out[f"ape_{name}"] = np.median(ape[m]) * 100 if m.any() else np.nan
    return out


def _append(path, row):
    """Append one row; if it brings new columns, the file is rewritten so columns stay aligned."""
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        if set(new.columns) - set(old.columns):
            pd.concat([old, new], ignore_index=True).to_csv(path, index=False)
            return
        new = new.reindex(columns=old.columns)
    new.to_csv(path, mode="a", header=not path.exists(), index=False)


def backfill_metrics():
    """Recompute every metric for logged experiments from their saved predictions,
    so rows logged before a metric existed (e.g. RMSE, MAPE) get it too."""
    log = pd.read_csv(LOG)
    dev = load_dev()
    y = dev["log_price"].values
    filled = 0
    for i, r in log.iterrows():
        f = OOF_DIR / f"{_fname(r['name'] + ' [' + r['scheme'] + ']')}.csv"
        if not f.exists():
            continue
        p = pd.read_csv(f).set_index("listing_id")["pred_log"].reindex(dev["listing_id"]).values
        ok = ~np.isnan(p)
        for k, v in metrics(y[ok], p[ok]).items():
            log.loc[i, k] = round(v, 3)
        filled += 1
    log.to_csv(LOG, index=False)
    print(f"metrics recomputed for {filled}/{len(log)} logged rows")


def show_log(last=None):
    log = pd.read_csv(LOG)
    cols = ["name", "scheme", "n_features", "median_ape", "fold_std", "mape", "within_10", "mae_rs",
            "rmse_rs", "r2_log", "signed_median", "ape_<3L", "ape_3-10L", "ape_10L+"]
    log = log[[c for c in cols if c in log]]
    return (log.tail(last) if last else log).round(2)


# ------------------------------------------------------------------ evaluation
def evaluate(name, model_factory, features, cat=(), offset=None, scheme="random",
             notes="", force=False):
    """
    Cross-validated score on the locked folds; logs the result; returns OOF predictions.

    model_factory : callable returning a fresh model with .fit(X, y) / .predict(X)
    features      : list of columns (checked by the leak guard)
    cat           : which of them are categorical
    offset        : optional column the target is expressed relative to, e.g.
                    'f_new_price_variant' -> model learns log(price / new price)
    scheme        : 'random' (standard), 'group' (whole models held out) or
                    'dealer' (whole dealers held out)
    """
    check_features(features)
    key = f"{name} [{scheme}]"
    if LOG.exists() and not force:
        prev = pd.read_csv(LOG)
        if key in set(prev["name"] + " [" + prev["scheme"] + "]"):
            print(f"'{key}' already logged -- pass force=True to re-run. Loading saved predictions.")
            f = OOF_DIR / f"{_fname(key)}.csv"
            return pd.read_csv(f)["pred_log"].values if f.exists() else None

    dev = load_dev()
    X = make_X(dev, features, cat)
    y = dev["log_price"].values
    off = np.zeros(len(dev))
    if offset:
        o = dev[offset].astype(float)
        if o.isna().any() or (o <= 0).any():
            raise ValueError(f"offset column {offset} has missing/zero values")
        off = np.log(o.values)
    target = y - off
    fold_col = FOLD_COLS[scheme]

    t0 = time.time()
    oof = np.zeros(len(dev))
    for k in sorted(dev[fold_col].unique()):
        tr, te = dev[fold_col].values != k, dev[fold_col].values == k
        m = model_factory()
        m.fit(X[tr], target[tr])
        oof[te] = m.predict(X[te]) + off[te]
    res = metrics(y, oof)
    folds = _fold_scores(y, oof, dev[fold_col].values)

    row = {"time": time.strftime("%Y-%m-%d %H:%M"), "name": name, "scheme": scheme,
           "n_features": len(features), **{k: round(v, 3) for k, v in res.items()},
           "fold_std": round(float(np.std(folds)), 3), "fold_scores": " ".join(f"{f:.3f}" for f in folds),
           "offset": offset or "", "features": " ".join(features), "notes": notes,
           "seconds": round(time.time() - t0, 1)}
    _append(LOG, row)
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"listing_id": dev["listing_id"], "pred_log": oof}).to_csv(
        OOF_DIR / f"{_fname(key)}.csv", index=False)
    print(f"{key:<48} median error {res['median_ape']:5.2f}% (fold spread +/-{np.std(folds):.2f})   "
          f"within 10%: {res['within_10']:5.1f}%   ({row['seconds']}s)")
    return oof


def log_reference(name, pred_log, notes=""):
    """Log an estimate that isn't a trained model (e.g. CarDekho's valuation) on the dev set."""
    dev = load_dev()
    ok = ~np.isnan(pred_log)
    res = metrics(dev["log_price"].values[ok], pred_log[ok])
    folds = _fold_scores(dev["log_price"].values[ok], pred_log[ok], dev["fold"].values[ok])
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"listing_id": dev["listing_id"], "pred_log": pred_log}).to_csv(
        OOF_DIR / f"{_fname(name + ' [reference]')}.csv", index=False)
    row = {"time": time.strftime("%Y-%m-%d %H:%M"), "name": name, "scheme": "reference",
           "n_features": 0, **{k: round(v, 3) for k, v in res.items()},
           "fold_std": round(float(np.std(folds)), 3), "fold_scores": " ".join(f"{f:.3f}" for f in folds),
           "offset": "",
           "features": "", "notes": f"{notes} (n={ok.sum()})", "seconds": 0}
    if LOG.exists() and name in set(pd.read_csv(LOG)["name"]):
        print(f"'{name}' already logged")
        return
    _append(LOG, row)
    print(f"{name + ' [reference]':<48} median error {res['median_ape']:5.2f}%   "
          f"within 10%: {res['within_10']:5.1f}%   signed {res['signed_median']:+.1f}%")


def _fold_scores(y_log, p_log, fold):
    ape = np.abs(np.exp(p_log) - np.exp(y_log)) / np.exp(y_log)
    return [float(np.median(ape[fold == k]) * 100) for k in sorted(np.unique(fold))]


def log_references():
    """CarDekho's valuation, raw and bias-corrected, on the current dev set."""
    dev = load_dev()
    bm = dev[["listing_id"]].merge(pd.read_csv(BENCH, encoding="utf-8-sig"), on="listing_id", how="left")
    mid = np.log((bm["b_range_min"] + bm["b_range_max"]) / 2).values
    log_reference("REF CarDekho range midpoint", mid, "CarDekho's own valuation")
    bias = np.nanmedian(mid - dev["log_price"].values)
    log_reference("REF CarDekho midpoint, bias-corrected", mid - bias,
                  f"midpoint shifted by its median bias {np.expm1(bias) * 100:+.1f}% (estimated on dev)")


def compare(a, b, scheme="random"):
    """
    Is b really better than a, or is it noise?  a, b are full keys like
    'E1 + new price (variant) [random]' or 'REF CarDekho range midpoint [reference]'.
    Scores both on each of the 5 locked folds (same listings) and compares fold by fold.
    scheme='group' uses the unseen-model folds -- pass keys ending in '[group]' then.
    Verdict rule (stated in advance): b is 'better' only if it wins on all 5 folds, or its
    mean improvement exceeds 2 standard errors of the fold-to-fold differences.
    """
    dev = load_dev()
    pa = pd.read_csv(OOF_DIR / f"{_fname(a)}.csv").set_index("listing_id")["pred_log"]
    pb = pd.read_csv(OOF_DIR / f"{_fname(b)}.csv").set_index("listing_id")["pred_log"]
    ids = dev["listing_id"]
    y = dev["log_price"].values
    fold = dev[FOLD_COLS[scheme]].values
    fa = _fold_scores(y, pa.reindex(ids).values, fold)
    fb = _fold_scores(y, pb.reindex(ids).values, fold)
    diff = np.array(fb) - np.array(fa)
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    wins = int((diff < 0).sum())
    real = wins == len(diff) or (-diff.mean() > 2 * se)
    worse = wins == 0 or (diff.mean() > 2 * se)
    verdict = ("BETTER" if real else "WORSE" if worse else "NO CLEAR DIFFERENCE (within noise)")
    t = pd.DataFrame({"fold": range(len(diff)), "A": fa, "B": fb, "B - A": diff}).round(3)
    print(f"A = {a}\nB = {b}")
    print(t.to_string(index=False))
    print(f"B wins {wins}/{len(diff)} folds; mean change {diff.mean():+.3f} points (2 SE = {2 * se:.3f}) -> {verdict}")
    return verdict


def cardekho_view(dev=None):
    """CarDekho midpoint per dev listing, plus the anchored flag. Analysis only, never features."""
    dev = load_dev() if dev is None else dev
    bm = dev[["listing_id", "price"]].merge(pd.read_csv(BENCH, encoding="utf-8-sig"),
                                          on="listing_id", how="left")
    mid = (bm["b_range_min"] + bm["b_range_max"]).values / 2
    ratio = np.round(mid / bm["price"].values, 3)
    anchored = np.isin(ratio, ANCHOR_RATIOS)
    return mid, anchored


def fair_table(scheme="random"):
    """
    Every logged experiment vs CarDekho on three subsets of the dev set:
      all          -- the original comparison (flattered by anchored listings)
      non-anchored -- both genuinely estimating; CarDekho's bias re-estimated on this subset
      anchored     -- ours only (CarDekho just marks up the asking price there)
    """
    dev = load_dev()
    y = dev["log_price"].values
    mid, anch = cardekho_view(dev)
    ok = ~np.isnan(mid)
    na = ok & ~anch
    bias_all = np.nanmedian(np.log(mid[ok]) - y[ok])
    bias_na = np.median(np.log(mid[na]) - y[na])

    def score(p, mask):
        m = metrics(y[mask], p[mask])
        return [m["median_ape"], m["within_10"], m["ape_<3L"], m["ape_3-10L"], m["ape_10L+"]]

    rows = {"CarDekho (bias-corrected)": (score(np.log(mid) - bias_all, ok)
                                          + score(np.log(mid) - bias_na, na) + [np.nan])}
    log = pd.read_csv(LOG)
    for _, r in log[log["scheme"] == scheme].iterrows():
        f = OOF_DIR / f"{_fname(r['name'] + ' [' + scheme + ']')}.csv"
        if not f.exists():
            continue
        p = pd.read_csv(f).set_index("listing_id")["pred_log"].reindex(dev["listing_id"]).values
        rows[r["name"]] = score(p, ok) + score(p, na) + [score(p, ok & anch)[0]]
    cols = pd.MultiIndex.from_tuples(
        [("all listings", c) for c in ["median", "within 10%", "<3L", "3-10L", "10L+"]]
        + [("NON-ANCHORED (fair)", c) for c in ["median", "within 10%", "<3L", "3-10L", "10L+"]]
        + [("anchored", "median")])
    t = pd.DataFrame.from_dict(rows, orient="index", columns=cols).round(2)
    print(f"dev listings: {ok.sum():,} with a CarDekho range; {anch[ok].sum():,} anchored "
          f"({anch[ok].mean() * 100:.1f}%), {na.sum():,} non-anchored")
    print(f"CarDekho's upward lean: {np.expm1(bias_all) * 100:+.1f}% on all listings, "
          f"{np.expm1(bias_na) * 100:+.1f}% on non-anchored")
    return t


def _fname(key):
    return "".join(ch if ch.isalnum() else "_" for ch in key)[:80]


# ------------------------------------------------------------------ fair benchmark
# CarDekho's midpoint is EXACTLY a fixed multiple of the asking price for many
# listings (all cars 16+ years; many under Rs 1 lakh) -- i.e. no independent
# valuation. Defined only from CarDekho's own numbers and the asking price,
# never from our model, so the rule cannot be tuned in our favour.
ANCHOR_RATIOS = (1.050, 1.045)
ANCHOR_TOL = 0.0005


def cardekho_frame(ratios=ANCHOR_RATIOS):
    dev = load_dev()
    bm = dev[["listing_id"]].merge(pd.read_csv(BENCH, encoding="utf-8-sig"), on="listing_id", how="left")
    f = dev[["listing_id", "price", "log_price", "fold", "age", "seller_type"]].copy()
    f["mid"] = ((bm["b_range_min"] + bm["b_range_max"]) / 2).values
    ratio = f["mid"] / f["price"]
    f["anchored"] = np.any([np.abs(ratio - r) < ANCHOR_TOL for r in ratios], axis=0)
    return f


def fair_comparison(keys, ratios=ANCHOR_RATIOS):
    """Our logged experiments vs CarDekho, split into non-anchored (real head-to-head)
    and anchored (CarDekho has no independent valuation) listings."""
    f = cardekho_frame(ratios)
    na = ~f["anchored"] & f["mid"].notna()
    bias = np.median(np.log(f.loc[na, "mid"]) - f.loc[na, "log_price"])
    preds = {"CarDekho midpoint (raw)": np.log(f["mid"]).values,
             "CarDekho midpoint, bias-corrected": (np.log(f["mid"]) - bias).values}
    for k in keys:
        p = pd.read_csv(OOF_DIR / f"{_fname(k)}.csv").set_index("listing_id")["pred_log"]
        preds[k] = p.reindex(f["listing_id"]).values
    rows = []
    for name, p in preds.items():
        for subset, m in [("non-anchored", na.values), ("anchored", f["anchored"].values)]:
            ok = m & ~np.isnan(p)
            if not ok.any():
                continue
            r = metrics(f["log_price"].values[ok], p[ok])
            rows.append({"estimate": name, "listings": subset, "n": int(ok.sum()),
                         "median_ape": r["median_ape"], "within_10": r["within_10"],
                         "ape_<3L": r["ape_<3L"], "ape_3-10L": r["ape_3-10L"], "ape_10L+": r["ape_10L+"]})
    out = pd.DataFrame(rows).set_index(["listings", "estimate"]).sort_index().round(2)
    print(f"anchoring ratios {ratios}: {f['anchored'].sum():,} anchored listings "
          f"({f['anchored'].mean() * 100:.1f}% of dev); CarDekho bias on the rest {np.expm1(bias) * 100:+.1f}%")
    print("anchored share by age:", f.groupby(pd.cut(f["age"], [-1, 10, 15, 40], labels=["0-10", "11-15", "16+"]),
                                               observed=True)["anchored"].mean().mul(100).round(1).to_dict())
    return out



# ------------------------------------------------------------------ final feature set (E6d)
# Built in the same order as in experiments.ipynb, so results are identical.
_OLD_CAT = ["brand", "model_base", "variant", "generation", "fuel", "transmission",
            "city_group", "ncr_zone", "seller_type"]
_OLD_NUM = ["age", "km_driven", "km_per_year", "owner_count", "engine_cc", "years_to_eol", "discounted"]
_E1 = _OLD_CAT + _OLD_NUM + ["f_new_price_variant"]
_E3 = [c for c in _E1 if c != "engine_cc"] + ["f_engine_cc", "f_body_type", "f_seats", "f_variant_id",
                                              "f_mileage_official"]
_E4 = _E3 + ["f_certified", "f_platform", "f_inventory_type", "f_car_type", "f_claim_warranty",
             "f_claim_no_odo_tamper", "f_claim_single_owner", "f_accident_free_strip",
             "f_has_inspection_report", "f_is_premium"]
_E5 = [c for c in _E4 if c != "owner_count"] + ["f_owner_no", "age_months", "reg_month_known", "mfg_gap",
                                                "out_of_state", "insurance", "f_reg_state_code"]
_E6 = _E5 + ["f_photo_count", "f_features_count", "f_has_sunroof", "f_has_auto_climate",
             "f_aftermarket_count", "cng_kit", "f_color"]
FINAL_FEATURES = [c for c in _E6 if c != "discounted"]                 # 43 features
FINAL_CAT = _OLD_CAT + ["f_body_type", "f_variant_id", "f_platform", "f_inventory_type", "f_car_type",
                        "insurance", "f_reg_state_code", "f_color"]    # 17 categorical
FINAL_OFFSET = "new_price"

# ------------------------------------------------------------------ standard models
def lgbm_factory(**overrides):
    import lightgbm as lgb
    params = dict(n_estimators=900, learning_rate=0.03, num_leaves=63, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  cat_smooth=10, random_state=SEED, verbose=-1)
    params.update(overrides)
    return lambda: lgb.LGBMRegressor(**params)


DEFAULT_LGBM = dict(learning_rate=0.03, n_estimators=900, num_leaves=63, min_child_samples=20,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.001,
                    cat_smooth=10.0, min_data_per_group=100, objective="regression")


def tune_lgbm(tag, features, cat=(), offset=None, n_trials=60, timeout_min=20, force=False):
    """
    Search LightGBM settings on the SAME locked random folds; returns the best settings.
    The score being minimised is the mean over folds of the median % error.
    Results are saved to data/v2/tuning_<tag>.csv / .json; if they exist, they're loaded
    instead of re-tuning (pass force=True to search again).
    Caveat: the best score found is slightly optimistic (it was chosen on these folds) --
    that's what the final holdout test corrects.
    """
    import lightgbm as lgb
    import optuna
    out_json, out_csv = V2 / f"tuning_{_fname(tag)}.json", V2 / f"tuning_{_fname(tag)}.csv"
    if out_json.exists() and not force:
        best = json.loads(out_json.read_text())
        print(f"loaded saved tuning from {out_json.name} (pass force=True to re-tune): {best}")
        return best

    check_features(features)
    dev = load_dev()
    X = make_X(dev, features, cat)
    y = dev["log_price"].values
    off = np.log(dev[offset].astype(float).values) if offset else np.zeros(len(dev))
    target, folds = y - off, dev["fold"].values
    t0 = time.time()

    def objective(trial):
        p = dict(learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                 n_estimators=trial.suggest_int("n_estimators", 300, 2500, step=100),
                 num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
                 min_child_samples=trial.suggest_int("min_child_samples", 5, 100, log=True),
                 subsample=trial.suggest_float("subsample", 0.5, 1.0),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
                 reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                 cat_smooth=trial.suggest_float("cat_smooth", 1, 100, log=True),
                 min_data_per_group=trial.suggest_int("min_data_per_group", 5, 200, log=True),
                 objective=trial.suggest_categorical("objective", ["regression", "huber", "l1"]))
        if p["objective"] == "huber":
            p["alpha"] = trial.suggest_float("huber_alpha", 0.02, 0.5, log=True)
        scores = []
        for i, k in enumerate(sorted(np.unique(folds))):
            tr, te = folds != k, folds == k
            m = lgb.LGBMRegressor(**p, subsample_freq=1, random_state=SEED, verbose=-1).fit(X[tr], target[tr])
            pred = m.predict(X[te]) + off[te]
            scores.append(float(np.median(np.abs(np.exp(pred - y[te]) - 1)) * 100))
            trial.report(float(np.mean(scores)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    def progress(study, trial):
        done = [t for t in study.trials if t.state.name == "COMPLETE"]
        state = "stopped early" if trial.state.name == "PRUNED" else f"{trial.value:.3f}%"
        print(f"  attempt {trial.number:>3}: {state:<14} best so far {study.best_value:.3f}%  "
              f"({len(done)} complete, {(time.time() - t0) / 60:.1f} min)")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    study.enqueue_trial(DEFAULT_LGBM)                  # attempt 0 = current default settings
    study.optimize(objective, n_trials=n_trials, timeout=timeout_min * 60, callbacks=[progress])

    best = dict(study.best_params)
    if "huber_alpha" in best:
        best["alpha"] = best.pop("huber_alpha")
    V2.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(best, indent=1))
    study.trials_dataframe().to_csv(out_csv, index=False)
    d0 = study.trials[0].value
    print(f"\ndefault settings scored {d0:.3f}%; best found {study.best_value:.3f}% "
          f"after {len(study.trials)} attempts -> saved to {out_json.name}")
    print("best settings:", best)
    return best


class PeerBaseline:
    """Median log price of same model+year in training data; falls back to model, brand, global."""
    def fit(self, X, y):
        d = X.assign(y=y)
        self.my = d.groupby(["model_base", "year"], observed=True)["y"].median()
        self.m = d.groupby("model_base", observed=True)["y"].median()
        self.b = d.groupby("brand", observed=True)["y"].median()
        self.g = float(np.median(y))
        return self

    def predict(self, X):
        k = pd.MultiIndex.from_arrays([X["model_base"].astype(str), X["year"]])
        my = self.my.copy(); my.index = my.index.set_levels(my.index.levels[0].astype(str), level=0)
        out = pd.Series(k.map(my), index=X.index)
        out = out.fillna(X["model_base"].astype(str).map(self.m.rename(index=str)))
        out = out.fillna(X["brand"].astype(str).map(self.b.rename(index=str)))
        return out.fillna(self.g).values




# ------------------------------------------------------------------ other model families
class _CatToStr:
    """Categorical columns -> plain strings, missing -> 'missing' (for sklearn encoders)."""
    def __init__(self, cat):
        self.cat = list(cat)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cat:
            X[c] = X[c].astype(object).where(X[c].notna(), "missing").astype(str)
        return X

    def set_output(self, **kw):
        return self


def _split_cols(X):
    cat = [c for c in X if isinstance(X[c].dtype, pd.CategoricalDtype)]
    return cat, [c for c in X if c not in cat]


class SkModel:
    """Wraps an sklearn estimator with the preprocessing it needs, built at fit time from the
    column types (categorical vs numeric). Same fit/predict interface as the other models."""
    def __init__(self, kind, **params):
        self.kind, self.params = kind, params

    def _pipe(self, X):
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import Ridge
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
        cat, num = _split_cols(X)
        p = dict(self.params)
        if self.kind == "rf":
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            pre = ColumnTransformer([("cat", enc, cat),
                                     ("num", SimpleImputer(strategy="median", add_indicator=True), num)])
            est = RandomForestRegressor(random_state=SEED, n_jobs=-1, **p)
        else:
            min_freq = p.pop("min_frequency", 10)
            onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq)
            numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
            pre = ColumnTransformer([("cat", onehot, cat), ("num", numeric, num)])
            if self.kind == "ridge":
                est = Ridge(**p)
            elif self.kind == "mlp":
                est = MLPRegressor(random_state=SEED, early_stopping=True, validation_fraction=0.1,
                                   n_iter_no_change=15, max_iter=400, **p)
            else:
                raise ValueError(self.kind)
        return make_pipeline(_CatToStr(cat), pre, est)

    def fit(self, X, y):
        self.pipe = self._pipe(X).fit(X, y)
        return self

    def predict(self, X):
        return self.pipe.predict(X)


def ridge_factory(**overrides):
    params = dict(alpha=3.0, min_frequency=10)
    params.update(overrides)
    return lambda: SkModel("ridge", **params)


def rf_factory(**overrides):
    params = dict(n_estimators=500, max_features=0.33, min_samples_leaf=2)
    params.update(overrides)
    return lambda: SkModel("rf", **params)


def mlp_factory(**overrides):
    params = dict(hidden_layer_sizes=(256, 128), alpha=1e-3, learning_rate_init=1e-3,
                  batch_size=128, min_frequency=10)
    params.update(overrides)
    return lambda: SkModel("mlp", **params)


# ------------------------------------------------------------------ generic tuning (any model family)
def _prepare(features, cat, offset):
    check_features(features)
    dev = load_dev()
    X = make_X(dev, features, cat)
    y = dev["log_price"].values
    off = np.log(dev[offset].astype(float).values) if offset else np.zeros(len(dev))
    return X, y, off, dev["fold"].values


def _cv_score(factory, X, y, off, folds, report=None):
    """Mean over folds of the median % error -- the quantity every search minimises."""
    scores = []
    for i, k in enumerate(sorted(np.unique(folds))):
        tr, te = folds != k, folds == k
        m = factory().fit(X[tr], (y - off)[tr])
        pred = m.predict(X[te]) + off[te]
        scores.append(float(np.median(np.abs(np.exp(pred - y[te]) - 1)) * 100))
        if report:
            report(float(np.mean(scores)), i)
    return float(np.mean(scores))


def grid_search(tag, make_factory, grid, features, cat=(), offset=None, force=False):
    """Try EVERY combination in `grid` (dict of lists). For models with few settings, e.g. Ridge."""
    import itertools
    out_json, out_csv = V2 / f"tuning_{_fname(tag)}.json", V2 / f"tuning_{_fname(tag)}.csv"
    if out_json.exists() and not force:
        best = json.loads(out_json.read_text())
        print(f"loaded saved grid search from {out_json.name}: {best}")
        return best
    X, y, off, folds = _prepare(features, cat, offset)
    keys, rows, t0 = list(grid), [], time.time()
    for combo in itertools.product(*grid.values()):
        params = dict(zip(keys, combo))
        score = _cv_score(make_factory(**params), X, y, off, folds)
        rows.append({**params, "score": score})
        print(f"  {params}  ->  {score:.3f}%")
    res = pd.DataFrame(rows).sort_values("score")
    res.to_csv(out_csv, index=False)
    best = {k: rows[int(res.index[0])][k] for k in keys}          # exact values as tried (keeps ints as ints)
    out_json.write_text(json.dumps(best, indent=1))
    print(f"\n{len(rows)} combinations in {(time.time() - t0) / 60:.1f} min; best {res['score'].iloc[0]:.3f}%: {best}")
    return best


def tune(tag, make_factory, space, features, cat=(), offset=None, start=None,
         n_trials=60, timeout_min=20, force=False):
    """Optuna search for any model family. space(trial) -> params; make_factory(**params) -> factory.
    `start` = the standard settings, tried first so the search can only match or beat them."""
    import optuna
    out_json, out_csv = V2 / f"tuning_{_fname(tag)}.json", V2 / f"tuning_{_fname(tag)}.csv"
    if out_json.exists() and not force:
        best = json.loads(out_json.read_text())
        print(f"loaded saved tuning from {out_json.name} (pass force=True to re-tune): {best}")
        return best
    X, y, off, folds = _prepare(features, cat, offset)
    t0 = time.time()

    def objective(trial):
        def report(v, i):
            trial.report(v, i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return _cv_score(make_factory(**space(trial)), X, y, off, folds, report)

    def progress(study, trial):
        done = sum(t.state.name == "COMPLETE" for t in study.trials)
        state = "stopped early" if trial.state.name == "PRUNED" else (
            f"{trial.value:.3f}%" if trial.value is not None else trial.state.name.lower())
        best = f"{study.best_value:.3f}%" if done else "-"
        print(f"  attempt {trial.number:>3}: {state:<14} best so far {best}  "
              f"({done} complete, {(time.time() - t0) / 60:.1f} min)")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=1))
    if start:
        study.enqueue_trial(start)
    study.optimize(objective, n_trials=n_trials, timeout=timeout_min * 60, callbacks=[progress])
    best = space(optuna.trial.FixedTrial(study.best_params))
    out_json.write_text(json.dumps(best, indent=1))
    study.trials_dataframe().to_csv(out_csv, index=False)
    first = study.trials[0].value
    print(f"\nstandard settings scored {first:.3f}%; best found {study.best_value:.3f}% "
          f"after {len(study.trials)} attempts -> {out_json.name}")
    print("best settings:", best)
    return best


def rf_space(trial):
    depth = trial.suggest_categorical("max_depth", ["none", "12", "20", "30"])
    return dict(n_estimators=trial.suggest_int("n_estimators", 200, 800, step=100),
                max_features=trial.suggest_float("max_features", 0.1, 0.8),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20, log=True),
                max_samples=trial.suggest_float("max_samples", 0.5, 1.0),
                max_depth=None if depth == "none" else int(depth))


RF_START = dict(n_estimators=500, max_features=0.33, min_samples_leaf=2, max_samples=1.0, max_depth="none")

MLP_SHAPES = {"128": (128,), "256": (256,), "256-128": (256, 128), "512-256": (512, 256),
              "256-128-64": (256, 128, 64)}


def mlp_space(trial):
    return dict(hidden_layer_sizes=MLP_SHAPES[trial.suggest_categorical("layers", list(MLP_SHAPES))],
                alpha=trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
                learning_rate_init=trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
                batch_size=trial.suggest_categorical("batch_size", [64, 128, 256]),
                min_frequency=trial.suggest_int("min_frequency", 3, 30, log=True))


MLP_START = dict(layers="256-128", alpha=1e-3, learning_rate_init=1e-3, batch_size=128, min_frequency=10)


# ------------------------------------------------------------------ learning curve
LC_FILE = V2 / "learning_curve.csv"


def learning_curve(label, factory, features, cat=(), offset=None,
                   fractions=(0.1, 0.2, 0.35, 0.5, 0.75, 1.0), force=False):
    """Train on growing slices of each training fold, always test on the same full test fold.
    Slices are nested (10% is inside 20%, ...), from one fixed shuffle per fold. Saved to
    data/v2/learning_curve.csv; a label already there is loaded instead of re-run."""
    if LC_FILE.exists() and not force:
        prev = pd.read_csv(LC_FILE)
        if label in set(prev["model"]):
            print(f"'{label}' already in {LC_FILE.name} -- loaded (force=True to re-run)")
            return prev[prev["model"] == label]
    X, y, off, folds = _prepare(features, cat, offset)
    rows, t0 = [], time.time()
    for k in sorted(np.unique(folds)):
        tr_idx, te = np.where(folds != k)[0], folds == k
        order = np.random.default_rng(SEED + int(k)).permutation(tr_idx)
        for f in fractions:
            idx = order[:int(round(f * len(order)))]
            m = factory().fit(X.iloc[idx], (y - off)[idx])
            pred = m.predict(X[te]) + off[te]
            ape = np.abs(np.exp(pred - y[te]) - 1) * 100
            rows.append({"model": label, "fold": int(k), "fraction": f, "n_train": len(idx),
                         "median_ape": float(np.median(ape)), "mape": float(np.mean(ape))})
        print(f"  {label}: fold {k} done ({(time.time() - t0) / 60:.1f} min)")
    df = pd.DataFrame(rows)
    if LC_FILE.exists():
        old = pd.read_csv(LC_FILE)
        df_all = pd.concat([old[old["model"] != label], df], ignore_index=True)
    else:
        df_all = df
    df_all.to_csv(LC_FILE, index=False)
    return df


# ------------------------------------------------------------------ interpretation helpers
FEATURE_GROUPS = {
    "new-car price": ["f_new_price_variant"],
    "car identity (brand, model, variant)": ["brand", "model_base", "variant", "generation", "f_variant_id"],
    "age & usage": ["age", "age_months", "km_driven", "km_per_year", "f_owner_no", "reg_month_known", "mfg_gap"],
    "specifications": ["fuel", "transmission", "f_engine_cc", "f_body_type", "f_seats", "f_mileage_official"],
    "location & regulation": ["city_group", "ncr_zone", "years_to_eol", "out_of_state", "f_reg_state_code"],
    "seller, trust & paperwork": ["seller_type", "f_certified", "f_platform", "f_inventory_type", "f_car_type",
                                  "f_claim_warranty", "f_claim_no_odo_tamper", "f_claim_single_owner",
                                  "f_accident_free_strip", "f_has_inspection_report", "f_is_premium", "insurance"],
    "equipment & presentation": ["f_photo_count", "f_features_count", "f_has_sunroof", "f_has_auto_climate",
                                 "f_aftermarket_count", "cng_kit", "f_color"],
}

# ---- v2 feature set (after E9 was adopted): age-related columns use the effective registration
# year (manufacture year for re-registered cars). Same features, same order; v1 kept for reproducibility.
SWAP_E9 = {"age": "age_eff", "age_months": "age_months_eff",
           "years_to_eol": "years_to_eol_eff", "km_per_year": "km_per_year_eff"}
FINAL_V2_FEATURES = [SWAP_E9.get(c, c) for c in FINAL_FEATURES]
FEATURE_GROUPS_V2 = {g: [SWAP_E9.get(c, c) for c in cols] for g, cols in FEATURE_GROUPS.items()}
PRIMARY = "E9 T1 + effective age (re-registered cars)"          # the final model's log name


def fit_on_dev(factory, features, cat=(), offset=None):
    """Fit on ALL dev listings (never the holdout) -- for interpretation, not for scoring."""
    dev = load_dev()
    X = make_X(dev, features, cat)
    off = np.log(dev[offset].astype(float).values) if offset else np.zeros(len(dev))
    m = factory().fit(X, dev["log_price"].values - off)
    return m, X, dev, off


def _permute(X, cols, rng):
    Xp = X.copy()
    perm = rng.permutation(len(Xp))
    for c in cols:
        Xp[c] = Xp[c].iloc[perm].values          # same shuffle for every column in the group
    return Xp


def permutation_importance_cv(factory, features, cat=(), offset=None, groups=None, n_repeats=3):
    """Increase in median % error on each held-out fold when a feature group is shuffled
    (all its columns with the SAME shuffle, so correlated twins can't cover for each other).
    Mean and sd over folds x repeats."""
    X, y, off, folds = _prepare(features, cat, offset)
    groups = groups or {f: [f] for f in features}
    rows = []
    for k in sorted(np.unique(folds)):
        tr, te = folds != k, folds == k
        m = factory().fit(X[tr], (y - off)[tr])
        Xte, yte, ote = X[te], y[te], off[te]
        base = np.median(np.abs(np.exp(m.predict(Xte) + ote - yte) - 1)) * 100
        for r in range(n_repeats):
            rng = np.random.default_rng(SEED + 100 * int(k) + r)
            for g, cols in groups.items():
                p = m.predict(_permute(Xte, cols, rng)) + ote
                rows.append({"group": g, "fold": int(k), "repeat": r,
                             "increase": np.median(np.abs(np.exp(p - yte) - 1)) * 100 - base})
    d = pd.DataFrame(rows)
    return (d.groupby("group")["increase"].agg(mean="mean", sd="std")
             .sort_values("mean", ascending=False).round(3))


SEED_FILE = V2 / "seed_variance.csv"


def seed_variance(label, make_factory, params, features, cat=(), offset=None, seeds=(42, 1, 2, 3, 4), force=False):
    """Same model, same folds, different random seeds: how much does the score move on its own?"""
    if SEED_FILE.exists() and not force:
        prev = pd.read_csv(SEED_FILE)
        if label in set(prev["model"]):
            print(f"'{label}' already in {SEED_FILE.name} -- loaded")
            return prev[prev["model"] == label]
    X, y, off, folds = _prepare(features, cat, offset)
    rows = []
    for sd in seeds:
        fac = make_factory(**{**params, "random_state": sd})
        oof = np.zeros(len(y))
        for k in sorted(np.unique(folds)):
            tr, te = folds != k, folds == k
            oof[te] = fac().fit(X[tr], (y - off)[tr]).predict(X[te]) + off[te]
        ape = np.abs(np.exp(oof - y) - 1) * 100
        rows.append({"model": label, "seed": sd, "median_ape": float(np.median(ape)),
                     "fold_mean": float(np.mean(_fold_scores(y, oof, folds)))})
        print(f"  seed {sd}: median error {rows[-1]['median_ape']:.3f}%")
    df = pd.DataFrame(rows)
    pd.concat([pd.read_csv(SEED_FILE), df] if SEED_FILE.exists() else [df]).to_csv(SEED_FILE, index=False)
    return df

# ------------------------------------------------------------------ CatBoost + blending
class CatWrapper:
    """CatBoost with the same fit/predict interface as the other models.
    Category columns are passed to CatBoost natively (as text; missing -> 'missing')."""
    def __init__(self, **params):
        self.params = params

    def _prep(self, X):
        X = X.copy()
        cats = [c for c in X if isinstance(X[c].dtype, pd.CategoricalDtype)]
        for c in cats:
            X[c] = X[c].astype(object).where(X[c].notna(), "missing").astype(str)
        return X, cats

    def fit(self, X, y):
        from catboost import CatBoostRegressor
        X, cats = self._prep(X)
        self.model = CatBoostRegressor(**self.params)
        self.model.fit(X, y, cat_features=cats, verbose=False)
        return self

    def predict(self, X):
        return self.model.predict(self._prep(X)[0])


def catboost_factory(**overrides):
    params = dict(iterations=1500, learning_rate=0.06, depth=6, l2_leaf_reg=3.0,
                  loss_function="RMSE", random_seed=SEED, thread_count=-1, allow_writing_files=False)
    params.update(overrides)
    return lambda: CatWrapper(**params)


def _load_oofs(keys, dev):
    return np.column_stack([pd.read_csv(OOF_DIR / f"{_fname(k)}.csv").set_index("listing_id")["pred_log"]
                            .reindex(dev["listing_id"]).values for k in keys])


def _logged(key):
    return LOG.exists() and key in set(pd.read_csv(LOG).pipe(lambda l: l["name"] + " [" + l["scheme"] + "]"))


def _log_combo(name, scheme, dev, oof, features, notes):
    key = f"{name} [{scheme}]"
    y = dev["log_price"].values
    res = metrics(y, oof)
    folds = _fold_scores(y, oof, dev[FOLD_COLS[scheme]].values)
    _append(LOG, {"time": time.strftime("%Y-%m-%d %H:%M"), "name": name, "scheme": scheme,
                  "n_features": 0, **{k: round(v, 3) for k, v in res.items()},
                  "fold_std": round(float(np.std(folds)), 3), "fold_scores": " ".join(f"{f:.3f}" for f in folds),
                  "offset": "", "features": features, "notes": notes, "seconds": 0})
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"listing_id": dev["listing_id"], "pred_log": oof}).to_csv(OOF_DIR / f"{_fname(key)}.csv", index=False)
    print(f"{key:<48} median error {res['median_ape']:5.2f}% (fold spread +/-{np.std(folds):.2f})   "
          f"within 10%: {res['within_10']:5.1f}%")


def blend(name, keys, scheme="random", weights=None, notes=""):
    """VOTING: average of saved out-of-fold predictions (log scale). Every prediction averaged
    comes from a model that never saw that listing. Weights default to equal (no choosing)."""
    if _logged(f"{name} [{scheme}]"):
        print(f"'{name} [{scheme}]' already logged.")
        return
    dev = load_dev()
    w = np.ones(len(keys)) / len(keys) if weights is None else np.asarray(weights, float) / np.sum(weights)
    oof = _load_oofs(keys, dev) @ w
    _log_combo(name, scheme, dev, oof,
               "blend of: " + " + ".join(f"{wi:.2f}*{k}" for wi, k in zip(w, keys)), notes)


def stack(name, keys, scheme="random", notes=""):
    """STACKING: a linear meta-model (non-negative weights + intercept) learns how much to trust
    each base model, fitted fold by fold on out-of-fold predictions and applied to the held-out fold.
    Caveat (standard practice, stated in the report): the out-of-fold predictions used for training
    came from base models that saw the held-out fold, a negligible leak for 4-5 weights.
    Returns the weights fitted on all folds, for interpretation."""
    from sklearn.linear_model import LinearRegression
    dev = load_dev()
    P, y = _load_oofs(keys, dev), dev["log_price"].values
    full = LinearRegression(positive=True).fit(P, y)
    weights = {k: round(float(w), 3) for k, w in zip(keys, full.coef_)}
    if _logged(f"{name} [{scheme}]"):
        print(f"'{name} [{scheme}]' already logged. Weights: {weights}")
        return weights
    fold = dev[FOLD_COLS[scheme]].values
    oof = np.zeros(len(dev))
    for k in np.unique(fold):
        m = LinearRegression(positive=True).fit(P[fold != k], y[fold != k])
        oof[fold == k] = m.predict(P[fold == k])
    _log_combo(name, scheme, dev, oof, "stack of: " + " + ".join(keys),
               f"{notes} weights (all folds): {weights}, intercept {full.intercept_:.3f}")
    print(f"   learned weights: {weights}  (sum {full.coef_.sum():.3f})")
    return weights


def error_correlation(keys, scheme="random", labels=None):
    """Correlation between models' errors (log scale). Near 1 = they make the same mistakes,
    so combining them cannot help much."""
    dev = load_dev()
    E = _load_oofs(keys, dev) - dev["log_price"].values[:, None]
    return pd.DataFrame(np.corrcoef(E.T), index=labels or keys, columns=labels or keys).round(3)


# ------------------------------------------------------------------ the one-time final test
def holdout_frame():
    full = _full()
    return full[(full["holdout"] == 1) & (full["data_error"] == 0)].reset_index(drop=True)


CONFIRM = "experiments are finished"


def final_holdout(name, model_factory, features, cat=(), offset=None, confirm=""):
    """Train on ALL dev data, score ONCE on the holdout. Only call when experiments are finished."""
    if confirm != CONFIRM:
        raise RuntimeError("final_holdout() is the one-time final test. "
                           f"Pass confirm='{CONFIRM}' when you really are done.")
    done = _final_done(name)
    if done is not None:
        return done
    check_features(features)
    dev, hold = load_dev(), holdout_frame()
    off_d = np.log(dev[offset].astype(float).values) if offset else np.zeros(len(dev))
    off_h = np.log(hold[offset].astype(float).values) if offset else np.zeros(len(hold))
    m = model_factory().fit(make_X(dev, features, cat), dev["log_price"].values - off_d)
    pred = m.predict(make_X(hold, features, cat)) + off_h
    _log_final(name, hold, pred, " ".join(features))
    return pred


def final_holdout_stack(name, members, features, cat=(), offset=None, confirm=""):
    """Stacked prediction on the holdout.
    members: list of (oof_key, factory). Each member is trained on all dev data and predicts the
    holdout; the meta-model's weights come from the members' dev OUT-OF-FOLD predictions, so no
    holdout information is used anywhere."""
    if confirm != CONFIRM:
        raise RuntimeError(f"final_holdout_stack() is part of the one-time final test. "
                           f"Pass confirm='{CONFIRM}' when you really are done.")
    done = _final_done(name)
    if done is not None:
        return done
    from sklearn.linear_model import LinearRegression
    check_features(features)
    dev, hold = load_dev(), holdout_frame()
    off_d = np.log(dev[offset].astype(float).values) if offset else np.zeros(len(dev))
    off_h = np.log(hold[offset].astype(float).values) if offset else np.zeros(len(hold))
    P_dev = _load_oofs([k for k, _ in members], dev)                    # honest: out-of-fold
    meta = LinearRegression(positive=True).fit(P_dev, dev["log_price"].values)
    P_hold = np.column_stack([f().fit(make_X(dev, features, cat), dev["log_price"].values - off_d)
                               .predict(make_X(hold, features, cat)) + off_h for _, f in members])
    pred = meta.predict(P_hold)
    print("   meta weights:", {k: round(float(w), 3) for (k, _), w in zip(members, meta.coef_)})
    _log_final(name, hold, pred, "stack of: " + " + ".join(k for k, _ in members))
    return pred


def _final_done(name):
    """The final test runs once. If it already ran, reload that result instead of repeating it."""
    f = OOF_DIR / f"HOLDOUT_{_fname(name)}.csv"
    if not f.exists():
        return None
    row = pd.read_csv(FINAL_LOG).query("name == @name").iloc[-1]
    print(f"'{name}' was already scored on the holdout on {row['time']}: "
          f"median error {row['median_ape']:.2f}% -- reloading, not re-running")
    return pd.read_csv(f)["pred_log"].values


def _log_final(name, hold, pred, features):
    res = metrics(hold["log_price"].values, pred)
    _append(FINAL_LOG, {"time": time.strftime("%Y-%m-%d %H:%M"), "name": name, "n": len(hold),
                        **{k: round(v, 3) for k, v in res.items()}, "features": features})
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"listing_id": hold["listing_id"], "pred_log": pred}).to_csv(
        OOF_DIR / f"HOLDOUT_{_fname(name)}.csv", index=False)
    print(f"FINAL HOLDOUT  {name:<44} median error {res['median_ape']:5.2f}%   "
          f"within 10%: {res['within_10']:5.1f}%   R2 {res['r2_log']:.3f}   (n={len(hold)})")


def final_comparison(names):
    """Holdout results next to CarDekho's valuation, split into non-anchored / anchored.
    CarDekho's bias correction is the one estimated on the DEV set -- the holdout is never
    used to fit anything."""
    hold = holdout_frame()
    bm = hold[["listing_id"]].merge(pd.read_csv(BENCH, encoding="utf-8-sig"), on="listing_id", how="left")
    mid = ((bm["b_range_min"] + bm["b_range_max"]) / 2).values
    ratio = mid / hold["price"].values
    anchored = np.any([np.abs(ratio - r) < ANCHOR_TOL for r in ANCHOR_RATIOS], axis=0)
    dev_f = cardekho_frame()
    na_dev = ~dev_f["anchored"] & dev_f["mid"].notna()
    bias = np.median(np.log(dev_f.loc[na_dev, "mid"]) - dev_f.loc[na_dev, "log_price"])
    preds = {"CarDekho midpoint (raw)": np.log(mid),
             "CarDekho midpoint, bias-corrected (bias from dev)": np.log(mid) - bias}
    for n in names:
        preds[n] = pd.read_csv(OOF_DIR / f"HOLDOUT_{_fname(n)}.csv").set_index("listing_id")["pred_log"] \
                     .reindex(hold["listing_id"]).values
    rows = []
    for label, p in preds.items():
        for subset, m in [("all holdout", np.ones(len(hold), bool)),
                          ("non-anchored", ~anchored & ~np.isnan(mid)), ("anchored", anchored)]:
            ok = m & ~np.isnan(p)
            if ok.sum() < 5:
                continue
            r = metrics(hold["log_price"].values[ok], p[ok])
            rows.append({"listings": subset, "estimate": label, "n": int(ok.sum()),
                         **{k: round(r[k], 2) for k in ["median_ape", "mape", "within_10",
                                                        "ape_<3L", "ape_3-10L", "ape_10L+"]}})
    print(f"holdout: {len(hold)} listings ({anchored.sum()} anchored, {(~anchored).sum()} non-anchored)")
    return pd.DataFrame(rows).set_index(["listings", "estimate"]).sort_index()
