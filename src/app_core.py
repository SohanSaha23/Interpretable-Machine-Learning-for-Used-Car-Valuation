"""
Logic behind the demo app (app.py). Kept separate from the interface so it can be tested and
imported from a notebook.

Everything here reuses the project's own code and saved model:
    bench.py   -> data loading, derived features, feature list
    tco.py     -> the final model (models/final_lgbm.txt) and the ownership-cost engine
Nothing is downloaded: the app works only on files already in the project folder.

Calibration (price ranges, the "underpriced" z-score, the anomaly detector) uses the locked
holdout set -- 1,493 listings the model never saw while it was being built -- so the ranges
shown are honest out-of-sample ranges.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import bench
from tco import Assumptions, OwnershipEngine

SCRAPE_DATE = "2026-09-21"            # all listings were collected on this date
SCRAPE_YEAR, SCRAPE_MONTH = 2026, 9
AGE, AGEM, EOL, KMY = "age_eff", "age_months_eff", "years_to_eol_eff", "km_per_year_eff"
COMMERCIAL = r"\btour\b|pick ?up|cargo|yodha|supro|\bvan\b|ambulance|taxi|\bmaxx\b|hiace"

# Red-flag rules and weights: identical to notebooks/redflag_final.ipynb
W = {"underpriced": 3, "odometer": 2, "ncr_past_limit": 2, "heavy_use": 1, "owners_young": 1,
     "insurance_lapsed": 1, "fitness_expired": 1, "iforest": 1, "out_of_state": 0, "commercial": 0,
     "reregistered": 0}
Z_UNDER, Z_SEVERE = -2.5, -3.5
AGE_BINS = [-1, 1, 3, 5, 8, 12, 60]

# Fields describing the car model/variant (taken from listings of the same variant)
VARIANT_NUM = ["f_new_price_variant", "f_new_price_model_min", "f_engine_cc", "f_seats",
               "f_mileage_official", "f_features_count", "f_has_sunroof", "f_has_auto_climate",
               "f_is_premium", "f_variant_id", "f_model_id"]
VARIANT_CAT = ["generation", "fuel", "transmission", "f_body_type", "f_mileage_unit", "model"]
# Fields describing how the listing was presented (typical values for that kind of seller)
LISTING_NUM = ["f_certified", "f_claim_warranty", "f_claim_no_odo_tamper", "f_claim_single_owner",
               "f_accident_free_strip", "f_has_inspection_report", "f_photo_count", "f_aftermarket_count"]
LISTING_CAT = ["f_platform", "f_inventory_type", "f_car_type"]

FLAG_TEXT = {
    "underpriced": ("Price far below the market",
                    "The asking price is much lower than comparable cars. Genuine bargains exist, but this "
                    "is the most common sign of hidden damage, a flood or accident history, or a scam."),
    "odometer": ("Very low kilometres for its age",
                 "Under a quarter of the usual distance for a car this old. Possible odometer rollback; "
                 "check service records and wear on the pedals, seats and steering wheel."),
    "heavy_use": ("Very heavy use",
                  "More than three times the usual distance for its age (often taxi or fleet use). "
                  "Expect more wear on clutch, suspension and engine."),
    "owners_young": ("Many owners for a young car",
                     "Three or more owners within five years. Ask why it kept changing hands."),
    "ncr_past_limit": ("Past the Delhi-NCR age limit",
                       "In Delhi-NCR, diesel cars older than 10 years and petrol cars older than 15 "
                       "cannot be driven. It must be re-registered outside NCR or scrapped."),
    "insurance_lapsed": ("Insurance has lapsed",
                         "Driving without insurance is illegal, and a lapse can hide a claim history. "
                         "Renewal after a lapse also needs an inspection."),
    "fitness_expired": ("Fitness certificate expired",
                        "The car needs a fresh fitness test before it can be used legally."),
    "iforest": ("Unusual combination of details",
                "The anomaly detector finds this mix of price, age, kilometres and owners rare "
                "among real listings. Worth double-checking each detail."),
    "out_of_state": ("Registered in another state",
                     "Moving the registration to your state needs an NOC and road tax paid again."),
    "commercial": ("Commercial / taxi vehicle", "Commercial vehicles are valued differently."),
    "reregistered": ("Re-registered car",
                     "Registered two or more years after it was built, so it has likely been "
                     "re-registered. Its real age is counted from the manufacture year."),
}


def lakh(x):
    """Indian-style price text: Rs 4.85 lakh, Rs 1.25 crore."""
    if x is None or pd.isna(x):
        return "n/a"
    x = float(x)
    if abs(x) >= 1e7:
        return f"₹{x / 1e7:.2f} crore"
    if abs(x) >= 1e5:
        return f"₹{x / 1e5:.2f} lakh"
    return f"₹{x:,.0f}"


def _mode(s, default=None):
    s = s.dropna()
    return s.mode().iloc[0] if len(s) else default


class CarValuer:
    def __init__(self):
        self.eng = OwnershipEngine()
        self.model, self.feat, self.cat = self.eng.model, self.eng.feat, self.eng.cat
        self.dev = self.eng.dev
        self._catalogue()
        self._calibrate()

    # ------------------------------------------------------------------ choices for the form
    def _catalogue(self):
        d = self.dev
        self.brands = d["brand"].value_counts()
        full = bench._full()          # cities from all listings (location facts only, no prices)
        self.cities = (full.groupby("city").agg(n=("city", "size"), city_group=("city_group", _mode),
                                             ncr_zone=("ncr_zone", _mode), region=("region", _mode),
                                             state=("f_listing_state", _mode))
                       .sort_values("n", ascending=False))
        self.colours = [c for c in d["f_color"].value_counts().index if c != "others"]
        self.insurance_types = ["Comprehensive", "Zero Dep", "Third Party", "not stated"]

    def models_of(self, brand):
        return self.dev.loc[self.dev["brand"].eq(brand), "model_base"].value_counts()

    def variants_of(self, brand, model):
        d = self.dev[self.dev["brand"].eq(brand) & self.dev["model_base"].eq(model)]
        g = d.groupby("variant").agg(n=("variant", "size"), fuel=("fuel", _mode),
                                     transmission=("transmission", _mode),
                                     new_price=("f_new_price_variant", "median"),
                                     year_min=("year", "min"), year_max=("year", "max"))
        return g.sort_values("n", ascending=False)

    # ------------------------------------------------------------------ calibration on the holdout
    def _calibrate(self):
        h = bench.holdout_frame()
        h["commercial"] = self._commercial(h)
        h["pred_log"] = np.log(self.eng.market_value(h))
        h["resid_log"] = h["log_price"] - h["pred_log"]
        _, edges = pd.qcut(h["pred_log"], 5, retbins=True)
        edges[0], edges[-1] = -np.inf, np.inf
        self.edges = edges
        h["band"] = self._band(h["pred_log"])
        g = h.groupby("band")["resid_log"]
        self.rs = pd.DataFrame({"med": g.median(),
                                "mad": g.apply(lambda s: 1.4826 * np.median(np.abs(s - s.median()))),
                                "lo": g.quantile(0.10), "hi": g.quantile(0.90)})
        dv = self.dev.assign(ab=pd.cut(self.dev[AGE], AGE_BINS, labels=False))
        self.km_table = dv.groupby(["fuel", "ab"])[KMY].median()
        self.km_fallback = float(self.dev[KMY].median())
        h = self._signals(h)
        self.iforest = IsolationForest(n_estimators=300, contamination=0.02,
                                       random_state=bench.SEED).fit(self._if_features(h))
        self.hold = h.reset_index(drop=True)
        ape = (np.exp(h["pred_log"]) / h["price"] - 1).abs()
        self.hold_metrics = {"n": len(h), "median_ape": float(ape.median() * 100),
                             "within_10": float((ape <= 0.10).mean() * 100)}

    def _band(self, pred_log):
        return pd.cut(pred_log, self.edges, labels=False)

    @staticmethod
    def _commercial(d):
        return (d["model_base"].astype(str).str.contains(COMMERCIAL, case=False, regex=True)
                | d["variant"].fillna("").astype(str).str.contains(COMMERCIAL, case=False, regex=True))

    def _signals(self, f):
        f = f.copy()
        band = self._band(f["pred_log"])
        if "resid_log" in f:
            f["z_price"] = (f["resid_log"] - band.map(self.rs["med"])) / band.map(self.rs["mad"])
        else:
            f["z_price"] = np.nan
        ab = pd.cut(f[AGE], AGE_BINS, labels=False)
        exp_km = pd.Series(pd.MultiIndex.from_arrays([f["fuel"], ab]).map(self.km_table),
                           index=f.index).fillna(self.km_fallback)
        f["km_ratio"] = f[KMY] / exp_km
        return f

    @staticmethod
    def _if_features(f):
        return np.column_stack([f["z_price"].clip(-10, 10).fillna(0), np.log(f["km_ratio"].clip(0.01, 20)),
                                f[AGE], pd.to_numeric(f["f_owner_no"], errors="coerce").fillna(1), f["pred_log"]])

    # ------------------------------------------------------------------ build a car from the form
    def build(self, brand, model, variant, reg_year, km, owners, city, seller_type,
              reg_month=None, mfg_year=None, reg_state=None, colour=None, insurance="not stated",
              insurance_status="not listed", fitness_status="valid", cng_kit=False, asking_price=None):
        d = self.dev
        same = d[d["brand"].eq(brand) & d["model_base"].eq(model) & d["variant"].eq(variant)]
        if same.empty:
            same = d[d["brand"].eq(brand) & d["model_base"].eq(model)]
        sellers = d[d["seller_type"].eq(seller_type)]
        pool = same[same["seller_type"].eq(seller_type)]
        pool = pool if len(pool) else sellers
        city_info = self.cities.loc[city]

        r = {"brand": brand, "model_base": model, "variant": variant}
        for c in VARIANT_NUM:
            r[c] = pd.to_numeric(same[c], errors="coerce").median()
        for c in VARIANT_CAT:
            r[c] = _mode(same[c], "")
        for c in ["f_variant_id", "f_model_id", "f_seats"]:
            r[c] = _mode(pd.to_numeric(same[c], errors="coerce"), np.nan)
        for c in LISTING_NUM:
            r[c] = pd.to_numeric(pool[c], errors="coerce").median()
        for c in LISTING_CAT:
            r[c] = _mode(pool[c], np.nan)

        state_code = reg_state or sorted(bench.STATE_CODES.get(str(city_info["state"]), {"XX"}))[0]
        mfg_year = mfg_year or reg_year
        r.update({
            "year": reg_year, "f_reg_year": reg_year, "f_reg_month": reg_month,
            "f_ov_year_of_manufacture": mfg_year, "km_driven": km, "f_km": km,
            "f_owner_no": owners, "owner_count": owners, "city": city,
            "city_group": city_info["city_group"], "ncr_zone": city_info["ncr_zone"],
            "region": city_info["region"], "f_listing_state": city_info["state"],
            "f_reg_state_code": state_code, "f_rto_code": state_code,
            "seller_type": seller_type, "is_dealer": seller_type == "dealer",
            "f_color": colour or _mode(same["f_color"], "others"), "f_ov_insurance": insurance,
            "f_ov_alternate_fuel": "CNG" if cng_kit else "", "scrape_date": SCRAPE_DATE,
            "f_dealer_id": 0, "doc_text": "", "listing_id": "your-car",
        })
        age = SCRAPE_YEAR - reg_year
        r["age"] = age
        r["years_to_eol"] = (10 if r["fuel"] == "Diesel" else 15) - age
        r["km_per_year"] = km / max(age, 1)
        r["price"] = asking_price if asking_price else r["f_new_price_variant"]
        row = bench.derive(pd.DataFrame([r]))
        row["insurance_status"], row["fitness_status"] = insurance_status, fitness_status
        row["commercial"] = self._commercial(row)
        row["unavailable"] = 0
        row["asking_price"] = asking_price
        return row

    # ------------------------------------------------------------------ analysis
    def value(self, row, asking_price=None):
        row = row.copy()
        fair = float(self.eng.market_value(row)[0])
        pred_log = np.log(fair)
        row["pred_log"] = pred_log
        band = int(self._band(pd.Series([pred_log]))[0])
        cal = self.rs.loc[band]
        out = {"fair": fair, "low": fair * np.exp(cal["lo"]), "high": fair * np.exp(cal["hi"]),
               "new_price": float(row["new_price"].iloc[0]),
               "new_price_source": str(row["new_price_source"].iloc[0])}
        out["retained_pct"] = fair / out["new_price"] * 100 if out["new_price"] else np.nan
        if asking_price:
            row["resid_log"] = np.log(asking_price) - pred_log
            out["asking"] = asking_price
            out["diff_pct"] = (asking_price / fair - 1) * 100
        f = self._signals(row)
        out["z_price"] = float(f["z_price"].iloc[0]) if asking_price else np.nan
        out["flags"], out["risk_score"] = self.flags(f, has_price=bool(asking_price))
        out["risk_level"] = ("none" if out["risk_score"] == 0 else "low" if out["risk_score"] <= 2
                             else "medium" if out["risk_score"] <= 4 else "high")
        out["verdict"] = self.verdict(out)
        return out

    def flags(self, f, has_price=True):
        r = f.iloc[0]
        private = not bool(r["commercial"])
        owners = pd.to_numeric(r["f_owner_no"], errors="coerce")
        fl = {
            "underpriced": has_price and private and r["z_price"] <= Z_UNDER,
            "odometer": private and r[AGE] >= 4 and r["km_ratio"] < 0.25,
            "heavy_use": private and r["km_ratio"] > 3,
            "owners_young": owners >= 3 and r[AGE] <= 5,
            "ncr_past_limit": r["ncr_zone"] != "Non-NCR" and r[EOL] <= 0,
            "insurance_lapsed": r["insurance_status"] == "lapsed",
            "fitness_expired": r["fitness_status"] == "expired",
            "iforest": has_price and bool(self.iforest.predict(self._if_features(f))[0] == -1),
            "out_of_state": r["out_of_state"] == 1,
            "commercial": bool(r["commercial"]),
            "reregistered": r["reregistered"] == 1,
        }
        fl = {k: bool(v) for k, v in fl.items()}
        score = sum(W[k] for k, v in fl.items() if v)
        if has_price and private and r["z_price"] <= Z_SEVERE:
            score += 1
        return fl, int(score)

    @staticmethod
    def verdict(v):
        if "asking" not in v:
            return None
        if v["flags"]["underpriced"]:
            return ("warn", "Suspiciously cheap",
                    f"{abs(v['diff_pct']):.0f}% below the fair price. Inspect it carefully before paying anything.")
        if v["asking"] < v["low"]:
            return ("good", "Good deal", f"{abs(v['diff_pct']):.0f}% below the fair price, within the normal range of bargains.")
        if v["asking"] > v["high"]:
            return ("bad", "Overpriced", f"{v['diff_pct']:.0f}% above the fair price. There is room to negotiate.")
        return ("ok", "Fair price", f"Within the usual range for this car ({v['diff_pct']:+.0f}% vs the estimate).")

    def explain(self, row, top=7):
        """Why this price: SHAP contributions from LightGBM, as % effects on the price."""
        X = bench.make_X(row, self.feat, self.cat)
        contrib = self.model.predict(X, pred_contrib=True)[0]
        c = pd.Series(contrib[:-1], index=self.feat)
        groups = {"Age": ["age_eff", "age_months_eff", "years_to_eol_eff", "reg_month_known", "mfg_gap"],
                  "Kilometres": ["km_driven", "km_per_year_eff"],
                  "Model & variant": ["brand", "model_base", "variant", "generation", "f_variant_id",
                                      "f_body_type", "f_seats", "f_engine_cc", "f_is_premium",
                                      "f_new_price_variant", "f_mileage_official"],
                  "Fuel & gearbox": ["fuel", "transmission", "cng_kit"],
                  "Location": ["city_group", "ncr_zone", "out_of_state", "f_reg_state_code"],
                  "Owners": ["f_owner_no", "f_claim_single_owner"],
                  "Features & extras": ["f_features_count", "f_has_sunroof", "f_has_auto_climate",
                                        "f_aftermarket_count", "f_color"],
                  "Seller & listing": ["seller_type", "f_certified", "f_platform", "f_inventory_type",
                                       "f_car_type", "f_claim_warranty", "f_claim_no_odo_tamper",
                                       "f_accident_free_strip", "f_has_inspection_report", "f_photo_count"],
                  "Insurance": ["insurance"]}
        g = pd.Series({k: c[[x for x in v if x in c]].sum() for k, v in groups.items()})
        pct = (np.exp(g) - 1) * 100
        return pct.reindex(pct.abs().sort_values(ascending=False).index).head(top)

    def curve(self, row, years=7, annual_km=10_000):
        """Expected market value over the next few years."""
        vals = [float(self.eng.market_value(row, y, annual_km)[0]) if y else float(self.eng.market_value(row)[0])
                for y in range(years + 1)]
        # A car does not gain value as it ages: where the model wiggles upwards (rare very old
        # cars), carry the previous value forward.
        vals = np.minimum.accumulate(vals)
        return pd.DataFrame({"year": [SCRAPE_YEAR + y for y in range(years + 1)], "value": vals})

    def ownership(self, row, price, years=3, annual_km=10_000, fuel_prices=None):
        a = Assumptions(years=years, annual_km=annual_km)
        if fuel_prices:
            a.fuel_price.update(fuel_prices)
        r = row.copy()
        r["price"] = price
        return self.eng.estimate(r, a).iloc[0], a

    # ------------------------------------------------------------------ test listings
    def test_listing(self, i):
        r = self.hold.iloc[[i]].copy()
        return r
