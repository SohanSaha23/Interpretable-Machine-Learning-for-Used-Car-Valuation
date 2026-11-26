"""
Total cost of ownership (TCO) engine -- rebuilt on the FINAL model (E9).

    loss on resale = asking price - predicted market value after N years   (final model)
    fuel           = km / real-world mileage * fuel price                  (listing + scraped data)
    servicing      = scheduled service cost per year                       (hand-collected sheet)
    insurance      = rate * average market value * N                       (assumption)

Usage:
    from tco import OwnershipEngine, Assumptions
    eng = OwnershipEngine()                      # trains once, then caches models/final_lgbm.txt
    out = eng.estimate(bench.load_dev(), Assumptions(years=3, annual_km=10_000))
    print(eng.explain(rows.iloc[[0]]))

What is DATA and what is an ASSUMPTION (state this in the report):
    data        : asking price, model predictions, official mileage, service schedules
    assumptions : fuel prices, real-world mileage factor, insurance rate, EV cost per km
All assumptions live in `Assumptions`, so they are visible and easy to change.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import bench

LUXURY = {"mercedes-benz", "bmw", "audi", "jaguar", "land rover", "volvo", "lexus", "porsche",
          "mini", "bentley", "maserati", "rolls-royce", "lamborghini", "ferrari"}
CC_BANDS = [0, 1000, 1200, 1500, 2000, 2500, 10_000]
MODEL_FILE = Path("models/final_lgbm.txt")
AGE, AGEM, EOL, KMY = "age_eff", "age_months_eff", "years_to_eol_eff", "km_per_year_eff"


@dataclass
class Assumptions:
    years: int = 3
    annual_km: int = 10_000
    # Rs per litre (petrol, diesel, lpg) or per kg (cng). Update to current local prices.
    fuel_price: dict = field(default_factory=lambda: {
        "petrol": 95.0, "diesel": 88.0, "cng": 76.0, "lpg": 60.0})
    ev_cost_per_km: float = 1.5          # electricity cost per km for EVs
    real_world_factor: float = 0.75      # real mileage as a share of the official (ARAI) figure
    insurance_rate: float = 0.025        # yearly premium as a share of market value (rule of thumb)
    service_km_basis: int = 10_000       # schedules assume ~10,000 km/year; more km -> more services


def _norm(s):
    return s.fillna("").astype(str).str.strip().str.lower()


class OwnershipEngine:
    def __init__(self, root=".", refit=False):
        root = Path(root)
        self.dev = bench.load_dev()
        self.feat, self.cat = bench.FINAL_V2_FEATURES, bench.FINAL_CAT
        self._load_model(root, refit)
        self.model_cc = self.dev.groupby(["brand", "model_base", self._fuelk(self.dev)])["f_engine_cc"].median()
        self.model_cc2 = self.dev.groupby(["brand", "model_base"])["f_engine_cc"].median()
        self._load_mileage(root / "data/svc/mileage.csv")
        self._load_service(root / "data/svc/service_manual.csv")

    # ------------------------------------------------------------------ model
    def _load_model(self, root, refit):
        import lightgbm as lgb
        path = root / MODEL_FILE
        if path.exists() and not refit:
            self.model = lgb.Booster(model_file=str(path))
            print(f"[tco] loaded {path} (trained on the development set)")
            return
        params = json.loads((bench.V2 / "tuning_E6d_lgbm.json").read_text())
        m, _, _, _ = bench.fit_on_dev(bench.lgbm_factory(**params), self.feat,
                                      cat=self.cat, offset=bench.FINAL_OFFSET)
        path.parent.mkdir(parents=True, exist_ok=True)
        m.booster_.save_model(str(path))
        json.dump({"features": self.feat, "cat": self.cat, "offset": bench.FINAL_OFFSET,
                   "params": params, "model": bench.PRIMARY, "trained_on": "development set (holdout excluded)"},
                  open(path.with_suffix(".json"), "w"), indent=1)
        self.model = m.booster_
        print(f"[tco] trained the final model and saved it to {path}")

    def market_value(self, df, years_ahead=0, annual_km=10_000):
        """Market value now, or after `years_ahead` more years and km."""
        f = df.copy()
        if years_ahead:
            f[AGE] = f[AGE] + years_ahead
            f[AGEM] = f[AGEM] + 12 * years_ahead
            f[EOL] = f[EOL] - years_ahead
            f["km_driven"] = f["km_driven"] + years_ahead * annual_km
            f[KMY] = f["km_driven"] / f[AGE].clip(lower=1)
            f["f_owner_no"] = pd.to_numeric(f["f_owner_no"], errors="coerce").fillna(1) + 1   # you become an owner
        X = bench.make_X(f, self.feat, self.cat)
        return np.exp(self.model.predict(X)) * pd.to_numeric(f["new_price"], errors="coerce").values

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _fuelk(df):
        return _norm(df["fuel"])

    def _cc(self, df):
        cc = pd.to_numeric(df.get("f_engine_cc"), errors="coerce")
        k3 = pd.MultiIndex.from_arrays([df["brand"], df["model_base"], self._fuelk(df)])
        k2 = pd.MultiIndex.from_arrays([df["brand"], df["model_base"]])
        cc = cc.fillna(pd.Series(k3.map(self.model_cc), index=df.index))
        return cc.fillna(pd.Series(k2.map(self.model_cc2), index=df.index))

    @staticmethod
    def _band(cc):
        return pd.cut(cc, CC_BANDS, labels=False)

    # ------------------------------------------------------------------ mileage
    def _load_mileage(self, path):
        self.mil_model = self.mil_fb = None
        if not path.exists():
            print(f"[tco] {path} not found -- listing mileage and estimates only")
            return
        m = pd.read_csv(path, encoding="utf-8-sig")
        m = m[m["unit"].isin(["kmpl", "km/kg"])].copy()
        m["fuel_k"] = _norm(m["fuel"])
        self.mil_model = m.groupby(["brand", "model_base", "fuel_k"])["mileage"].median()
        k = pd.MultiIndex.from_arrays([m["brand"], m["model_base"], m["fuel_k"]])
        m["band"] = self._band(pd.Series(k.map(self.model_cc), index=m.index))
        self.mil_fb = [m.groupby(["fuel_k", "band"])["mileage"].median(),
                       m.groupby("fuel_k")["mileage"].median()]

    def mileage(self, df):
        """Official mileage: the listing's own figure first, then the model page, then similar cars."""
        out = pd.to_numeric(df.get("f_mileage_official"), errors="coerce")
        src = pd.Series(np.where(out.notna(), "listing (official)", "none"), index=df.index)
        fuel, band = self._fuelk(df), self._band(self._cc(df))
        steps = []
        if self.mil_model is not None:
            steps = [("model page (official)", self.mil_model, [df["brand"], df["model_base"], fuel]),
                     ("estimated: similar cars", self.mil_fb[0], [fuel, band]),
                     ("estimated: fuel average", self.mil_fb[1], [fuel])]
        for label, table, keys in steps:
            need = out.isna()
            if not need.any():
                break
            idx = pd.MultiIndex.from_arrays([k[need] for k in keys]) if len(keys) > 1 else keys[0][need]
            val = pd.Series(idx.map(table), index=df.index[need])
            hit = val.notna()
            if hit.any():
                out.loc[val.index[hit]] = val[hit].values
                src.loc[val.index[hit]] = label
        return out, src

    # ------------------------------------------------------------------ servicing
    def _load_service(self, path):
        self.svc = self.svc_model = self.svc_fuel = self.svc_coef = None
        self.svc_n = 0
        if not path.exists():
            print(f"[tco] {path} not found -- servicing left out")
            return
        s = pd.read_csv(path, encoding="utf-8-sig")
        yrs = pd.to_numeric(s.get("years_if_not_5"), errors="coerce").fillna(5)
        rows = []
        for fuel in ["petrol", "diesel", "cng"]:
            v = pd.to_numeric(s[f"{fuel}_5yr_rs"].astype(str).str.replace(r"[^\d.]", "", regex=True),
                              errors="coerce")
            ok = v > 0
            rows.append(pd.DataFrame({"brand": s.loc[ok, "brand"], "model_base": s.loc[ok, "model_base"],
                                      "fuel_k": fuel, "annual": v[ok] / yrs[ok]}))
        d = pd.concat(rows, ignore_index=True)
        self.svc_n = len(d)
        if d.empty:
            print("[tco] service sheet is still empty -- servicing left out of the totals")
            return
        self.svc = d.groupby(["brand", "model_base", "fuel_k"])["annual"].median()
        self.svc_model = d.groupby(["brand", "model_base"])["annual"].median()
        self.svc_fuel = d.groupby("fuel_k")["annual"].median()
        self.svc_all = float(d["annual"].median())
        d["cc"] = self._cc(d.assign(f_engine_cc=np.nan, fuel=d["fuel_k"]))
        d = d.dropna(subset=["cc"])
        if len(d) >= 8:
            X = self._svc_design(d)
            self.svc_coef, *_ = np.linalg.lstsq(X, np.log(d["annual"].values), rcond=None)
        print(f"[tco] service sheet: {self.svc_n} model-fuel entries"
              + (f"; regression fitted on {len(d)}" if self.svc_coef is not None else "; too few for a regression"))

    @staticmethod
    def _svc_design(d):
        f = d["fuel_k"] if "fuel_k" in d else _norm(d["fuel"])
        return np.column_stack([np.ones(len(d)), np.log(d["cc"].clip(600, 6000)),
                                f.eq("diesel"), f.eq("cng"),
                                d["brand"].str.lower().isin(LUXURY)]).astype(float)

    def service(self, df):
        out = pd.Series(np.nan, index=df.index)
        src = pd.Series("none", index=df.index)
        if self.svc is None:
            return out, src
        fuel = self._fuelk(df)
        for label, table, keys in [("hand-collected", self.svc, [df["brand"], df["model_base"], fuel]),
                                   ("hand-collected (other fuel)", self.svc_model, [df["brand"], df["model_base"]])]:
            need = out.isna()
            if not need.any():
                break
            val = pd.Series(pd.MultiIndex.from_arrays([k[need] for k in keys]).map(table), index=df.index[need])
            hit = val.notna()
            if hit.any():
                out.loc[val.index[hit]] = val[hit].values
                src.loc[val.index[hit]] = label
        need = out.isna()
        if need.any() and self.svc_coef is not None:
            d = df.loc[need].assign(cc=self._cc(df.loc[need]), fuel_k=fuel[need]).dropna(subset=["cc"])
            if len(d):
                out.loc[d.index] = np.exp(self._svc_design(d) @ self.svc_coef)
                src.loc[d.index] = "estimated: regression"
        need = out.isna()
        if need.any():
            out.loc[need] = fuel[need].map(self.svc_fuel).fillna(self.svc_all)
            src.loc[need] = "estimated: fuel average"
        return out, src

    # ------------------------------------------------------------------ total
    def estimate(self, df, a=None):
        a = a or Assumptions()
        km = a.years * a.annual_km
        out = pd.DataFrame(index=df.index)
        out["price"] = pd.to_numeric(df["price"], errors="coerce")
        out["value_now"] = self.market_value(df)
        out["value_after"] = self.market_value(df, a.years, a.annual_km)
        out["overpay"] = out["price"] - out["value_now"]
        out["depreciation"] = out["value_now"] - out["value_after"]
        out["loss_on_resale"] = out["price"] - out["value_after"]

        mil, msrc = self.mileage(df)
        fuel = self._fuelk(df)
        unit_price = fuel.replace({"hybrid": "petrol"}).map(a.fuel_price)
        out["mileage_official"], out["mileage_source"] = mil, msrc
        out["fuel_cost"] = km / (mil * a.real_world_factor) * unit_price
        ev = fuel.eq("electric")
        out.loc[ev, "fuel_cost"] = km * a.ev_cost_per_km
        out.loc[ev, "mileage_source"] = "electric: cost per km"

        svc, ssrc = self.service(df)
        out["service_cost"] = svc * a.years * max(1.0, a.annual_km / a.service_km_basis)
        out["service_source"] = ssrc

        out["insurance_cost"] = a.insurance_rate * (out["value_now"] + out["value_after"]) / 2 * a.years
        parts = ["loss_on_resale", "fuel_cost", "service_cost", "insurance_cost"]
        out["total"] = out[parts].sum(axis=1, min_count=1)
        out["per_km"] = out["total"] / km
        out["missing_parts"] = out[parts].isna().apply(lambda r: ", ".join(r.index[r]), axis=1)
        return out

    def explain(self, row, a=None):
        """Plain-English breakdown for one listing (a one-row DataFrame)."""
        a = a or Assumptions()
        r = self.estimate(row, a).iloc[0]
        L = lambda x: "n/a" if pd.isna(x) else f"Rs {x:,.0f}"
        over = (f"; you'd pay {L(r.overpay)} over its estimated value" if r.overpay > 0
                else f"; priced {L(-r.overpay)} below its estimated value")
        return "\n".join([
            f"Owning this car for {a.years} years at {a.annual_km:,} km/year:",
            f"  Loss on resale  {L(r.loss_on_resale)}  (worth about {L(r.value_after)} in {a.years} years{over})",
            f"  Fuel            {L(r.fuel_cost)}  ({r.mileage_source})",
            f"  Servicing       {L(r.service_cost)}  ({r.service_source})",
            f"  Insurance       {L(r.insurance_cost)}  (assumed {a.insurance_rate:.1%} of value per year)",
            f"  TOTAL           {L(r.total)}  = Rs {r.per_km:.1f} per km",
        ])
