"""
Used-car advisor -- demo app for the project.

Run from the project folder:
    pip install streamlit          (once)
    streamlit run app.py

Fair price (final LightGBM model), red-flag checks and ownership cost, all from the files in
this folder. No internet access is needed and nothing is downloaded.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_core import FLAG_TEXT, SCRAPE_YEAR, CarValuer, lakh
from car_art import car_svg

st.set_page_config(page_title="Used Car Advisor", page_icon="🚗", layout="wide")

TEAL, RED, AMBER, GREEN, INK, MUTED = "#0f766e", "#b42318", "#b54708", "#067647", "#1d2939", "#667085"
st.markdown(f"""
<style>
  .block-container {{padding-top: 1.6rem; max-width: 1250px;}}
  h1, h2, h3 {{letter-spacing: -0.01em;}}
  .hero {{border-radius: 14px; padding: 18px 22px; background: linear-gradient(135deg, #0f766e 0%, #155e75 100%);
          color: white; margin-bottom: 14px;}}
  .hero h1 {{color: white; font-size: 1.75rem; margin: 0 0 2px 0;}}
  .hero p {{margin: 0; opacity: .9;}}
  .card {{border: 1px solid #e4e7ec; border-radius: 12px; padding: 16px 18px; background: #ffffff; height: 100%;}}
  .label {{color: {MUTED}; font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; margin-bottom: 2px;}}
  .big {{font-size: 2.1rem; font-weight: 700; color: {INK}; line-height: 1.15;}}
  .mid {{font-size: 1.25rem; font-weight: 650; color: {INK};}}
  .sub {{color: {MUTED}; font-size: .92rem;}}
  .pill {{display: inline-block; padding: 3px 11px; border-radius: 999px; font-weight: 650; font-size: .88rem;}}
  .flag {{border-left: 4px solid {AMBER}; background: #fffaeb; padding: 9px 12px; border-radius: 6px; margin-bottom: 8px;}}
  .flag.info {{border-left-color: #98a2b3; background: #f9fafb;}}
  .flag b {{color: {INK};}}
  .flag div {{color: #475467; font-size: .9rem;}}
  .cost-row {{display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px dashed #eaecf0;}}
  .cost-row:last-child {{border-bottom: none; font-weight: 700;}}
  .carbox {{display: flex; justify-content: center; padding: 6px 0 0 0;}}
  @media (prefers-color-scheme: dark) {{
    .card {{background: #101828; border-color: #344054;}}
    .big, .mid, .flag b {{color: #f2f4f7;}}
    .flag {{background: #2a1f0b;}} .flag.info {{background: #1d2939;}}
    .flag div {{color: #d0d5dd;}}
  }}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model and data (a few seconds)...")
def load():
    return CarValuer()


V = load()
LEVEL = {"none": ("No red flags", GREEN, "#ecfdf3"), "low": ("Low risk", "#175cd3", "#eff8ff"),
         "medium": ("Medium risk", AMBER, "#fffaeb"), "high": ("High risk", RED, "#fef3f2")}
VERDICT = {"good": (GREEN, "#ecfdf3"), "ok": ("#175cd3", "#eff8ff"),
           "bad": (AMBER, "#fffaeb"), "warn": (RED, "#fef3f2")}


def pill(text, fg, bg):
    return f'<span class="pill" style="color:{fg};background:{bg}">{text}</span>'


# ---------------------------------------------------------------- results panels
def show_results(row, asking=None, actual_note=None, key="x"):
    r = row.iloc[0]
    v = V.value(row, asking)

    left, mid, right = st.columns([1.15, 1.1, 1.1])
    with left:
        title = f"{r['brand']} {r['model_base']}"
        st.markdown(f'<div class="card"><div class="mid">{title}</div>'
                    f'<div class="sub">{r["variant"]} · {r["fuel"]} · {r["transmission"]} · {r["f_body_type"]}</div>'
                    f'<div class="carbox">{car_svg(r["f_body_type"], r["f_color"])}</div>'
                    f'<div class="sub">Registered {int(r["year"])} · {r["km_driven"]:,.0f} km · '
                    f'{int(r["f_owner_no"]) if pd.notna(r["f_owner_no"]) else "?"} owner(s) · {r["city"]}</div>'
                    f'</div>', unsafe_allow_html=True)
    with mid:
        retained = f"{v['retained_pct']:.0f}% of today's new price ({lakh(v['new_price'])})" \
            if pd.notna(v["retained_pct"]) else ""
        st.markdown(f'<div class="card"><div class="label">Fair market price</div>'
                    f'<div class="big">{lakh(v["fair"])}</div>'
                    f'<div class="sub">Usual range {lakh(v["low"])} – {lakh(v["high"])}</div>'
                    f'<div class="sub" style="margin-top:8px">Holds {retained}</div>'
                    f'<div class="sub" style="margin-top:8px;font-size:.8rem">8 in 10 comparable test listings were '
                    f'priced inside this range. Prices as of Sept {SCRAPE_YEAR}.</div></div>',
                    unsafe_allow_html=True)
    with right:
        lv = LEVEL[v["risk_level"]]
        html = f'<div class="card"><div class="label">Asking price check</div>'
        if v["verdict"]:
            kind, head, text = v["verdict"]
            fg, bg = VERDICT[kind]
            html += (f'<div class="big">{lakh(asking)}</div>{pill(head, fg, bg)}'
                     f'<div class="sub" style="margin-top:6px">{text}</div>')
        else:
            html += '<div class="sub">Enter an asking price to check it against the fair price.</div>'
        if actual_note:
            html += f'<div class="sub" style="margin-top:6px">{actual_note}</div>'
        html += (f'<div class="label" style="margin-top:14px">Red-flag check</div>'
                 f'{pill(lv[0], lv[1], lv[2])} <span class="sub">score {v["risk_score"]}</span></div>')
        st.markdown(html, unsafe_allow_html=True)

    st.write("")
    a, b = st.columns([1, 1])
    with a:
        st.subheader("Red flags")
        on = [k for k, x in v["flags"].items() if x]
        warn = [k for k in on if k not in ("out_of_state", "commercial", "reregistered")]
        info = [k for k in on if k in ("out_of_state", "commercial", "reregistered")]
        if not on:
            st.success("Nothing unusual found in the price, kilometres, owners or paperwork.")
        for k in warn + info:
            head, text = FLAG_TEXT[k]
            cls = "flag info" if k in info else "flag"
            st.markdown(f'<div class="{cls}"><b>{head}</b><div>{text}</div></div>', unsafe_allow_html=True)
        if not asking:
            st.caption("Price-based checks (too cheap, unusual combination) need an asking price.")
    with b:
        st.subheader("Why this price")
        ex = V.explain(row).rename("effect").reset_index().rename(columns={"index": "factor"})
        ex["direction"] = np.where(ex["effect"] >= 0, "raises value", "lowers value")
        ex["label"] = ex["effect"].map(lambda x: f"{x:+.0f}%")
        base = alt.Chart(ex).encode(y=alt.Y("factor:N", sort=None, title=None))
        bars = base.mark_bar(cornerRadius=3).encode(
            x=alt.X("effect:Q", title="effect on resale value vs an average used car (%)"),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["raises value", "lowers value"],
                                                           range=[TEAL, "#d92d20"]), legend=None),
            tooltip=["factor", alt.Tooltip("effect:Q", format="+.1f")])
        pos = base.transform_filter("datum.effect >= 0").mark_text(align="left", dx=4, color=MUTED).encode(
            x="effect:Q", text="label:N")
        neg = base.transform_filter("datum.effect < 0").mark_text(align="right", dx=-4, color=MUTED).encode(
            x="effect:Q", text="label:N")
        st.altair_chart((bars + pos + neg).properties(height=250), use_container_width=True)
        st.caption("SHAP contributions from the LightGBM model, grouped. The model predicts the share of "
                   "the new-car price a car keeps.")

    st.write("")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Ownership cost")
        y1, y2 = st.columns(2)
        years = y1.slider("Years you'll keep it", 1, 7, 3, key=f"yrs_{key}")
        km = y2.select_slider("Km per year", [5_000, 7_500, 10_000, 12_500, 15_000, 20_000, 25_000],
                              10_000, key=f"km_{key}", format_func=lambda x: f"{x:,}")
        with st.expander("Fuel prices used (₹ per litre / kg)"):
            f1, f2, f3 = st.columns(3)
            fp = {"petrol": f1.number_input("Petrol", 50.0, 200.0, 95.0, 0.5, key=f"p_{key}"),
                  "diesel": f2.number_input("Diesel", 50.0, 200.0, 88.0, 0.5, key=f"d_{key}"),
                  "cng": f3.number_input("CNG", 40.0, 200.0, 76.0, 0.5, key=f"c_{key}")}
        price = asking or v["fair"]
        o, assume = V.ownership(row, price, years, km, fp)
        rows = [("Loss on resale", o["loss_on_resale"], f"buy at {lakh(price)}, worth about {lakh(o['value_after'])} after {years} yr"),
                ("Fuel", o["fuel_cost"], o["mileage_source"]),
                ("Servicing", o["service_cost"], o["service_source"]),
                ("Insurance", o["insurance_cost"], f"assumed {assume.insurance_rate:.1%} of value a year")]
        html = '<div class="card">'
        for name, val, note in rows:
            html += (f'<div class="cost-row"><span>{name}<br><span class="sub" style="font-size:.78rem">{note}</span>'
                     f'</span><span>{lakh(val)}</span></div>')
        html += (f'<div class="cost-row"><span>Total for {years} yr · {years * km:,} km</span>'
                 f'<span>{lakh(o["total"])} &nbsp;·&nbsp; ₹{o["per_km"]:.1f}/km</span></div></div>')
        st.markdown(html, unsafe_allow_html=True)
    with c2:
        st.subheader("Expected value over time")
        cv = V.curve(row, years=7, annual_km=km)
        cv["lakh"] = cv["value"] / 1e5
        line = alt.Chart(cv).mark_line(point=alt.OverlayMarkDef(color=TEAL, size=60), color=TEAL, strokeWidth=3).encode(
            x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("lakh:Q", title="₹ lakh", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("year:O"), alt.Tooltip("lakh:Q", format=".2f", title="₹ lakh")])
        st.altair_chart(line.properties(height=280), use_container_width=True)
        st.caption(f"Model prediction as the car ages, at {km:,} km a year and one more owner.")


# ---------------------------------------------------------------- page
st.markdown('<div class="hero"><h1>Used Car Advisor</h1>'
            '<p>Fair price · red flags · ownership cost, from an interpretable ML model trained on '
            f'{len(V.dev):,} Indian used-car listings</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### The model")
    m = V.hold_metrics
    st.metric("Typical error on unseen cars", f"{m['median_ape']:.1f}%")
    st.metric("Priced within 10%", f"{m['within_10']:.0f}% of cars")
    st.caption(f"Measured once on {m['n']:,} locked-away test listings the model never saw.")
    st.markdown("---")
    st.markdown("**Interpretable ML for Used-Car Valuation, Listing Anomaly Detection and "
                "Ownership-Cost Estimation**")
    st.caption("Sohan Saha · Paranthamaselvan B · Tanni Saha Puja\n\nGuide: Dinesh Kumar · Bennett University")
    st.caption("Non-commercial academic project. Prices reflect listings collected in September 2026.")

tab1, tab2, tab3 = st.tabs(["🔎  Value a car", "🧪  Test cars the model never saw", "📊  How it works"])

with tab1:
    c = st.columns(4)
    brand = c[0].selectbox("Brand", list(V.brands.index), index=list(V.brands.index).index("Maruti"))
    models = V.models_of(brand)
    model = c[1].selectbox("Model", list(models.index))
    vars_ = V.variants_of(brand, model)
    variant = c[2].selectbox("Variant", list(vars_.index),
                             format_func=lambda x: f"{x}  ({vars_.loc[x, 'fuel']}, {vars_.loc[x, 'transmission']})")
    vi = vars_.loc[variant]
    yr_lo = int(min(vi["year_min"], SCRAPE_YEAR - 1)) - 3
    reg_year = c[3].selectbox("Registration year", list(range(SCRAPE_YEAR, max(1995, yr_lo) - 1, -1)),
                              index=min(SCRAPE_YEAR - int(np.median([vi["year_min"], vi["year_max"]])), 30))
    c = st.columns(4)
    km = c[0].number_input("Kilometres driven", 0, 500_000, 40_000, 1_000)
    owners = c[1].selectbox("Owner number", [1, 2, 3, 4, 5], format_func=lambda x: ["1st", "2nd", "3rd", "4th", "5th+"][x - 1])
    cities = list(V.cities.index)
    city = c[2].selectbox("City", cities, index=cities.index("Pune") if "Pune" in cities else 0)
    seller = c[3].selectbox("Seller", ["individual", "dealer"], format_func=lambda x: {"individual": "Individual owner", "dealer": "Dealer"}[x])
    with st.expander("More details (optional)"):
        c = st.columns(4)
        mfg = c[0].selectbox("Manufacture year", list(range(reg_year, max(1995, reg_year - 15) - 1, -1)),
                             help="Different from registration year if the car was re-registered.")
        month = c[1].selectbox("Registration month", [None] + list(range(1, 13)),
                               format_func=lambda x: "not known" if x is None else pd.Timestamp(2000, x, 1).strftime("%B"))
        colours = ["white", "silver", "grey", "black", "red", "blue", "brown", "maroon", "orange", "green", "others"]
        colour = c[2].selectbox("Colour", colours)
        insurance = c[3].selectbox("Insurance type", V.insurance_types)
        c = st.columns(4)
        ins_status = c[0].selectbox("Insurance status", ["active", "lapsed", "not listed"])
        fitness = c[1].selectbox("Fitness certificate", ["valid", "expired", "not listed"])
        reg_state = c[2].text_input("Registration state code", "", max_chars=2,
                                    help="e.g. MH, DL, KA. Leave blank if registered in the city's state.").strip().upper() or None
        cng = c[3].checkbox("Fitted CNG kit", value=False)
    c = st.columns([1, 1, 2])
    asking = c[0].number_input("Asking price (₹, optional)", 0, 50_000_000, 0, 10_000,
                               help="Leave 0 to just get the fair price.")
    c[1].write(""); c[1].write("")
    go = c[1].button("Analyse this car", type="primary", use_container_width=True)

    spec = dict(brand=brand, model=model, variant=variant, reg_year=reg_year, km=km, owners=owners,
                city=city, seller_type=seller, reg_month=month, mfg_year=mfg, reg_state=reg_state,
                colour=colour, insurance=insurance, insurance_status=ins_status, fitness_status=fitness,
                cng_kit=cng, asking_price=asking or None)
    if go:
        st.session_state["spec"] = spec
    if "spec" in st.session_state:
        if st.session_state["spec"] != spec:
            st.info("Details changed. Press **Analyse this car** to update the results.")
        s = st.session_state["spec"]
        row = V.build(**s)
        st.markdown("---")
        show_results(row, s["asking_price"], key="form")
        st.caption("Details you didn't enter (equipment, listing extras) are set to typical values for this "
                   "variant and seller type. From the form alone the typical error is about 9%; with every "
                   "listing detail it is 7.6%.")

with tab2:
    st.markdown("These **1,493 listings were locked away before any modelling** and used only once, for the "
                "final test. Pick one to see how close the model gets to the real asking price.")
    h = V.hold
    c = st.columns([1, 1, 2])
    b2 = c[0].selectbox("Brand", ["All"] + sorted(h["brand"].unique()), key="hb")
    sub = h if b2 == "All" else h[h["brand"].eq(b2)]
    order = c[1].selectbox("Show", ["Random order", "Biggest misses first", "Best matches first", "Most red flags"], key="ho")
    sub = sub.assign(err=(np.exp(sub["pred_log"]) / sub["price"] - 1) * 100)
    if order == "Biggest misses first":
        sub = sub.reindex(sub["err"].abs().sort_values(ascending=False).index)
    elif order == "Best matches first":
        sub = sub.reindex(sub["err"].abs().sort_values().index)
    elif order == "Most red flags":
        sub = sub.reindex(sub["z_price"].sort_values().index)
    else:
        sub = sub.sample(frac=1, random_state=7)
    labels = {i: f"{r.brand} {r.model_base} {r.variant} · {int(r.year)} · {r.km_driven:,.0f} km · {r.city} · {lakh(r.price)}"
              for i, r in sub.head(400).iterrows()}
    pick = c[2].selectbox("Listing", list(labels), format_func=labels.get, key="hp")
    row = h.loc[[pick]].copy()
    r = row.iloc[0]
    err = np.exp(r["pred_log"]) / r["price"] - 1
    note = (f"This is the seller's real asking price. The model's estimate is "
            f"{abs(err) * 100:.1f}% {'above' if err > 0 else 'below'} it.")
    st.markdown("---")
    show_results(row, float(r["price"]), actual_note=note, key="hold")

with tab3:
    st.markdown("""
#### Pipeline
1. **Data**: about 10,000 public listing pages collected once in September 2026 (robots.txt respected,
   2–4 s between requests, honest user-agent), parsed into ~60 attributes per car and cleaned to 9,948 listings.
2. **Locked holdout**: 15% of listings (1,493) were set aside before any modelling and used exactly once.
3. **Model**: LightGBM predicting the share of the new-car price a car keeps (log scale), with 43 features:
   age (corrected for re-registered cars), kilometres, owners, variant, location, Delhi-NCR age limits,
   paperwork and listing details. Compared against Ridge, Random Forest, an MLP, CatBoost and a stacked
   ensemble, all tuned with Optuna on the same 5 folds.
4. **Red flags**: robust z-score of the price residual, odometer and usage checks, NCR end-of-life rules,
   paperwork status and an Isolation Forest, combined into a weighted risk score.
5. **Ownership cost**: model-predicted resale value after N years, plus fuel (official mileage), servicing
   (hand-collected schedules or a regression estimate) and insurance.
""")
    log = Path("data/v2/final_holdout.csv")
    if log.exists():
        fh = pd.read_csv(log)
        t = fh[["name", "n", "median_ape", "mape", "within_10", "r2_log"]].rename(columns={
            "name": "Model", "n": "Test cars", "median_ape": "Median error %", "mape": "Mean error %",
            "within_10": "Within 10 % (share of cars)", "r2_log": "R² (log price)"})
        st.markdown("#### One-time final test")
        st.dataframe(t.round(3), hide_index=True, use_container_width=True)
    figs = [("h01_holdout_pred_vs_actual.png", "Predicted vs actual price on the holdout"),
            ("mc01_model_families.png", "Model families compared"),
            ("f01_shap_importance.png", "What drives the price (SHAP)"),
            ("f04_ncr_final_model.png", "Delhi-NCR end-of-life effect"),
            ("rf_02_injection_recall.png", "Red-flag detector: simulated price cuts and odometer rollbacks"),
            ("t01_cost_per_km_by_model.png", "Ownership cost per km by model")]
    figs = [(f, c) for f, c in figs if (Path("figures") / f).exists()]
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, (f, cap) in zip(cols, figs[i:i + 2]):
            col.image(str(Path("figures") / f), caption=cap, use_container_width=True)
    st.caption("Limitations: one platform, one month of listings; asking prices, not final sale prices; "
               "red-flag precision on real listings is not yet measured (see the report).")
