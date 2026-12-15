"""Small Streamlit app to browse the saved ETTh1 results.

Reads only committed files in results/ (CSVs, predictions.npz + predictions_index.json,
the stride-24 CSVs, and results/figures/*.png). No raw data is loaded and nothing is trained.

Models are discovered from the files:
  * any results/*.csv with columns mse_all, mae_all, mse_OT, mae_OT  -> full test set
  * any results/*.csv with an n_windows column                      -> every-24th windows
  * any key "<model>_H<H>" in results/predictions.npz                -> forecast viewer
so a new model (e.g. patchtst) appears as soon as its results are saved there.

Look and feel: colours/fonts for light and dark mode are in .streamlit/config.toml;
chart colours per model are in MODEL_STYLE below.

Run:  streamlit run app.py
"""
import html
import json
import pathlib
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

RES = pathlib.Path(__file__).parent / "results"
FIG = RES / "figures"
HORIZONS = (96, 192, 336, 720)
FULL_COLS = {"model", "H", "mse_all", "mae_all", "mse_OT", "mae_OT"}
SUB_COLS = {"model", "H", "mse_OT", "mae_OT", "n_windows"}

st.set_page_config(page_title="ETTh1 forecasting results", layout="wide")


# ------------------------------------------------------------------ loading
@st.cache_data
def load_tables():
    """Return (full-test table, every-24th table, notes about duplicates)."""
    full, sub, notes = [], [], []
    for path in sorted(RES.glob("*.csv")):
        df = pd.read_csv(path)
        df["source"] = path.name
        if FULL_COLS <= set(df.columns):
            full.append(df)
        elif SUB_COLS <= set(df.columns):
            sub.append(df)

    def combine(frames, label):
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True).dropna(subset=["model"])
        df["H"] = df["H"].astype(int)
        dup = df.duplicated(["model", "H"], keep="first")
        if dup.any():
            notes.append(f"{label}: duplicate rows ignored for "
                         + ", ".join(sorted(set(df.loc[dup, "model"]))))
        return df[~dup]

    return combine(full, "full test set"), combine(sub, "every-24th windows"), notes


@st.cache_data
def load_forecasts():
    """Return (dict of arrays, index json) or (None, None) if the files are missing."""
    npz, idx = RES / "predictions.npz", RES / "predictions_index.json"
    if not (npz.exists() and idx.exists()):
        return None, None
    d = np.load(npz)
    return {k: d[k] for k in d.files}, json.loads(idx.read_text())


def forecast_models(arrays, H):
    """Model names that have a forecast saved for horizon H, in file order."""
    names = []
    for k in arrays:
        m = re.fullmatch(r"(.+)_H(\d+)", k)
        if m and int(m.group(2)) == H and m.group(1) != "true":
            names.append(m.group(1))
    return names


full, sub, notes = load_tables()
arrays, info = load_forecasts()


# ------------------------------------------------------------------ look and feel
MODE = "dark" if st.context.theme.type == "dark" else "light"
INK = {  # text, secondary text, gridlines, history line
    "light": dict(text="#191919", muted="#666666", grid="#ececec", history="#c2c2c2"),
    "dark":  dict(text="#efefef", muted="#9c9c9c", grid="#2e2e2e", history="#5c5c5c"),
}[MODE]
FONT = '"Source Sans", "Source Sans Pro", sans-serif'

# Colourblind-safe categorical palette (validated light/dark steps of the same 8 hues,
# in their validated order). Only the first 3 stay distinguishable when every pair is
# on screen, so the main contenders get those; later slots also get a dash pattern.
CAT = {"light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
       "dark":  ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]}
CAT_DASH = [[1, 0], [1, 0], [1, 0], [6, 3], [2, 2], [8, 3, 2, 3], [4, 2], [1, 3]]
LEARNED_ORDER = ["ridge", "dlinear_revin", "arima_112", "dlinear", "arima_111"]
# naive baselines: muted greys, dashed
GREYS = {"light": ["#6b6b6b", "#a6a6a6", "#888888"], "dark": ["#a8a8a8", "#6e6e6e", "#8a8a8a"]}
GREY_DASH = [[5, 3], [1.5, 2.5], [3, 3]]
BASELINE_ORDER = ["naive", "seasonal_naive_24"]


def is_baseline(m):
    return m.startswith(("naive", "seasonal_naive"))


def model_styles():
    """One fixed (colour, dash) per model, from every model found in any results file.
    Known models keep their slot; new ones take the next free slot in name order."""
    found = set(full.get("model", [])) | set(sub.get("model", []))
    if arrays is not None:
        found |= {n for H in HORIZONS for n in forecast_models(arrays, H)}
    base = [m for m in BASELINE_ORDER if m in found] + sorted(m for m in found if is_baseline(m)
                                                               and m not in BASELINE_ORDER)
    learned = [m for m in LEARNED_ORDER if m in found] + sorted(m for m in found if not is_baseline(m)
                                                                and m not in LEARNED_ORDER)
    style = {}
    for i, m in enumerate(base):
        style[m] = (GREYS[MODE][min(i, 2)], GREY_DASH[min(i, 2)])
    for i, m in enumerate(learned):
        style[m] = (CAT[MODE][i], CAT_DASH[i]) if i < 8 else (INK["muted"], [2, 4])
    return style


STYLE = model_styles()
METRIC_NAME = {"mse": "MSE", "mae": "MAE"}


def col_label(c):
    kind, scope_ = c.split("_")
    return f"{METRIC_NAME[kind]} ({'all columns' if scope_ == 'all' else 'OT'})"


def themed(chart):
    """Plain chart styling: transparent background, light grid, no axis lines/ticks."""
    return (chart.configure(background="transparent", font=FONT)
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK["muted"], titleColor=INK["muted"], gridColor=INK["grid"],
                            domain=False, ticks=False, labelFontSize=12, titleFontSize=12,
                            titleFontWeight="normal", labelPadding=6, titlePadding=10)
            .configure_legend(labelColor=INK["text"], labelFontSize=12, orient="top",
                              symbolType="stroke", symbolSize=320, columnPadding=18,
                              title=None))


st.markdown("""<style>
.block-container {padding-top: 2.5rem; padding-bottom: 4rem; max-width: 1400px;}
h2 {padding-bottom: 0.2rem;}
[data-testid="stMetric"] {padding: 1rem 1.2rem;}
[data-testid="stMetricValue"] {font-size: 1.7rem;}
.rt {width: 100%; border-collapse: collapse; font-size: 0.95rem; font-variant-numeric: tabular-nums;}
.rt th {font-weight: 600; font-size: 0.8rem; opacity: 0.65; text-align: right; padding: 0.5rem 0.8rem;
        border-bottom: 1px solid rgba(128,128,128,0.35);}
.rt th.sorted {opacity: 1;}
.rt td {text-align: right; padding: 0.6rem 0.8rem; border-bottom: 1px solid rgba(128,128,128,0.14);}
.rt th:first-child, .rt td:first-child {text-align: left;}
.rt td.best {font-weight: 600; background: rgba(37,125,224,0.11);}
.rt .sw {display: inline-block; width: 0.7rem; height: 0.7rem; border-radius: 3px;
         margin-right: 0.6rem; vertical-align: -0.04rem;}
.note {font-size: 0.85rem; opacity: 0.75; line-height: 1.55; margin: 0;}
</style>""", unsafe_allow_html=True)


def html_table(table, cols, sort_col):
    """Right-aligned numbers, 3 decimals, a colour swatch per model, and a subtle
    highlight on the lowest value in each metric column."""
    best = {c: table[c].min() for c in cols}
    head = "<th>model</th>" + "".join(
        f'<th class="{"sorted" if c == sort_col else ""}">{col_label(c)}</th>' for c in cols)
    rows = []
    for _, r in table.iterrows():
        colour = STYLE.get(r["model"], (INK["muted"], None))[0]
        cells = [f'<td><span class="sw" style="background:{colour}"></span>{html.escape(r["model"])}</td>']
        cells += [f'<td class="{"best" if r[c] == best[c] else ""}">{r[c]:.3f}</td>' for c in cols]
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="rt"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def bar_chart(table, col):
    order = list(table["model"])
    top = table[col].max() * 1.18
    base = alt.Chart(table).encode(
        y=alt.Y("model:N", sort=order, title=None,
                axis=alt.Axis(labelFontSize=13, labelColor=INK["text"], labelPadding=10),
                scale=alt.Scale(paddingInner=0.38)),
        x=alt.X(f"{col}:Q", title=f"{col_label(col)} · lower is better",
                scale=alt.Scale(domain=[0, top], nice=False), axis=alt.Axis(tickCount=5, grid=True)),
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("model:N", legend=None,
                        scale=alt.Scale(domain=order, range=[STYLE[m][0] for m in order])),
        tooltip=["model", alt.Tooltip(f"{col}:Q", format=".3f")],
    )
    values = base.mark_text(align="left", dx=6, fontSize=12, color=INK["text"]).encode(
        text=alt.Text(f"{col}:Q", format=".3f"))
    return themed((bars + values).properties(height=44 * len(table) + 40))


# ------------------------------------------------------------------ sidebar
st.sidebar.header("Settings")
H = st.sidebar.selectbox("Horizon (hours ahead)", HORIZONS,
                         format_func=lambda h: f"{h} h  ·  {h // 24} days")
metric = st.sidebar.radio("Metric", ["MSE", "MAE"], horizontal=True)
scope = st.sidebar.radio("Scope", ["All columns", "OT only"], horizontal=True)
col = f"{metric.lower()}_{'all' if scope == 'All columns' else 'OT'}"
st.sidebar.caption("MSE = mean squared error, MAE = mean absolute error, both on scaled "
                   "data. Lower is better. OT = oil temperature, the target column.")

if scope == "OT only":
    table = sub[sub["H"] == H][["model", "mse_OT", "mae_OT", "n_windows"]]
else:
    table = full[full["H"] == H][["model", "mse_all", "mae_all"]]
table = table.sort_values(col).reset_index(drop=True)

# ------------------------------------------------------------------ header
st.caption("ETTh1 · hourly electricity-transformer data · 336-hour input window")
st.markdown("## Do complex forecasting models beat simple ones?")

if not table.empty:
    best_row = table.iloc[0]
    base_rows = table[table["model"].map(is_baseline)]
    st.caption(f"Best at **H = {H} h** · {metric} · "
               f"{'all 7 columns' if scope == 'All columns' else 'oil temperature only'} · lower is better")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best model", best_row["model"], border=True)
    delta = None
    if len(base_rows) and not is_baseline(best_row["model"]):
        pct = (best_row[col] / base_rows[col].min() - 1) * 100
        delta = f"{pct:+.0f}% vs best naive baseline"
    c2.metric(f"Its {metric}", f"{best_row[col]:.3f}", delta, delta_color="inverse", border=True)
    if len(base_rows):
        b = base_rows.iloc[0]
        c3.metric(f"Best naive baseline · {b['model']}", f"{b[col]:.3f}", border=True)
    else:
        c3.metric("Best naive baseline", "–", border=True)
    if scope == "OT only":
        c4.metric("Scored on", f"{int(best_row['n_windows'])} windows", border=True,
                  help="Every 24th test window, the same ones ARIMA used.")
    else:
        c4.metric("Scored on", "Full test set", border=True, help="Every test window.")

st.write("")
tab_res, tab_fc, tab_about = st.tabs(["Results", "Forecasts", "About"])

# ------------------------------------------------------------------ results
with tab_res:
    st.write("")
    if scope == "OT only":
        st.caption("Equal-windows comparison: every model, ARIMA included, is scored on the same "
                   "every-24th test windows. Fewer windows than the full test set, so these numbers "
                   "are not comparable with the 'All columns' view.")
    else:
        missing = sorted(set(sub["model"]) - set(full["model"])) if len(sub) else []
        st.caption("Full test set, error averaged over all 7 columns."
                   + (f" {', '.join(missing)} only ran on OT; switch the scope to 'OT only' to see "
                      "it." if missing else ""))

    if table.empty:
        st.info("No saved results for this setting.")
    else:
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.altair_chart(bar_chart(table, col), theme=None, width="stretch")
        with right:
            metric_cols = [c for c in table.columns if c.startswith(("mse", "mae"))]
            st.markdown(html_table(table, metric_cols, col), unsafe_allow_html=True)
            st.write("")
            st.caption("Highlighted = lowest value in that column.")

    if scope == "OT only" and len(full):
        with st.expander("OT scores on the full test set (no ARIMA, not comparable with the above)"):
            t = full[full["H"] == H][["model", "mse_OT", "mae_OT"]].sort_values(col)
            st.markdown(html_table(t, ["mse_OT", "mae_OT"], col), unsafe_allow_html=True)

    st.write("")
    with st.container(border=True):
        st.markdown(
            '<p class="note"><b>Read with care.</b> ARIMA was run on OT only, on every 24th test '
            "window, so it appears only in the OT-only view. Each trained model used one random "
            "seed. Small gaps between the best models are not conclusive.</p>",
            unsafe_allow_html=True)
    for n in notes:
        st.caption(f"⚠ {n}")

# ------------------------------------------------------------------ forecast viewer
with tab_fc:
    st.write("")
    if arrays is None:
        st.info("results/predictions.npz or predictions_index.json not found.")
    else:
        windows = info["windows"]
        models = forecast_models(arrays, H)
        a, b = st.columns([1, 3], gap="large")
        j = a.selectbox("Test window", range(len(windows)),
                        format_func=lambda i: f"from {windows[i]['forecast_start'][:16]}  "
                                              f"(window {windows[i]['window_index']})")
        shown = b.pills("Models", models, selection_mode="multi", default=models,
                        key=f"fc_models_H{H}") or []

        hist = arrays["history"][j]
        L = len(hist)
        parts = [pd.DataFrame({"hour": np.arange(-L, 0), "OT": hist, "series": "history"})]
        for m in shown:
            parts.append(pd.DataFrame({"hour": np.arange(H), "OT": arrays[f"{m}_H{H}"][j], "series": m}))
        parts.append(pd.DataFrame({"hour": np.arange(H), "OT": arrays[f"true_H{H}"][j], "series": "truth"}))
        df = pd.concat(parts, ignore_index=True)

        domain = ["truth", "history"] + shown
        colours = [INK["text"], INK["history"]] + [STYLE[m][0] for m in shown]
        dashes = [[1, 0], [1, 0]] + [STYLE[m][1] for m in shown]
        widths = [2.6, 1.2] + [1.4] * len(shown)
        enc = dict(
            x=alt.X("hour:Q", title="hours from forecast start",
                    scale=alt.Scale(domain=[-L, H], nice=False), axis=alt.Axis(tickCount=8)),
            y=alt.Y("OT:Q", title="oil temperature (°C)", scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", scale=alt.Scale(domain=domain, range=colours)),
            strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=domain, range=dashes)),
            strokeWidth=alt.StrokeWidth("series:N", scale=alt.Scale(type="ordinal", domain=domain,
                                                                    range=widths)),
        )
        others = alt.Chart(df[df["series"] != "truth"]).mark_line().encode(**enc)
        truth = alt.Chart(df[df["series"] == "truth"]).mark_line().encode(**enc)

        hover = alt.selection_point(nearest=True, on="pointerover", fields=["hour"], empty=False)
        catcher = alt.Chart(df).mark_point(opacity=0, size=1).encode(x="hour:Q", y="OT:Q") \
            .add_params(hover)
        rule = alt.Chart(df).mark_rule(color=INK["muted"], strokeWidth=0.8).encode(x="hour:Q") \
            .transform_filter(hover)
        dots = alt.Chart(df).mark_point(filled=True, size=40).encode(
            x="hour:Q", y="OT:Q",
            color=alt.Color("series:N", scale=alt.Scale(domain=domain, range=colours)),
            tooltip=["series", alt.Tooltip("hour:Q", title="hour"),
                     alt.Tooltip("OT:Q", title="°C", format=".2f")],
        ).transform_filter(hover)

        start = pd.DataFrame({"hour": [0]})
        start_rule = alt.Chart(start).mark_rule(color=INK["muted"], strokeDash=[3, 3]).encode(x="hour:Q")
        def tag(x, text, align):
            return alt.Chart(pd.DataFrame({"hour": [x], "t": [text]})).mark_text(
                align=align, baseline="top", fontSize=12, color=INK["muted"], dy=2).encode(
                x="hour:Q", y=alt.value(0), text="t:N")
        tags = tag(-6, f"← input ({L} h)", "right") + tag(6, f"forecast ({H} h) →", "left")

        chart = alt.layer(others.interactive(bind_y=False), truth, start_rule, tags, catcher, rule, dots) \
            .properties(height=440)
        st.altair_chart(themed(chart), theme=None, width="stretch")
        st.caption("Truth = the thick line. Hover for values; drag or scroll to zoom along time, "
                   "double-click to reset. Dashed lines are the naive baselines and the extra models.")

# ------------------------------------------------------------------ about
with tab_about:
    st.write("")
    left, _ = st.columns([3, 1])
    with left:
        st.markdown(f"""
#### The question
On the ETTh1 dataset (hourly readings from an electricity transformer), do complex
forecasting models actually beat simple ones? The simple baselines are *naive* (repeat
the last value) and *seasonal naive* (repeat the last 24 hours). The fitted models are
*ridge* (linear regression with a small penalty), DLinear with and without RevIN (each
window normalised by its own mean/std) and ARIMA.

#### Setup
- Data split by rows: train 0–8,640, validation 8,640–11,520, test 11,520–14,400.
- Scaling: each column's mean and standard deviation come from the **train rows only**
  and are used to scale all three splits, so nothing leaks from val/test.
- Each forecast looks back L = 336 hours (2 weeks) and predicts H ∈ {{96, 192, 336, 720}}
  hours ahead. Targets stay inside their own split.
- Errors (MSE, MAE) are on the scaled data, averaged over all 7 columns or for OT
  (oil temperature) only.

#### Caveats
- ARIMA was run on OT only and on every 24th test window, so it has no all-column scores.
  It is compared with the others only on those same windows (the OT-only view).
- Each trained model was run with one random seed, so how much its score would move with
  another seed is unknown.
- Small gaps between the best models (for example in the third decimal) are not conclusive.
""")
        st.caption("This app only reads files in results/; it never loads raw data or trains anything.")
        figs = sorted(FIG.glob("*.png"))
        if figs:
            with st.expander("Static figures from make_report.py (their own colours)"):
                for p in figs:
                    st.image(str(p), caption=p.name)
