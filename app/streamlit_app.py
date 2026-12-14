"""Live demo: classical replenishment policies vs PPO on the 3-echelon Walmart supply chain,
plus every team method averaged over seeds and under fixed stress scenarios.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import viz_style as vs
from src.eval.evaluate import all_baselines, env_kwargs_for, load_ppo_models, selected_comm_tag, selected_main_tag
from src.eval.metrics import kpis, run_episode
from src.rl.policies import RLPolicy
from src.teammates import rule_based
from src.teammates.lars_env import LarsPolicy, anchor_file
from src.utils import ROOT as PROJECT, get_splits, load_config, make_env, override, sku_dirs, sku_list

st.set_page_config(page_title="RL Inventory Control Demo", layout="wide")
STAGES = ["Retailer", "Warehouse", "Factory"]
SPLIT_NAME = {"test": "Testing", "val": "Validation"}
LARS, LARS_RULE = "Echelon-HAPPO", "Echelon (s,S) rule"
TEAM_METHODS = ["PPO (raw quantity)", LARS, LARS_RULE, *rule_based.NAMES.values()]


@st.cache_resource
def load_policies(sku: str):
    extra = ["robust"] if (sku_dirs(sku)[0] / "baseline_params_robust.json").exists() else []
    pols = {p.name: (p, {}) for p in all_baselines("default", extra, sku=sku)}
    for _, model, args, label in load_ppo_models([selected_main_tag(sku), "robust", "marl",
                                                  selected_comm_tag(sku), "team_anh"], sku=sku):
        if label not in pols:   # first trained seed of each tag is enough for the demo
            pols[label] = (RLPolicy(model, name=label), env_kwargs_for(args))
    # Echelon-HAPPO, retrained on this simulator (src/teammates), and its tuned anchor rule
    if anchor_file(sku).exists():
        pols[LARS_RULE] = (LarsPolicy(lambda ch: ch.orders_event(np.zeros(9)), LARS_RULE, "Testing", sku), {})
    lars = sku_dirs(sku)[1] / "team_lars_seed0" / "model.pt"
    if lars.exists():
        from src.teammates.lars_train import load_model
        pols[LARS] = (LarsPolicy(load_model(lars).predict_orders, LARS, "Testing", sku), {})
    # low-bullwhip (s,Q) and (s,S) rules, re-tuned on this simulator
    for p in rule_based.load_policies(sku_dirs(sku)[0] / "rule_based_params.json", sku=sku):
        pols[p.name] = (p, {})
    return pols


@st.cache_data
def load_splits(sku: str):
    return get_splits(load_config(sku=sku))


# ---------------------------------------------------------------- sidebar
@st.dialog("Products: how their demand behaves", width="large")
def product_help():
    st.markdown(
        "Three real products from Walmart store CA_3 (M5 data), picked to cover three of the classic demand "
        "patterns. Figures are daily customer sales in the calibration period (Jan 2011 to Oct 2014), with the "
        "test period in the last row.\n\n"
        "| | SKU_1 FOODS_3_097 | SKU_2 HOUSEHOLD_1_439 | SKU_3 HOUSEHOLD_1_056 |\n"
        "|---|---|---|---|\n"
        "| Pattern | **Smooth** | **Erratic** | **Intermittent** |\n"
        "| Average sales per day | 3.6 units | 10.4 units | 0.8 units |\n"
        "| Days with no sales | 13% | 15% | 55% |\n"
        "| Day-to-day swing (CV) | 0.74 | 0.95 | 1.42 |\n"
        "| Biggest single day | 19 units | 83 units | 9 units |\n"
        "| Test period average | 3.1 units/day (13% lower) | 6.0 units/day (42% lower) | 0.7 units/day (17% lower) |\n\n"
        "- **Smooth (SKU_1)**: sells almost every day in fairly steady amounts. The easiest item to plan; "
        "simple rules already do well.\n"
        "- **Erratic (SKU_2)**: also sells most days, but the amounts jump around, with spikes up to 8 times the "
        "average. Its demand also fell by 42% in the test period, so a policy tuned on the past is set too high.\n"
        "- **Intermittent (SKU_3)**: no sales on more than half of the days, then 1 to 3 units at a time. "
        "Hard to keep stock low without running out when a sale finally comes.\n\n"
        "The pattern comes from the Syntetos and Boylan classes: ADI (average days between sales; above 1.32 is "
        "intermittent) and CV² of the sale sizes (above 0.49 is erratic). Each product also has a few long runs "
        "of zero sales that look like empty shelves rather than no demand (5, 9 and 6 of them); they are kept "
        "as they are.")


@st.dialog("Policies: what each method is", width="large")
def policy_help():
    st.markdown(
        "Every method runs on the same simulator, with the same demand, lead times and costs. It decides "
        "each day how much every tier (store, warehouse, factory) orders. *Inventory position* = stock on hand "
        "+ stock on the way + units owed by the tier above, minus backlog.\n\n"
        "**Classical rules** (parameters tuned with Optuna on the calibration period, then fixed)\n"
        "- **Base-stock**: every day, order back up to a fixed target level S.\n"
        "- **(s, Q)**: when the position falls to s or below, order a fixed batch Q (or several, if needed).\n"
        "- **(s, S)**: when the position falls to s or below, order back up to S.\n"
        "- **(s, S)-robust**: the same (s, S) rule, tuned under random lead-time spreads and random shipment "
        "delays so it holds up better when supply gets worse.\n\n"
        "**Reinforcement learning** (trained by trial and error in the simulator; the reward is minus the day's "
        "total chain cost)\n"
        "- **PPO (RL)**: one agent sees the whole chain plus the last 7 days of demand and sets an order-up-to "
        "target for every tier, every day.\n"
        "- **PPO-robust**: the same PPO, trained under random lead-time spreads and shipment delays, and it "
        "also sees recent delivery times.\n"
        "- **MARL (decentralized)**: one agent per tier, each seeing only its own tier and the orders it "
        "receives; all share the chain-cost reward.\n"
        "- **MARL + attention comm**: the same agents, but each one also reads short learned messages from the "
        "other two tiers before deciding.\n\n"
        "**Other team methods** (built in separate projects, then retrained or re-tuned on this simulator)\n"
        "- **Echelon-HAPPO**: three agents that do not order from scratch. They make small corrections to a "
        "tuned echelon (s, S) rule, and only on days when the rule would order.\n"
        "- **Echelon (s,S) rule**: that tuned rule on its own, with no learning. It works on the stock of a tier "
        "plus everything below it.\n"
        "- **PPO (raw quantity)**: PPO that outputs order quantities directly instead of target levels "
        "(settings from Geevers et al., 2024).\n"
        "- **(s,Q) / (s,S) low-bullwhip rule**: textbook reorder points and EOQ batch sizes, re-tuned to keep "
        "factory order swings as low as possible while serving 95% of demand on the day.\n\n"
        "Learned methods use their first training seed here. The stress-test tab averages all three.")


@st.dialog("Stress tests: the nine fixed scenarios", width="large")
def scenario_help():
    st.markdown(
        "Every scenario runs on the **test period** (Aug 2015 to May 2016), with every method frozen: no "
        "re-tuning and no retraining. Each cell is the mean over 20 lead-time seeds (learned methods: also over "
        "their 3 training seeds). It is compared with the cheapest of our three tuned rules (base-stock, (s, Q), "
        "(s, S)) **in that same scenario**, so the rules also face the shock.\n\n"
        "**Lead-time scenarios** (how long shipments take; demand is the real test demand)\n"
        "- **Deterministic**: no randomness. Every shipment takes the middle of its normal range: 2 days into "
        "the store, 4 into the warehouse, 5 into the factory.\n"
        "- **Default**: the normal setting every method was trained or tuned on: 1 to 3, 2 to 5 and 3 to 7 "
        "days, drawn at random for each shipment. The baseline the other columns are read against.\n"
        "- **High variance**: wider and longer: 1 to 5, 1 to 8 and 2 to 12 days.\n"
        "- **Disruptions 5%**: normal lead times, but every shipment on every link has a 5% chance of an extra "
        "5 to 10 days of delay, all through the period.\n"
        "- **Disruptions 15%**: the same, with a 15% chance per shipment.\n\n"
        "**Demand scenarios** (normal lead times; the test demand is changed)\n"
        "- **Promotions**: on a random 5% of days (about 15 days) demand is 2.5 times the real sales. The days "
        "are fixed, so every method and seed meets the same spikes.\n"
        "- **+30% demand**: from one third of the way into the period, demand stays 30% above the real sales "
        "until the end. A lasting change in level, not a one-off spike.\n"
        "- **Demand noise**: every day's sales are multiplied by a random factor (log-normal, spread 0.3: two "
        "days in three fall between about 0.75 and 1.35 times the real value). The average level is nearly "
        "the same (about 5% higher), but day-to-day sales are much less predictable.\n\n"
        "**Distribution shift**\n"
        "- **Unseen product**: each method runs on another product's test demand, one it was never tuned or "
        "trained on (SKU_1 faces SKU_2's demand, SKU_2 faces SKU_3's, SKU_3 faces SKU_1's). Every method is "
        "scaled to the new product's average demand, as a planner would rescale an existing policy. This tests "
        "whether a policy learned the item or learned how to run a chain.\n\n"
        "Only PPO-robust saw random lead-time spreads and delays during training; no other method in this "
        "table saw any of these shocks.")


@st.dialog("Supplier lead times: what the options mean", width="large")
def lead_time_help():
    st.markdown(
        "Each shipment's delivery time is drawn at random, with every whole number of days in the range "
        "equally likely.\n\n"
        "| Link | Default (as trained) | Deterministic | High variance |\n"
        "|---|---|---|---|\n"
        "| Warehouse → Store | 1 to 3 days (avg 2) | always 2 | 1 to 5 days (avg 3) |\n"
        "| Factory → Warehouse | 2 to 5 days (avg 3.5) | always 4 | 1 to 8 days (avg 4.5) |\n"
        "| Supplier → Factory | 3 to 7 days (avg 5) | always 5 | 2 to 12 days (avg 7) |\n\n"
        "- **Default (as trained)**: the setting every method was tuned or trained on. The normal case.\n"
        "- **Deterministic**: no randomness. Each link always takes the middle of its default range "
        "(3.5 days is rounded to 4). The easy case: it shows how much cost comes from lead-time uncertainty "
        "alone.\n"
        "- **High variance**: a stress case. Only the \"-robust\" versions (PPO-robust and (s, S)-robust) saw "
        "wider lead times during training; the rest never did. The ranges are much wider *and* "
        "the averages are 1 to 2 days longer, so deliveries are both slower and less predictable. "
        "The \"High variance\" column on the stress-test tab uses these same ranges.")


@st.dialog("Random seed: what it changes", width="large")
def seed_help():
    st.markdown(
        "Customer demand is real Walmart sales, so it is the same in every run. What changes from run to run "
        "is luck in transport: how many days each shipment takes, and (when a disruption is switched on) which "
        "shipments are hit by a delay. The seed fixes that luck.\n\n"
        "- **Same seed, same settings**: exactly the same result every time, so a run can be repeated or "
        "shown again in a presentation.\n"
        "- **Different seed**: a different draw of delivery times. Costs move a little; if a method only wins "
        "on one seed, the win may be luck.\n"
        "- Every method starts from the same random sequence. A delay is drawn only when something is shipped, "
        "so two methods that ship on different days end up with different delays.\n\n"
        "The seed is used only by the **Live simulation** tab. **Average over seeds** runs seeds 0 to N-1 "
        "itself and reports the mean, which is the fairer comparison. The stress-test tab "
        "uses its own fixed seeds.")


@st.dialog("Stress injection: what each option does", width="large")
def stress_help():
    st.markdown(
        "Two shocks you can add on top of the chosen scenario. No method is warned in advance: each one only "
        "sees the effects as they happen. No method was trained with promotion spikes. Only the \"-robust\" "
        "versions (PPO-robust and (s, S)-robust) saw random shipment delays during training, with up to 20% "
        "of shipments delayed; the other methods never saw a delay. Days count from the "
        "first day of the chosen period. Both shocks apply to the **Live simulation** and **Average over "
        "seeds** tabs.\n\n"
        "**Supplier disruption window**\n"
        "- During the window, each shipment on every link (supplier to factory, factory to warehouse, "
        "warehouse to store) has a chance of being held up for an extra 5 to 10 days, on top of its normal "
        "lead time.\n"
        "- *Disruption starts on day* and *Duration (days)*: when the window opens and how long it stays open. "
        "Shipments sent inside the window can arrive well after it closes.\n"
        "- *Share of shipments delayed 5 to 10 days*: the chance that any one shipment is delayed "
        "(0.6 means 60%).\n"
        "- Outside the window there are no extra delays (the normal setting has none).\n\n"
        "**Promotion demand spike**\n"
        "- Customer demand at the store is multiplied for a few days, as if the item were on promotion. "
        "The real sales are scaled and rounded, so the day-to-day pattern is kept.\n"
        "- *Promotion starts on day* and *Promotion length (days)*: when the spike happens and how long it lasts.\n"
        "- *Demand multiplier*: 2.5 means each promotion day sells 2.5 times its real sales.\n"
        "- Only the store sees the extra customers. The warehouse and factory see it later, through bigger "
        "orders from below, which is where the bullwhip effect shows up.")


st.sidebar.html("<style>"
                ".st-key-prod_row,.st-key-lt_row,.st-key-seed_row{gap:0.3rem;margin-top:-0.5rem;margin-bottom:-0.5rem}"
                ".st-key-prod_row{margin-top:0}"
                ".st-key-stress_row,.st-key-pol_row{gap:0.3rem;margin-top:1rem}"
                ".st-key-scen_row{gap:0.3rem}"
                ".st-key-prod_row p,.st-key-lt_row p,.st-key-seed_row p{margin:0}"
                ".st-key-prod_info button,.st-key-lt_info button,.st-key-seed_info button,"
                ".st-key-stress_info button,.st-key-pol_info button,.st-key-scen_info button"
                "{min-height:0;height:22px;padding:0 2px}</style>")


def info_label(key: str, text: str, dialog, header: bool = False, subheader: bool = False, where=None):
    """A label or heading with a clickable info icon beside it that opens `dialog` (sidebar by default)."""
    parent = st.sidebar if where is None else where
    with parent.container(key=f"{key}_row", horizontal=True,
                          vertical_alignment="center" if header or subheader else "top"):
        if subheader:
            st.subheader(text, anchor=False, width="content")
        elif header:
            st.header(text, anchor=False, width="content")
        else:
            st.markdown(f'<p style="font-size:14px;line-height:22px">{text}</p>', unsafe_allow_html=True,
                        width="content")
        if st.button("", icon=":material/info:", type="tertiary", key=f"{key}_info",
                     help="What does this mean?"):
            dialog()


cfg_any = load_config()
st.sidebar.header("Scenario")

skus = [s for s in sku_list(cfg_any) if (sku_dirs(s)[0] / "baseline_params_default.json").exists()]
if not skus:
    st.error("No trained products found. Run `python -m src.run_all` first.")
    st.stop()
info_label("prod", "Product (Walmart M5, store CA_3)", product_help)
sku = st.sidebar.selectbox("Product (Walmart M5, store CA_3)", skus, format_func=lambda s: (
    f"{s}  {cfg_any['data']['skus'][s]['item_id']} ({cfg_any['data']['skus'][s]['pattern']})"),
    label_visibility="collapsed")
cfg0 = load_config(sku=sku)
pols = load_policies(sku)
period = st.sidebar.radio("Period", ["test", "val"], horizontal=True,
                          format_func=lambda s: {"test": "Test (Aug '15 to May '16)", "val": "Validation"}[s])
info_label("lt", "Supplier lead times", lead_time_help)
lt_mode = st.sidebar.selectbox("Supplier lead times", ["Default (as trained)", "Deterministic", "High variance"],
                               label_visibility="collapsed")
info_label("seed", "Random seed (lead-time draws)", seed_help)
seed = st.sidebar.number_input("Random seed (lead-time draws)", 0, 999, 0, label_visibility="collapsed")

info_label("stress", "Stress injection", stress_help, header=True)
inj_disrupt = st.sidebar.checkbox("Supplier disruption window")
d_start, d_len, d_prob = 120, 30, 0.6
if inj_disrupt:
    d_start = st.sidebar.slider("Disruption starts on day", 0, 300, 120)
    d_len = st.sidebar.slider("Duration (days)", 5, 90, 30)
    d_prob = st.sidebar.slider("Share of shipments delayed 5 to 10 days", 0.1, 1.0, 0.6)
inj_promo = st.sidebar.checkbox("Promotion demand spike")
p_start, p_len, p_mult = 60, 7, 2.5
if inj_promo:
    p_start = st.sidebar.slider("Promotion starts on day", 0, 300, 60)
    p_len = st.sidebar.slider("Promotion length (days)", 1, 21, 7)
    p_mult = st.sidebar.slider("Demand multiplier", 1.5, 4.0, 2.5)

info_label("pol", "Policies", policy_help, header=True)
default_sel = [p for p in ["(s, S)", "PPO (RL)"] if p in pols]
chosen = st.sidebar.multiselect("Compare", [p for p in pols if p != "Pass-through"], default=default_sel)
animate = st.sidebar.checkbox("Animate day by day", value=True)

# ---------------------------------------------------------------- build scenario
cfg = cfg0
if lt_mode == "Deterministic":
    mid = [round((x["min"] + x["max"]) / 2) for x in cfg0["env"]["lead_time"]]
    cfg = override(cfg, **{"env.lead_time": [{"min": m, "max": m} for m in mid]})
elif lt_mode == "High variance":
    cfg = override(cfg, **{"env.lead_time": [{"min": 1, "max": 5}, {"min": 1, "max": 8}, {"min": 2, "max": 12}]})

splits = {k: dict(v) for k, v in load_splits(sku).items()}
demand = splits[period]["demand"].copy()
if inj_promo:
    demand[p_start:p_start + p_len] = np.round(demand[p_start:p_start + p_len] * p_mult)
splits[period]["demand"] = demand
forced = (d_start, d_start + d_len, d_prob) if inj_disrupt else None

st.title("Multi-echelon replenishment: classical policy vs reinforcement learning")
st.caption("Factory → Warehouse → Retailer, real daily Walmart demand, stochastic supplier lead times. "
           "Cost = holding + backlog/stock-out + fixed ordering.")
tab_live, tab_avg, tab_stress = st.tabs(["Live simulation", "Average over seeds", "Stress tests (fixed)"])
CLASSICAL = ["Base-stock", "(s, Q)", "(s, S)"]


def owner(name: str) -> str:
    if name in TEAM_METHODS:
        return "Team method"
    if name in CLASSICAL or name in ("Pass-through", "(s, S)-robust"):
        return "Classical"
    return "Ours"


def seed_average(sku, period, lt_mode, forced, promo, names, n_seeds):
    """Every chosen method on lead-time seeds 0..n_seeds-1 under one scenario; one row per (method, seed)."""
    pols_all = load_policies(sku)
    c = load_config(sku=sku)
    if lt_mode == "Deterministic":
        mid = [round((x["min"] + x["max"]) / 2) for x in c["env"]["lead_time"]]
        c = override(c, **{"env.lead_time": [{"min": m, "max": m} for m in mid]})
    elif lt_mode == "High variance":
        c = override(c, **{"env.lead_time": [{"min": 1, "max": 5}, {"min": 1, "max": 8}, {"min": 2, "max": 12}]})
    sp = {k: dict(v) for k, v in load_splits(sku).items()}
    if promo:
        a, n, mult = promo
        d = sp[period]["demand"].copy()
        d[a:a + n] = np.round(d[a:a + n] * mult)
        sp[period]["demand"] = d
    rows, bar = [], st.progress(0.0, text="Simulating")
    for j, name in enumerate(names):
        pol, kw = pols_all[name]
        if isinstance(pol, LarsPolicy):
            pol.split = SPLIT_NAME[period]
        for s in range(n_seeds):
            env = make_env(c, period, sp, forced_disruption=forced, **kw)
            rows.append({"policy": name, "seed": s, **kpis(run_episode(env, pol, seed=s), env.stage_names)})
        bar.progress((j + 1) / len(names), text=f"Simulating: {name} done")
    bar.empty()
    return pd.DataFrame(rows)


def pct(x):
    return f"{x:+.1f}%"


with tab_avg:
    st.subheader("Every method, averaged over many lead-time draws")
    st.markdown(
        "One simulation run depends on luck: which shipments happen to arrive late. This tab runs each method "
        "on the first *N* lead-time seeds of the scenario set in the sidebar (product, period, lead times, "
        "disruption and promotion) and reports the **mean** with a 95% confidence interval. "
        "Learned methods use their first training seed, as in the live simulation.")
    avail = [p for p in pols if p != "Pass-through"]
    ca, cb = st.columns([3, 1])
    names_avg = ca.multiselect("Methods", avail, default=avail, key="avg_methods")
    n_seeds = cb.slider("Seeds (N)", 2, 30, 10, key="avg_seeds")
    run_now = st.button("Run comparison", type="primary", key="avg_run")
    key = (sku, period, lt_mode, forced, (p_start, p_len, p_mult) if inj_promo else None,
           tuple(names_avg), int(n_seeds))
    if run_now:
        st.session_state["avg_key"] = key
    if not names_avg:
        st.info("Pick at least one method.")
    elif st.session_state.get("avg_key") != key:
        st.info(f"Press **Run comparison** to simulate {len(names_avg)} methods on {n_seeds} seeds "
                "under the current sidebar scenario.")
    else:
        memo = st.session_state.setdefault("avg_memo", {})
        if key not in memo:
            if len(memo) > 20:
                memo.clear()
            memo[key] = seed_average(*key)
        raw = memo[key]
        g = raw.groupby("policy", sort=False)
        stats = pd.DataFrame({
            "mean": g["total_cost"].mean(),
            "ci": g["total_cost"].apply(lambda x: 1.96 * x.std(ddof=1) / np.sqrt(len(x))),
            "fill": g["fill_rate"].mean(),
            "stock": g[["avg_on_hand_Retailer", "avg_on_hand_Warehouse", "avg_on_hand_Factory"]].mean().sum(axis=1),
            "bw": g["bullwhip_weekly_Factory"].mean()})
        cls_in = [p for p in CLASSICAL if p in stats.index]
        per_seed = raw.pivot(index="seed", columns="policy", values="total_cost")
        if cls_in:
            ref = stats.loc[cls_in, "mean"].idxmin()
            stats["vs"] = 100 * (stats["mean"] / stats.loc[ref, "mean"] - 1)
            stats["vs_ci"] = 100 * stats["ci"] / stats.loc[ref, "mean"]
            best_rule_seed = per_seed[cls_in].min(axis=1)        # cheapest rule in each seed
            stats["wins"] = [(per_seed[p] < best_rule_seed).sum() for p in stats.index]
        else:
            ref = None
        stats = stats.sort_values("mean")

        scen = [lt_mode.lower() + " lead times"] + (["disruption window"] if inj_disrupt else []) + \
               (["promotion spike"] if inj_promo else [])
        st.markdown(f"**{sku} ({cfg0['data']['pattern']}), {'test' if period == 'test' else 'validation'} period, "
                    f"{', '.join(scen)}, {n_seeds} seeds.**" +
                    (f" Reference: the cheapest classical rule here, **{ref}** "
                     f"({stats.loc[ref, 'mean']:,.0f} cost units)." if ref else ""))

        if ref:
            lo_x, hi_x = -60.0, 60.0
            x = stats["vs"].clip(lo_x, hi_x)
            fig_a = go.Figure(go.Bar(
                y=stats.index, x=x, orientation="h",
                error_x=dict(type="data", array=stats["vs_ci"].where(stats["vs"].between(lo_x, hi_x), 0),
                             color="#666666", thickness=1, width=3),
                marker=dict(color=[vs.POLICY_COLORS.get(p, vs.SERIES[5]) for p in stats.index],
                            line=dict(color="white", width=2),
                            pattern=dict(shape=[vs.TEAM_HATCH.get(p, "") for p in stats.index], fgcolor="white")),
                text=[f"{v:+.1f}%" for v in stats["vs"]], textposition="none",
                customdata=np.c_[stats["mean"], stats["ci"], stats["fill"] * 100],
                hovertemplate=("<b>%{y}</b><br>%{text} vs " + ref + "<br>mean cost %{customdata[0]:,.0f} "
                               "± %{customdata[1]:,.0f}<br>fill rate %{customdata[2]:.1f}%<extra></extra>")))
            # value labels just past the end of each whisker (or the cut edge), on the bar's side of zero
            ci_shown = stats["vs_ci"].where(stats["vs"].between(lo_x, hi_x), 0)
            end = (x + np.sign(stats["vs"]) * (ci_shown + 1.5)).clip(lo_x - 1.5, hi_x + 1.5)
            fig_a.add_trace(go.Scatter(
                y=stats.index, x=end, mode="text", text=[f"{v:+.1f}%" for v in stats["vs"]],
                textposition=["middle left" if v < 0 else "middle right" for v in stats["vs"]],
                textfont=dict(color=vs.INK, size=11), hoverinfo="skip", cliponaxis=False))
            fig_a.add_vline(x=0, line=dict(color="#666666", width=1))
            fig_a.update_layout(height=max(260, 34 * len(stats) + 80), template="plotly_white", showlegend=False,
                                xaxis=dict(title=f"Mean cost vs {ref} (%), lower is better", ticksuffix="%",
                                           range=[lo_x - 12, hi_x + 12], gridcolor=vs.GRID),
                                yaxis=dict(autorange="reversed"), margin=dict(t=10, b=40, l=10, r=40))
            st.plotly_chart(fig_a, use_container_width=True)
            st.caption("Whiskers: 95% confidence interval of the mean over seeds. Bars beyond ±60% are cut "
                       "at the edge and keep their real value as the label.")

        view = pd.DataFrame({
            "Group": [owner(p) for p in stats.index],
            "Mean total cost": stats["mean"].map("{:,.0f}".format),
            "95% CI": stats["ci"].map("± {:,.0f}".format),
            **({f"vs {ref}": stats["vs"].map(pct),
                "Seeds cheaper than every rule": stats["wins"].map(lambda w: f"{w} / {n_seeds}")} if ref else {}),
            "Fill rate": (100 * stats["fill"]).map("{:.1f}%".format),
            "Avg stock in chain": stats["stock"].map("{:,.1f}".format),
            "Bullwhip at factory (weekly)": stats["bw"].map("{:.2f}".format),
        }, index=stats.index.rename("Method"))
        st.dataframe(view, use_container_width=True, height=35 * (len(view) + 1) + 3)
        with st.expander("Total cost in each seed"):
            st.dataframe(per_seed[stats.index].T.style.format("{:,.0f}"), use_container_width=True)

STRESS_ORDER = ["PPO (RL)", "PPO-robust", "MARL + attention comm", "Echelon-HAPPO", "Echelon (s,S) rule",
                "PPO (raw quantity)", "(s,S) low-bullwhip rule", "(s,Q) low-bullwhip rule", "Base-stock", "(s, Q)", "(s, S)"]


def short_scenario(label: str) -> str:
    return {"Default (trained)": "Default", "High variance": "High variance", "Disruptions 5%": "Disruptions 5%",
            "Disruptions 15%": "Disruptions 15%", "Promotion spikes": "Promotions", "+30% level shift": "+30% demand",
            "Extra noise": "Demand noise"}.get(label, "Unseen product" if label.startswith("New SKU") else label)


with tab_stress:
    info_label("scen", "Every method under the same fixed stress scenarios", scenario_help, subheader=True,
               where=st)
    st.markdown(
        "Nine fixed scenarios on the **test period**, with every policy frozen (no re-tuning, no retraining): "
        "changed lead times, supplier disruptions, demand shocks, and an unseen product (the next study product's "
        "demand, with every method scaled to its demand level). Each cell is the mean over 20 lead-time seeds "
        "(learned methods: also over their 3 training seeds), compared with the **cheapest of our three tuned "
        "classical rules in that scenario**. Blue = cheaper, red = more expensive. These scenarios are fixed; "
        "the sidebar's lead-time and stress settings do not change them.")
    sf = PROJECT / "results" / "report_team_stress.csv"
    if not sf.exists():
        st.info("Stress results not found yet. Run `python -m src.teammates.stress_team` for each product, "
                "then `python -m src.teammates.stress_team --combine`.")
    else:
        allst = pd.read_csv(sf)
        d = allst[allst["sku"] == sku]
        if d.empty:
            st.info(f"No stress results for {sku}.")
        else:
            scen = list(dict.fromkeys(d["scenario"]))
            rows_m = [m for m in STRESS_ORDER if m in set(d["policy"])]
            pv = d.pivot(index="policy", columns="scenario", values="cost_vs_best_classical_%").loc[rows_m, scen]
            fill = d.pivot(index="policy", columns="scenario", values="fill_rate").loc[rows_m, scen]
            cost = d.pivot(index="policy", columns="scenario", values="total_cost").loc[rows_m, scen]
            ref = d.drop_duplicates("scenario").set_index("scenario")["best_classical"].loc[scen]
            cols = [short_scenario(c) for c in scen]
            lim = 50.0
            fig_s = go.Figure(go.Heatmap(
                z=pv.clip(-lim, lim).to_numpy(), x=cols, y=rows_m, zmin=-lim, zmax=lim, zmid=0,
                colorscale=[[0, "#1f6fc5"], [0.5, "#f2f2f2"], [1, "#d63b3b"]], xgap=2, ygap=2,
                colorbar=dict(title="vs cheapest<br>rule", ticksuffix="%", len=0.8),
                customdata=np.dstack([pv.to_numpy(), cost.to_numpy(), 100 * fill.to_numpy(),
                                      np.tile(ref.to_numpy(), (len(rows_m), 1))]),
                hovertemplate=("<b>%{y}</b><br>%{x}<br>%{customdata[0]:+.1f}% vs %{customdata[3]}"
                               "<br>mean cost %{customdata[1]:,.0f}<br>fill rate %{customdata[2]:.1f}%<extra></extra>")))
            for i, m in enumerate(rows_m):
                for j, c in enumerate(scen):
                    v = pv.loc[m, c]
                    fig_s.add_annotation(x=cols[j], y=m, text=f"{v:+.0f}%" if abs(v) >= 9.5 else f"{v:+.1f}%",
                                         showarrow=False, font=dict(size=11, color="white" if abs(v) > 28 else vs.INK))
            n_ours = sum(owner(m) == "Ours" for m in rows_m)
            n_team = sum(owner(m) == "Team method" for m in rows_m)
            for y_sep in (n_ours - 0.5, n_ours + n_team - 0.5):     # separate ours / other team methods / classical
                fig_s.add_shape(type="line", xref="paper", x0=0, x1=1, y0=y_sep, y1=y_sep,
                                line=dict(color=vs.INK2, width=1.5))
            fig_s.update_layout(height=60 + 38 * len(rows_m), template="plotly_white",
                                yaxis=dict(autorange="reversed"), xaxis=dict(side="top"),
                                margin=dict(t=40, b=10, l=10, r=10))
            st.markdown(f"**{sku} ({cfg0['data']['pattern']}).** Rows: ours, then the other team methods, then our "
                        "classical rules. Cells beyond ±50% keep the darkest colour but show their real value.")
            st.plotly_chart(fig_s, use_container_width=True)
            st.caption("Cheapest classical rule in each scenario: " +
                       ", ".join(f"{short_scenario(c)} {ref[c]}" for c in scen) + ".")

            st.markdown("**All three products.** In how many of the 9 scenarios each method is cheaper than "
                        "the cheapest classical rule, and its worst result.")
            summ = []
            for m in [x for x in STRESS_ORDER if x in set(allst["policy"]) and owner(x) != "Classical"]:
                r = {"Method": m, "Group": owner(m)}
                for k in sorted(allst["sku"].unique()):
                    x = allst[(allst["sku"] == k) & (allst["policy"] == m)]["cost_vs_best_classical_%"]
                    r[f"{k} cheaper"] = f"{(x < 0).sum()} / {len(x)}"
                    r[f"{k} worst"] = pct(x.max())
                summ.append(r)
            st.dataframe(pd.DataFrame(summ).set_index("Method"), use_container_width=True)
            with st.expander(f"Full numbers for {sku}"):
                tbl = d[["scenario", "policy", "owner", "total_cost", "cost_vs_best_classical_%", "fill_rate",
                         "bullwhip_weekly_Factory", "best_classical"]].copy()
                tbl["fill_rate"] = 100 * tbl["fill_rate"]
                st.dataframe(tbl.style.format({"total_cost": "{:,.0f}", "cost_vs_best_classical_%": "{:+.1f}%",
                                               "fill_rate": "{:.1f}%", "bullwhip_weekly_Factory": "{:.2f}"}),
                             use_container_width=True, hide_index=True)

with tab_live:
    if not chosen:
        st.info("Pick at least one policy in the sidebar.")
        st.stop()

    # ---------------------------------------------------------------- simulate
    results = {}
    for name in chosen:
        pol, kw = pols[name]
        if isinstance(pol, LarsPolicy):
            pol.split = SPLIT_NAME[period]      # its observation reads this period's calendar
        env = make_env(cfg, period, splits, forced_disruption=forced, **kw)
        t0 = time.perf_counter()
        h = run_episode(env, pol, seed=int(seed))
        results[name] = (h, kpis(h), (time.perf_counter() - t0) / len(h["cost"]) * 1e3)

    # ---------------------------------------------------------------- KPI tiles
    ref = "(s, S)" if "(s, S)" in results else chosen[0]
    kr = results[ref][1]
    for name in chosen:
        k = results[name][1]
        c0, c1, c2, c3, c4 = st.columns([1.3, 1, 1, 1, 1])
        c0.markdown(f"#### {name}")
        c0.caption(f"decision time {results[name][2]:.2f} ms/day")
        delta = None if name == ref else f"{100 * (k['total_cost'] / kr['total_cost'] - 1):+.1f}% vs {ref}"
        c1.metric("Total cost", f"{k['total_cost']:,.0f}", delta, delta_color="inverse")
        dfill = None if name == ref else f"{100 * (k['fill_rate'] - kr['fill_rate']):+.1f} pts"
        c2.metric("Fill rate (same-day)", f"{100 * k['fill_rate']:.1f}%", dfill)
        c3.metric("Avg retailer stock", f"{k['avg_on_hand_Retailer']:.1f} units")
        c4.metric("Bullwhip at factory (weekly)", f"{k['bullwhip_weekly_Factory']:.2f}")


    # ---------------------------------------------------------------- charts
    def figures(upto: int):
        fig = make_subplots(rows=2, cols=2, subplot_titles=(
            "Cumulative cost (thousands)", "Retailer on-hand inventory (units)",
            "Factory orders vs customer demand (weekly totals)", "Retailer backlog: unfilled customer demand (units)"),
            vertical_spacing=0.16, horizontal_spacing=0.08)
        for name in chosen:
            h = results[name][0]
            color = vs.POLICY_COLORS.get(name, vs.SERIES[5])
            x = np.arange(upto)
            dash = vs.LINE_DASH.get(name, "solid")   # policies sharing a hue are told apart by dashes
            common = dict(line=dict(color=color, width=1.6, dash=dash), name=name, legendgroup=name)
            fig.add_trace(go.Scatter(x=x, y=np.cumsum(h["cost"][:upto]) / 1e3, **common), 1, 1)
            fig.add_trace(go.Scatter(x=x, y=h["on_hand"][:upto, 0], showlegend=False, **common), 1, 2)
            nw = upto // 7
            fig.add_trace(go.Scatter(x=np.arange(nw) * 7 + 3.5, y=h["orders"][:nw * 7, 2].reshape(nw, 7).sum(1),
                                     showlegend=False, mode="lines+markers", marker=dict(size=4), **common), 2, 1)
            fig.add_trace(go.Scatter(x=x, y=h["backlog"][:upto, 0], showlegend=False, **common), 2, 2)
        h0 = results[chosen[0]][0]
        nw = upto // 7
        fig.add_trace(go.Scatter(x=np.arange(nw) * 7 + 3.5, y=h0["demand"][:nw * 7].reshape(nw, 7).sum(1),
                                 name="Customer demand", line=dict(color="#9c9c9c", width=1.5, dash="dot")), 2, 1)
        for r, c in ((1, 1), (1, 2), (2, 1), (2, 2)):
            if inj_disrupt:
                fig.add_vrect(x0=d_start, x1=d_start + d_len, fillcolor="#ec4647", opacity=0.08, line_width=0, row=r, col=c)
            if inj_promo:
                fig.add_vrect(x0=p_start, x1=p_start + p_len, fillcolor="#f2a600", opacity=0.15, line_width=0, row=r, col=c)
        n = len(results[chosen[0]][0]["cost"])
        fig.update_xaxes(range=[0, n], gridcolor=vs.GRID)
        fig.update_xaxes(title_text="Day of period", row=2)
        fig.update_yaxes(gridcolor=vs.GRID, rangemode="tozero")
        fig.update_layout(height=620, template="plotly_white", hovermode="x unified",
                          legend=dict(orientation="h", y=1.12, x=0), margin=dict(t=90, b=20))
        return fig


    n_days = len(results[chosen[0]][0]["cost"])
    placeholder = st.empty()
    if animate:
        for upto in range(10, n_days + 1, 10):
            placeholder.plotly_chart(figures(upto), use_container_width=True, key=f"anim{upto}")
            time.sleep(0.05)
    placeholder.plotly_chart(figures(n_days), use_container_width=True, key="final")
    legend = []
    if inj_disrupt:
        legend.append("red band = supplier disruption")
    if inj_promo:
        legend.append("yellow band = promotion spike")
    if legend:
        st.caption(" · ".join(legend))

    with st.expander("Full KPI table"):
        tbl = pd.DataFrame({n: r[1] for n, r in results.items()}).T
        st.dataframe(tbl.style.format("{:,.3f}"), use_container_width=True)
