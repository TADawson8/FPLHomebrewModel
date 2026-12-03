import plotly.express as px
import requests
import streamlit as st

from data import (
    POS_COLOURS,
    PRESET_MANAGERS,
    build_player_select_labels,
    fetch_bootstrap_static,
    fetch_model_sheet,
    fetch_public_team_data,
    get_default_captain_ids,
    get_latest_gw_from_bootstrap,
    merge_fpl_and_model_data,
    parse_fpl_bootstrap,
)
from solver import (
    compute_hit_penalty,
    optimize_squad,
    optimize_top_squads,
    recommend_transfer_plan,
)

st.set_page_config(page_title="FPL Optimiser", page_icon="⚽", layout="centered")


# --- 1. CACHED DATA LOADERS ---
@st.cache_data(ttl=900)
def load_bootstrap_static():
    return fetch_bootstrap_static()


@st.cache_data(ttl=60)
def load_model_sheet():
    return fetch_model_sheet()


@st.cache_data(ttl=300)
def load_public_team_data(team_id, gameweek):
    return fetch_public_team_data(team_id, gameweek)


# --- 2. UI CONFIGURATION (Sidebar) ---
st.sidebar.header("⚙️ Configuration")

if st.sidebar.button("🧹 Force Refresh Data"):
    st.cache_data.clear()
    for key in (
        "optimiser_results",
        "_last_bank_context",
        "_last_sellable_context",
        "assumed_bank",
        "custom_sellable_value",
        "captain_labels",
    ):
        st.session_state.pop(key, None)
    st.rerun()

try:
    bootstrap_data = load_bootstrap_static()
except requests.RequestException as exc:
    st.error(
        "🚨 Unable to load data from the official FPL API right now. "
        "The FPL game may be updating around a deadline — please try again shortly."
    )
    st.caption(f"Details: {exc}")
    st.stop()

latest_gw = max(1, min(38, get_latest_gw_from_bootstrap(bootstrap_data)))
fpl_base_df, team_normaliser = parse_fpl_bootstrap(bootstrap_data)

selected_manager = st.sidebar.selectbox(
    "Select Manager", list(PRESET_MANAGERS.keys())
)

if selected_manager == "Other / Custom":
    my_team_id = int(
        st.sidebar.number_input("Enter Custom Team ID", min_value=1, value=68303, step=1)
    )
else:
    my_team_id = PRESET_MANAGERS[selected_manager]
    st.sidebar.caption(f"Team ID: `{my_team_id}`")

gameweek = int(
    st.sidebar.number_input(
        "Gameweek", min_value=1, max_value=38, value=latest_gw, step=1
    )
)

prioritise_xi = st.sidebar.checkbox(
    "Prioritise Starting 11",
    value=True,
    help="Weighs starting players at 100% FI and bench players at 10% FI.",
)
force_cheap_gkp = st.sidebar.checkbox(
    "Force £4.0m Backup GKP",
    value=False,
    help="Forces the optimiser to select at least one £4.0m or cheaper Goalkeeper to save budget.",
)

free_transfers = st.sidebar.slider("Available Free Transfers", 1, 5, 1)
max_transfers = st.sidebar.slider("Max Transfers to Check", 1, 6, 2)
is_wildcard = st.sidebar.checkbox("Playing Wildcard? (15 Transfers)")

team_preview_error = None
try:
    preview_team_data = load_public_team_data(my_team_id, gameweek)
except requests.RequestException as exc:
    preview_team_data = None
    team_preview_error = str(exc)

if team_preview_error:
    st.sidebar.warning(
        "⚠️ Could not reach FPL picks endpoint; using manual bank/squad values."
    )

preview_squad_ids = preview_team_data["picks"] if preview_team_data else []

# Sync auto-filled bank balance before rendering the widget
bank_context = (my_team_id, gameweek)
if st.session_state.get("_last_bank_context") != bank_context:
    st.session_state["_last_bank_context"] = bank_context
    if preview_team_data is not None:
        st.session_state["assumed_bank"] = float(preview_team_data["bank"])
    elif "assumed_bank" not in st.session_state:
        st.session_state["assumed_bank"] = 0.0
st.session_state.setdefault("assumed_bank", 0.0)

assumed_bank = float(
    st.sidebar.number_input(
        "Money in Bank (£m)",
        min_value=0.0,
        step=0.1,
        format="%.1f",
        key="assumed_bank",
        help="Auto-filled from your latest FPL picks when available. Added to your squad value.",
    )
)
if preview_team_data is not None:
    st.sidebar.caption(
        f"Auto-filled from GW{gameweek} picks: £{preview_team_data['bank']:.1f}m in bank"
    )

# Optional sellable squad value override (for FPL 50% price-rise rule)
preview_squad_value_tenths = (
    int(
        fpl_base_df.loc[
            fpl_base_df["id"].isin(preview_squad_ids), "now_cost_tenths"
        ].sum()
    )
    if preview_squad_ids
    else 1000
)
preview_squad_value = preview_squad_value_tenths / 10.0

sellable_context = (my_team_id, gameweek, preview_squad_value_tenths)
if st.session_state.get("_last_sellable_context") != sellable_context:
    st.session_state["_last_sellable_context"] = sellable_context
    st.session_state["custom_sellable_value"] = float(preview_squad_value)
st.session_state.setdefault("custom_sellable_value", float(preview_squad_value))
st.session_state.setdefault("use_custom_sellable", False)

with st.sidebar.expander("💰 Budget / Selling Value"):
    st.caption(
        "FPL only returns 50% of player price rises when selling. "
        "Enable this override if your actual sellable squad value is lower than current prices."
    )
    use_custom_sellable = st.checkbox(
        "Override Sellable Squad Value",
        key="use_custom_sellable",
    )
    custom_sellable_value = float(
        st.number_input(
            "Sellable Squad Value (£m)",
            min_value=0.0,
            step=0.1,
            format="%.1f",
            key="custom_sellable_value",
            disabled=not use_custom_sellable,
        )
    )

_, label_to_id, id_to_label, all_player_labels = build_player_select_labels(
    fpl_base_df, preview_squad_ids
)

# Preview model sheet for dynamic default captaincy list
preview_sheet_df = None
try:
    preview_sheet_df, _ = load_model_sheet()
except requests.RequestException:
    preview_sheet_df = None

merged_preview_df = None
if preview_sheet_df is not None:
    try:
        merged_preview_df, _ = merge_fpl_and_model_data(
            fpl_base_df, preview_sheet_df, team_normaliser, captain_ids=None
        )
    except Exception:
        merged_preview_df = None

default_captain_ids = get_default_captain_ids(fpl_base_df, merged_preview_df)
default_captain_labels = [
    id_to_label[pid] for pid in default_captain_ids if pid in id_to_label
]

if "captain_labels" not in st.session_state:
    st.session_state["captain_labels"] = default_captain_labels
else:
    st.session_state["captain_labels"] = [
        lbl for lbl in st.session_state["captain_labels"] if lbl in label_to_id
    ]

st.sidebar.subheader("👑 Premium Captains")
captain_labels = st.sidebar.multiselect(
    "Select players to prioritise (+80 FI boost):",
    options=all_player_labels,
    key="captain_labels",
    help="Defaults come from the sheet's captaincy flags (or key premiums). Removing a player here removes their +80 FI captaincy boost.",
)
captain_ids = [label_to_id[lbl] for lbl in captain_labels]

st.sidebar.subheader("🔒 Player Overrides")
locked_labels = st.sidebar.multiselect(
    "Lock In (Force Keep / Buy):",
    options=all_player_labels,
    default=[],
    help="Forces the solver to include these players in the final squad. Your current squad is listed first.",
)
excluded_labels = st.sidebar.multiselect(
    "Force Sell / Exclude:",
    options=all_player_labels,
    default=[],
    help="Forces the solver to sell these players (if owned) or bans them from being bought.",
)

locked_ids = [label_to_id[lbl] for lbl in locked_labels]
excluded_ids = [label_to_id[lbl] for lbl in excluded_labels]
override_conflicts = set(locked_labels).intersection(set(excluded_labels))

if override_conflicts:
    st.sidebar.error(
        f"⚠️ Conflict: {', '.join(override_conflicts)} selected in both Lock and Exclude."
    )

# Snapshot of active sidebar settings for staleness checks
current_config = {
    "my_team_id": my_team_id,
    "gameweek": gameweek,
    "prioritise_xi": prioritise_xi,
    "force_cheap_gkp": force_cheap_gkp,
    "free_transfers": free_transfers,
    "max_transfers": max_transfers,
    "is_wildcard": is_wildcard,
    "assumed_bank": round(assumed_bank, 1),
    "use_custom_sellable": bool(use_custom_sellable),
    "custom_sellable_value": round(custom_sellable_value, 1)
    if use_custom_sellable
    else None,
    "captain_ids": tuple(sorted(captain_ids)),
    "locked_ids": tuple(sorted(locked_ids)),
    "excluded_ids": tuple(sorted(excluded_ids)),
}


# --- 3. MAIN APP DASHBOARD ---
st.title("⚽ FPL Transfer Optimiser")

tab_optimiser, tab_guide = st.tabs(["🚀 Transfer Optimiser", "📖 How to Use"])

with tab_guide:
    st.subheader("Welcome to the FPL Transfer Optimiser")
    st.write(
        "This tool uses Linear Programming (PuLP) and custom **Future Importance (FI)** "
        "ratings to find the mathematically optimal transfers for your squad."
    )

    st.markdown("### 1. Quick Start Guide")
    st.markdown(
        """
        1. **Select Your Team:** Choose your name from the **Select Manager** dropdown in the sidebar (or choose *Other / Custom* to enter any FPL Team ID).
        2. **Check the Gameweek:** The app automatically detects the current Gameweek, using your latest public squad picks and bank balance as the baseline.
        3. **Set Your Finances & Transfers:** Verify your **Available Free Transfers** (1 to 5) and **Money in Bank (£m)** (auto-filled from your latest picks, or editable if you've already made moves).
        4. **Run the Solver:** Switch to the **🚀 Transfer Optimiser** tab and click **🚀 Run Optimiser**.
        """
    )

    st.markdown("### 2. Understanding the Settings")
    st.markdown(
        """
        * **Prioritise Starting 11:** Weighs your best valid Starting XI at **100% FI** and your 4 bench players at **10% FI**. Untick this if you are playing a Bench Boost or want to spread value across all 15 players.
        * **Force £4.0m Backup GKP:** Essential for Wildcards—forces the solver to pick a £4.0m bench goalkeeper so maximum budget goes to your outfield starters.
        * **💰 Budget / Selling Value:** Because FPL only gives you 50% of price rises when selling, you can optionally enter your exact sellable squad value here.
        * **👑 Premium Captains:** Gives selected talismans a **+80 FI boost** in the captaincy slot so the solver builds around reliable long-term armband options. Defaults come from the sheet (or key premiums), and you can add or remove any FPL player.
        * **🔒 Player Overrides:**
            * **Lock In (Force Keep / Buy):** Guarantees a player stays in your squad (or forces the solver to transfer them in).
            * **Force Sell / Exclude:** Forces an owned player out of your squad, or blacklists a player from being suggested as a transfer target.
            * *Tip:* Your current 15 players are always sorted to the top of both dropdowns.
        """
    )

    st.markdown("### 3. How Recommendations Work")
    st.markdown(
        """
        * **Top 3 Runner-Up Plans:** Each transfer option expands to compare the **1st, 2nd, and 3rd best distinct squads**, showing the FI gap versus Plan #1 and remaining bank balance—helpful when a close runner-up offers cleaner team structure or more budget flexibility.
        * **Value Metric:** Calculated as `Future Importance / Price (£m)` to highlight budget gems.
        * **Rolling Transfers (Marginal Gain):** Extra transfers are only recommended if they add at least **+10.0 marginal FI per transfer**. If a 2nd move adds little beyond the 1st, the app advises making 1 move and rolling the spare FT.
        * **Points Hits & Wildcards:** Transfers beyond your free allocation carry a **-8.0 FI penalty** per hit, while **Wildcards carry 0 hit penalty**.
        * **Interactive Chart Filters & Diagnostics:** After running the optimiser, filter the **Price vs. Future Importance** scatter plot without losing results, and check the unmatched-player expander if any Google Sheet rows failed to match FPL.
        * **🔍 Finding a Custom Team ID:** Log into the official FPL website, click the **Points** tab, and look at your browser's URL: `fantasy.premierleague.com/entry/XXXXXX/event/...` — the number in the middle is your Team ID.
        """
    )

with tab_optimiser:
    if st.button("🚀 Run Optimiser", type="primary"):
        if override_conflicts:
            st.error(
                "🚨 Please resolve the player override conflict in the sidebar before running."
            )
            st.stop()

        with st.spinner("Fetching data and crunching numbers..."):
            try:
                elevenify_df, source_name = load_model_sheet()
            except requests.RequestException as exc:
                st.error(f"🚨 Failed to fetch the Google Sheet CSV link: {exc}")
                elevenify_df, source_name = None, None

            if elevenify_df is not None:
                merged_df, unmatched_df = merge_fpl_and_model_data(
                    fpl_base_df,
                    elevenify_df,
                    team_normaliser,
                    captain_ids=captain_ids,
                )

                try:
                    team_data = load_public_team_data(my_team_id, gameweek)
                except requests.RequestException as exc:
                    st.error(
                        f"🚨 Failed to fetch squad picks from the FPL API: {exc}"
                    )
                    team_data = None

                my_current_team_ids = team_data["picks"] if team_data else []

                if not my_current_team_ids:
                    st.error(
                        "🚨 Could not load squad picks for that Team ID and Gameweek."
                    )
                else:
                    squad_current_value_tenths = int(
                        merged_df.loc[
                            merged_df["id"].isin(my_current_team_ids),
                            "now_cost_tenths",
                        ].sum()
                    )
                    squad_current_value = squad_current_value_tenths / 10.0

                    effective_squad_value_tenths = (
                        int(round(custom_sellable_value * 10))
                        if use_custom_sellable
                        else squad_current_value_tenths
                    )
                    assumed_bank_tenths = int(round(assumed_bank * 10))
                    dynamic_budget_tenths = (
                        effective_squad_value_tenths + assumed_bank_tenths
                    )
                    dynamic_budget = dynamic_budget_tenths / 10.0

                    baseline_ids, base_fi = optimize_squad(
                        merged_df,
                        my_current_team_ids,
                        dynamic_budget,
                        exact_transfers=0,
                        prioritise_xi=prioritise_xi,
                        force_cheap_gkp=False,
                    )
                    baseline_feasible = baseline_ids is not None

                    squad_df = merged_df[
                        merged_df["id"].isin(my_current_team_ids)
                    ].copy()
                    squad_display = squad_df[
                        [
                            "Status",
                            "web_name",
                            "team_code",
                            "now_cost",
                            "Future Importance",
                            "Value",
                        ]
                    ].copy()
                    squad_display.rename(
                        columns={
                            "web_name": "Player",
                            "team_code": "Team",
                            "now_cost": "Price (£m)",
                        },
                        inplace=True,
                    )
                    squad_display.sort_values(
                        by="Future Importance", ascending=False, inplace=True
                    )

                    # Run transfer scenarios — Top 3 distinct squads per transfer count
                    scenarios = [15] if is_wildcard else range(1, max_transfers + 1)
                    scenario_results = []
                    prev_net = 0.0
                    prev_moves = 0

                    for moves in scenarios:
                        top_solutions = optimize_top_squads(
                            merged_df,
                            my_current_team_ids,
                            dynamic_budget,
                            exact_transfers=moves,
                            prioritise_xi=prioritise_xi,
                            force_cheap_gkp=force_cheap_gkp,
                            locked_ids=locked_ids,
                            excluded_ids=excluded_ids,
                            top_n=3,
                        )

                        if top_solutions:
                            hit_penalty = compute_hit_penalty(
                                moves, free_transfers, is_wildcard=is_wildcard
                            )
                            best_new_fi = top_solutions[0][1]
                            plans = []

                            for rank, (rec_ids, new_fi) in enumerate(
                                top_solutions, start=1
                            ):
                                fi_diff = new_fi - base_fi
                                net_fi_diff = fi_diff - hit_penalty
                                gap_vs_best = new_fi - best_new_fi

                                out_ids = [
                                    pid
                                    for pid in my_current_team_ids
                                    if pid not in rec_ids
                                ]
                                in_ids = [
                                    pid
                                    for pid in rec_ids
                                    if pid not in my_current_team_ids
                                ]
                                out_names = [
                                    merged_df.loc[
                                        merged_df["id"] == pid, "web_name"
                                    ].values[0]
                                    for pid in out_ids
                                ]
                                in_names = [
                                    merged_df.loc[
                                        merged_df["id"] == pid, "web_name"
                                    ].values[0]
                                    for pid in in_ids
                                ]

                                actual_moves = len(in_ids)
                                avg_gain = (
                                    net_fi_diff / actual_moves
                                    if actual_moves > 0
                                    else 0.0
                                )

                                new_squad_cost_tenths = int(
                                    merged_df.loc[
                                        merged_df["id"].isin(rec_ids),
                                        "now_cost_tenths",
                                    ].sum()
                                )
                                rem_bank = max(
                                    0.0,
                                    round(
                                        (dynamic_budget_tenths - new_squad_cost_tenths)
                                        / 10.0,
                                        1,
                                    ),
                                )

                                plans.append(
                                    {
                                        "rank": rank,
                                        "new_fi": new_fi,
                                        "net_fi_diff": net_fi_diff,
                                        "avg_gain": avg_gain,
                                        "actual_moves": actual_moves,
                                        "gap_vs_best": gap_vs_best,
                                        "out_names": out_names,
                                        "in_names": in_names,
                                        "rem_bank": rem_bank,
                                    }
                                )

                            best_plan = plans[0]
                            delta_moves = moves - prev_moves
                            marginal_gain = (
                                (best_plan["net_fi_diff"] - prev_net) / delta_moves
                                if (not is_wildcard and delta_moves > 0)
                                else best_plan["avg_gain"]
                            )
                            prev_net = best_plan["net_fi_diff"]
                            prev_moves = moves

                            scenario_results.append(
                                {
                                    "moves": moves,
                                    "actual_moves": best_plan["actual_moves"],
                                    "new_fi": best_plan["new_fi"],
                                    "net_fi_diff": best_plan["net_fi_diff"],
                                    "avg_gain": best_plan["avg_gain"],
                                    "marginal_gain": marginal_gain,
                                    "out_names": best_plan["out_names"],
                                    "in_names": best_plan["in_names"],
                                    "plans": plans,
                                }
                            )

                    # Pre-compute Mini-Wildcard scenarios (skip when Wildcard is active)
                    mw_results = []
                    if not is_wildcard and free_transfers < 5:
                        for target_ft in range(free_transfers + 1, 6):
                            mw_ids, mw_fi = optimize_squad(
                                merged_df,
                                my_current_team_ids,
                                dynamic_budget,
                                exact_transfers=target_ft,
                                prioritise_xi=prioritise_xi,
                                force_cheap_gkp=force_cheap_gkp,
                                locked_ids=locked_ids,
                                excluded_ids=excluded_ids,
                            )
                            if mw_ids:
                                mw_diff = mw_fi - base_fi
                                out_ids = [
                                    pid
                                    for pid in my_current_team_ids
                                    if pid not in mw_ids
                                ]
                                in_ids = [
                                    pid
                                    for pid in mw_ids
                                    if pid not in my_current_team_ids
                                ]
                                out_names = [
                                    merged_df.loc[
                                        merged_df["id"] == pid, "web_name"
                                    ].values[0]
                                    for pid in out_ids
                                ]
                                in_names = [
                                    merged_df.loc[
                                        merged_df["id"] == pid, "web_name"
                                    ].values[0]
                                    for pid in in_ids
                                ]

                                mw_squad_df = merged_df[
                                    merged_df["id"].isin(mw_ids)
                                ].copy()
                                mw_display = mw_squad_df[
                                    [
                                        "Status",
                                        "web_name",
                                        "team_code",
                                        "now_cost",
                                        "Future Importance",
                                        "Value",
                                    ]
                                ].copy()
                                mw_display.rename(
                                    columns={
                                        "web_name": "Player",
                                        "team_code": "Team",
                                        "now_cost": "Price (£m)",
                                    },
                                    inplace=True,
                                )
                                mw_display.sort_values(
                                    by="Future Importance",
                                    ascending=False,
                                    inplace=True,
                                )

                                mw_results.append(
                                    {
                                        "target_ft": target_ft,
                                        "wait_gws": target_ft - free_transfers,
                                        "feasible": True,
                                        "mw_fi": mw_fi,
                                        "mw_diff": mw_diff,
                                        "out_names": out_names,
                                        "in_names": in_names,
                                        "mw_display": mw_display,
                                    }
                                )
                            else:
                                mw_results.append(
                                    {
                                        "target_ft": target_ft,
                                        "wait_gws": target_ft - free_transfers,
                                        "feasible": False,
                                    }
                                )

                    # Persist complete run output in session state
                    st.session_state["optimiser_results"] = {
                        "config": current_config,
                        "source_name": source_name,
                        "squad_current_value": squad_current_value,
                        "dynamic_budget": dynamic_budget,
                        "squad_display": squad_display,
                        "base_fi": base_fi,
                        "baseline_feasible": baseline_feasible,
                        "locked_labels": list(locked_labels),
                        "excluded_labels": list(excluded_labels),
                        "locked_ids": list(locked_ids),
                        "excluded_ids": list(excluded_ids),
                        "is_wildcard": is_wildcard,
                        "free_transfers": free_transfers,
                        "scenario_results": scenario_results,
                        "merged_df": merged_df,
                        "unmatched_df": unmatched_df,
                        "mw_results": mw_results,
                    }

    # --- RENDER PERSISTED RESULTS ---
    if "optimiser_results" in st.session_state:
        res_data = st.session_state["optimiser_results"]

        if res_data["config"] != current_config:
            st.warning(
                "🔄 Sidebar settings have changed since your last run. Click **🚀 Run Optimiser** to refresh the calculations."
            )

        st.caption(
            f"Loaded Data Source: `{res_data['source_name']}` | "
            f"Total Transfer Budget: **£{res_data['dynamic_budget']:.1f}m**"
        )
        st.subheader(
            f"📋 Current Squad (Total Value: £{res_data['squad_current_value']:.1f}m)"
        )
        st.dataframe(
            res_data["squad_display"], hide_index=True, use_container_width=True
        )

        if res_data.get("baseline_feasible", True):
            st.success(
                f"**Baseline Squad Future Importance:** {res_data['base_fi']:.1f}"
            )
        else:
            st.warning(
                "⚠️ **Could not score your current 15-man squad** under the active budget/club constraints "
                "(e.g., if your custom Sellable Squad Value is below your squad's current cost or your squad has >3 players from one club). "
                "Net gains below are measured from `0.0`."
            )

        run_locked_labels = res_data["locked_labels"]
        run_excluded_labels = res_data["excluded_labels"]
        run_locked_ids = res_data["locked_ids"]
        run_excluded_ids = res_data["excluded_ids"]
        run_is_wildcard = res_data["is_wildcard"]
        run_free_transfers = res_data["free_transfers"]
        scenario_results = res_data["scenario_results"]

        if run_locked_labels or run_excluded_labels:
            st.caption(
                f"**Active Overrides** — "
                f"🔒 Locked: {', '.join(run_locked_labels) if run_locked_labels else 'None'} | "
                f"🚫 Excluded: {', '.join(run_excluded_labels) if run_excluded_labels else 'None'}"
            )

        if not scenario_results:
            st.warning(
                "⚠️ **No valid transfer plan found for your current constraints.** "
                "Check if your Keep/Sell overrides require more moves than `Max Transfers to Check`, "
                "exceed your budget, or violate the 3-players-per-club / position limits."
            )

        if not run_is_wildcard and scenario_results:
            rec = recommend_transfer_plan(
                scenario_results, run_free_transfers, threshold=10.0
            )
            action = rec["action"]

            if action == "partial_ft":
                rec_moves = rec["recommended_moves"]
                rolled_fts = rec["rolled_fts"]
                st.info(
                    f"💡 **Recommendation: Make {rec_moves} transfer(s) and roll {rolled_fts} FT.**\n\n"
                    f"- **{rec_moves} Move(s):** Net **+{rec['net_fi_diff']:.1f} FI** "
                    f"(Average **+{rec['avg_gain']:.1f} FI / transfer**).\n"
                    f"- Additional transfers add less than +10.0 marginal FI each. "
                    f"Rolling will give you **{rec['next_gw_fts']} FTs** next gameweek."
                )
            elif action == "all_ft":
                st.success(
                    f"🚀 **Recommendation: Use all {run_free_transfers} Free Transfers.**\n\n"
                    f"All {run_free_transfers} moves clear your +10.0 marginal FI threshold "
                    f"(Average: **+{rec['avg_gain']:.1f} FI / move**, Net: **+{rec['net_fi_diff']:.1f} FI**)."
                )
            elif action == "roll":
                best_1 = next(
                    (r for r in scenario_results if r["moves"] == 1), None
                )
                gain_text = (
                    f"{best_1['net_fi_diff']:+.1f} FI" if best_1 else "low return"
                )
                st.info(
                    f"💡 **Recommendation: Roll your transfer (0 moves).**\n\n"
                    f"The best 1-transfer move only nets {gain_text} (< 10.0 threshold). "
                    f"Rolling lets you bank **{rec['next_gw_fts']} FTs** next gameweek."
                )
            else:
                st.warning(
                    "⚠️ **Bank Cap Alert:** You are at the maximum of 5 banked FTs. "
                    "Make at least 1 move so you don't burn an incoming transfer next week."
                )

            best_hit = rec.get("best_hit_option")
            if best_hit is not None:
                hit_pts = (best_hit["moves"] - run_free_transfers) * 4
                st.caption(
                    f"💥 **Hit Note:** Taking a -{hit_pts} pt hit ({best_hit['moves']} moves) "
                    f"achieves Net **{best_hit['net_fi_diff']:+.1f} FI**, beating your best free-transfer option."
                )

        for res in scenario_results:
            if (
                res["net_fi_diff"] > 0
                or run_is_wildcard
                or run_locked_ids
                or run_excluded_ids
            ):
                moves = res["moves"]
                display_moves = res.get("actual_moves", moves) if run_is_wildcard else moves
                efficiency_badge = (
                    f"(Avg: {res['avg_gain']:+.1f}/move)" if display_moves > 1 else ""
                )
                expander_label = (
                    f"Option: Wildcard ({display_moves} Transfers) | Best Net FI Gain: {res['net_fi_diff']:+.1f} {efficiency_badge}"
                    if run_is_wildcard
                    else f"Option: {moves} Transfer(s) | Best Net FI Gain: {res['net_fi_diff']:+.1f} {efficiency_badge}"
                )

                with st.expander(expander_label):
                    if (
                        not run_is_wildcard
                        and moves <= run_free_transfers
                        and res.get("marginal_gain", res["avg_gain"]) < 10.0
                    ):
                        st.caption(
                            f"⚠️ *Marginal gain ({res.get('marginal_gain', res['avg_gain']):+.1f} FI) "
                            "is below the +10.0 FI threshold. Consider rolling remaining FT(s).*"
                        )

                    plans = res.get("plans", [])
                    if not plans:
                        st.write(
                            f"**🔴 SELL:** {', '.join(res['out_names']) if res['out_names'] else 'None'}"
                        )
                        st.write(
                            f"**🟢 BUY:** {', '.join(res['in_names']) if res['in_names'] else 'None'}"
                        )
                    elif run_is_wildcard:
                        for plan in plans:
                            rank_label = (
                                "🥇 #1 (Best)"
                                if plan["rank"] == 1
                                else f"#{plan['rank']}"
                            )
                            gap_text = (
                                "Optimal"
                                if plan["rank"] == 1
                                else f"{plan['gap_vs_best']:+.1f} FI vs #1"
                            )
                            st.markdown(
                                f"**{rank_label}** | {plan.get('actual_moves', display_moves)} moves | "
                                f"Net FI: **{plan['net_fi_diff']:+.1f}** "
                                f"({gap_text}) | Bank Left: **£{plan['rem_bank']:.1f}m**"
                            )
                            st.write(
                                f"**🔴 SELL:** {', '.join(plan['out_names']) if plan['out_names'] else 'None'}"
                            )
                            st.write(
                                f"**🟢 BUY:** {', '.join(plan['in_names']) if plan['in_names'] else 'None'}"
                            )
                            if plan["rank"] < len(plans):
                                st.divider()
                    else:
                        rows = [
                            "| Rank | 🔴 Sell | 🟢 Buy | Net FI Gain | Gap vs #1 | Bank (£m) |",
                            "| :--- | :--- | :--- | :---: | :---: | :---: |",
                        ]
                        for plan in plans:
                            rank_label = (
                                "**#1 (Best)**"
                                if plan["rank"] == 1
                                else f"#{plan['rank']}"
                            )
                            sell_str = (
                                ", ".join(plan["out_names"])
                                if plan["out_names"]
                                else "None"
                            )
                            buy_str = (
                                ", ".join(plan["in_names"])
                                if plan["in_names"]
                                else "None"
                            )
                            gap_str = (
                                "—"
                                if plan["rank"] == 1
                                else f"{plan['gap_vs_best']:+.1f}"
                            )
                            rows.append(
                                f"| {rank_label} | {sell_str} | {buy_str} | {plan['net_fi_diff']:+.1f} | {gap_str} | £{plan['rem_bank']:.1f}m |"
                            )
                        st.markdown("\n".join(rows))

        unmatched_df = res_data.get("unmatched_df")
        if unmatched_df is not None and not unmatched_df.empty:
            with st.expander(
                f"⚠️ {len(unmatched_df)} sheet player(s) could not be matched to FPL"
            ):
                st.caption(
                    "These rows in the Google Sheet did not match any FPL player "
                    "(often due to spelling, team mismatch, or transfers out of the league) and were ignored."
                )
                st.dataframe(
                    unmatched_df, hide_index=True, use_container_width=True
                )

        # --- INTERACTIVE SCATTER CHART (Powered by session_state) ---
        st.divider()
        st.subheader("📊 Price vs. Future Importance")
        merged_df = res_data["merged_df"]
        plot_base = merged_df[
            merged_df["In_Sheet"] & (merged_df["Future Importance"] > 10)
        ].copy()

        if not plot_base.empty:
            f_col1, f_col2 = st.columns([2, 1])
            with f_col1:
                selected_positions = st.multiselect(
                    "Filter by Position",
                    options=["GKP", "DEF", "MID", "FWD"],
                    default=["GKP", "DEF", "MID", "FWD"],
                )
            with f_col2:
                min_p = float(plot_base["now_cost"].min())
                max_p = float(plot_base["now_cost"].max())
                if min_p < max_p:
                    max_price_filter = st.slider(
                        "Max Price (£m)",
                        min_value=min_p,
                        max_value=max_p,
                        value=max_p,
                        step=0.5,
                    )
                else:
                    max_price_filter = max_p

            hide_flagged = st.checkbox(
                "Hide Injured / Doubtful Players (Only ✅ 100% Fit)", value=False
            )

            plot_df = plot_base[
                plot_base["pos_norm"].isin(selected_positions)
                & (plot_base["now_cost"] <= max_price_filter)
            ]
            if hide_flagged:
                plot_df = plot_df[plot_df["chance_of_playing_next_round"] == 100]

            if not plot_df.empty:
                fig = px.scatter(
                    plot_df,
                    x="now_cost",
                    y="Future Importance",
                    color="pos_norm",
                    color_discrete_map=POS_COLOURS,
                    hover_name="web_name",
                    hover_data={
                        "team_code": True,
                        "now_cost": True,
                        "Future Importance": True,
                        "Value": True,
                        "pos_norm": False,
                        "Status": True,
                    },
                    labels={
                        "now_cost": "Price (£m)",
                        "Future Importance": "FI",
                        "pos_norm": "Position",
                    },
                    title="Identify High-Value Budget Targets",
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No players match your current chart filters.")

        # --- MINI-WILDCARD TARGET PLANNER ---
        if not run_is_wildcard:
            st.divider()
            st.subheader("📅 Mini-Wildcard Target Planner")
            st.write(
                "FPL allows banking up to 5 Free Transfers. Check what a massive free overhaul looks like if you save up your moves:"
            )

            mw_results = res_data["mw_results"]
            if run_free_transfers >= 5 or not mw_results:
                st.info(
                    "You already have the maximum 5 Free Transfers banked! Use the regular transfer options above to plan your overhaul."
                )
            else:
                tabs = st.tabs(
                    [
                        f"Roll to {mw['target_ft']} FTs (Wait {mw['wait_gws']} GWs)"
                        for mw in mw_results
                    ]
                )
                for tab, mw in zip(tabs, mw_results):
                    with tab:
                        if mw["feasible"]:
                            st.success(
                                f"**Target Squad Future Importance:** {mw['mw_fi']:.1f} (Net Gain: {mw['mw_diff']:+.1f} FI for 0 hits)"
                            )
                            st.write(
                                f"**🔴 SELL:** {', '.join(mw['out_names']) if mw['out_names'] else 'None'}"
                            )
                            st.write(
                                f"**🟢 BUY:** {', '.join(mw['in_names']) if mw['in_names'] else 'None'}"
                            )

                            with st.expander("View Projected Target Squad"):
                                st.dataframe(
                                    mw["mw_display"],
                                    hide_index=True,
                                    use_container_width=True,
                                )
                        else:
                            st.warning(
                                "No feasible squad found for this transfer count with your active overrides."
                            )
