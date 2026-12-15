import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import data as data_module
from data import (
    TEAM_NORMALISER,
    estimate_free_transfers,
    fetch_public_team_data,
    merge_fpl_and_model_data,
    normalize_name,
    parse_fpl_bootstrap,
    resolve_effective_team_data,
)
from solver import (
    compute_hit_penalty,
    optimize_top_squads,
    recommend_transfer_plan,
)


def _make_sample_fpl_df():
    """Build a realistic synthetic FPL DataFrame across 8 clubs."""
    rows = [
        # GKPs (element_type=1)
        (1, "Raya", "David", "Raya", "ARS", 1, 55, 100),
        (2, "Sanchez", "Robert", "Sanchez", "CHE", 1, 45, 100),
        (3, "Trafford", "James", "Trafford", "BUR", 1, 40, 100),
        # DEFs (element_type=2)
        (4, "Gabriel", "Gabriel", "Magalhaes", "ARS", 2, 60, 100),
        (5, "Virgil", "Virgil", "van Dijk", "LIV", 2, 60, 100),
        (6, "Gvardiol", "Josko", "Gvardiol", "MCI", 2, 60, 100),
        (7, "Cucurella", "Marc", "Cucurella", "CHE", 2, 50, 100),
        (8, "Livramento", "Tino", "Livramento", "NEW", 2, 45, 100),
        (9, "Konsa", "Ezri", "Konsa", "AVL", 2, 45, 100),
        (10, "Mykolenko", "Vitalii", "Mykolenko", "EVE", 2, 45, 100),
        # MIDs (element_type=3)
        (11, "Palmer", "Cole", "Palmer", "CHE", 3, 105, 100),
        (12, "Saka", "Bukayo", "Saka", "ARS", 3, 100, 100),
        (13, "M.Salah", "Mohamed", "Salah", "LIV", 3, 130, 100),
        (14, "B.Fernandes", "Bruno", "Fernandes", "MUN", 3, 85, 100),
        (15, "Maddison", "James", "Maddison", "TOT", 3, 75, 100),
        (16, "Rogers", "Morgan", "Rogers", "AVL", 3, 55, 100),
        (17, "Gordon", "Anthony", "Gordon", "NEW", 3, 75, 100),
        # FWDs (element_type=4)
        (18, "Haaland", "Erling", "Haaland", "MCI", 4, 150, 100),
        (19, "Isak", "Alexander", "Isak", "NEW", 4, 85, 100),
        (20, "Joao Pedro", "Joao", "Pedro", "BHA", 4, 55, 100),
        (21, "Watkins", "Ollie", "Watkins", "AVL", 4, 90, 100),
        (22, "Delap", "Liam", "Delap", "IPS", 4, 55, 100),
    ]
    pos_map = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
    records = []
    for pid, web, first, second, team, etype, tenths, chance in rows:
        records.append(
            {
                "id": pid,
                "web_name": web,
                "first_name": first,
                "second_name": second,
                "team": pid,
                "element_type": etype,
                "now_cost": tenths / 10.0,
                "now_cost_tenths": tenths,
                "chance_of_playing_next_round": chance,
                "pos_norm": pos_map[etype],
                "team_code": team,
                "full_name": f"{first} {second}",
            }
        )
    return pd.DataFrame(records)


def _make_merged_df_for_solver():
    fpl_df = _make_sample_fpl_df()
    # Leave id=3 (Trafford, £4.0m BUR GKP) out of the sheet to test unlisted cheap GKP
    fi_by_id = {
        1: 55.0,
        2: 45.0,
        4: 70.0,
        5: 68.0,
        6: 65.0,
        7: 50.0,
        8: 48.0,
        9: 42.0,
        10: 40.0,
        11: 95.0,
        12: 92.0,
        13: 110.0,
        14: 82.0,
        15: 76.0,
        16: 62.0,
        17: 74.0,
        18: 115.0,
        19: 88.0,
        20: 66.0,
        21: 78.0,
        22: 52.0,
    }
    fpl_df["Future Importance"] = fpl_df["id"].map(fi_by_id).fillna(10.0)
    fpl_df["In_Sheet"] = fpl_df["id"].isin(fi_by_id)
    fpl_df["Sheet_Captain"] = fpl_df["id"].isin([11, 13, 18])
    fpl_df["Captaincy_Boost"] = fpl_df["Sheet_Captain"].astype(int)
    fpl_df["Status"] = "✅"
    fpl_df["Value"] = (fpl_df["Future Importance"] / fpl_df["now_cost"]).round(2)
    return fpl_df


def test_normalize_name_handles_accents_and_spacing():
    assert normalize_name("João Pedro") == "joao pedro"
    assert normalize_name("Ødegaard") == "odegaard"
    assert normalize_name("B. Fernandes") == "b.fernandes"
    assert normalize_name("B.Fernandes") == "b.fernandes"
    assert normalize_name("  Erling   Haaland ") == "erling haaland"


def test_merge_fpl_and_model_data_matching_and_diagnostics():
    bootstrap = {
        "teams": [
            {"id": 1, "short_name": "CHE", "name": "Chelsea"},
            {"id": 2, "short_name": "IPS", "name": "Ipswich"},
            {"id": 3, "short_name": "MUN", "name": "Man Utd"},
            {"id": 4, "short_name": "BUR", "name": "Burnley"},
            {"id": 5, "short_name": "BHA", "name": "Brighton"},
            {"id": 6, "short_name": "ARS", "name": "Arsenal"},
        ],
        "elements": [
            {
                "id": 101,
                "web_name": "Palmer",
                "first_name": "Cole",
                "second_name": "Palmer",
                "team": 1,
                "element_type": 3,
                "now_cost": 105,
                "chance_of_playing_next_round": 100,
            },
            {
                "id": 102,
                "web_name": "Palmer",
                "first_name": "Alex",
                "second_name": "Palmer",
                "team": 2,
                "element_type": 1,
                "now_cost": 40,
                "chance_of_playing_next_round": 100,
            },
            {
                "id": 103,
                "web_name": "Martinez",
                "first_name": "Lisandro",
                "second_name": "Martinez",
                "team": 3,
                "element_type": 2,
                "now_cost": 45,
                "chance_of_playing_next_round": 100,
            },
            {
                "id": 104,
                "web_name": "Trafford",
                "first_name": "James",
                "second_name": "Trafford",
                "team": 4,
                "element_type": 1,
                "now_cost": 45,
                "chance_of_playing_next_round": 100,
            },
            {
                "id": 105,
                "web_name": "João Pedro",
                "first_name": "João",
                "second_name": "Pedro",
                "team": 5,
                "element_type": 4,
                "now_cost": 55,
                "chance_of_playing_next_round": 100,
            },
            {
                "id": 106,
                "web_name": "Ødegaard",
                "first_name": "Martin",
                "second_name": "Ødegaard",
                "team": 6,
                "element_type": 3,
                "now_cost": 80,
                "chance_of_playing_next_round": 100,
            },
        ],
    }
    fpl_df, team_norm = parse_fpl_bootstrap(bootstrap)
    assert team_norm["burnley"] == "BUR"

    sheet_df = pd.DataFrame(
        [
            {
                "Player": "Palmer",
                "Team": "Unknown",
                "Position": "",
                "Future Importance": 98.0,
                "Captain": "Yes",
            },
            {
                "Player": "Martinez",
                "Team": "Unknown",
                "Position": "",
                "Future Importance": 60.0,
                "Captain": "",
            },
            {
                "Player": "Trafford",
                "Team": "Burnley",
                "Position": "GKP",
                "Future Importance": 44.0,
                "Captain": "",
            },
            {
                "Player": "Joao Pedro",
                "Team": "Brighton",
                "Position": "FWD",
                "Future Importance": 70.0,
                "Captain": "",
            },
            {
                "Player": "Odegaard",
                "Team": "ARS",
                "Position": "MID",
                "Future Importance": 77.0,
                "Captain": "",
            },
            {
                "Player": "Typo Player",
                "Team": "ARS",
                "Position": "MID",
                "Future Importance": 88.0,
                "Captain": "",
            },
        ]
    )

    # Explicitly override captain_ids to only Odegaard (106), ignoring sheet's Palmer flag
    merged_df, unmatched_df = merge_fpl_and_model_data(
        fpl_df, sheet_df, team_norm, captain_ids=[106]
    )

    by_id = merged_df.set_index("id")
    assert by_id.loc[101, "Future Importance"] == 98.0
    assert bool(by_id.loc[101, "In_Sheet"]) is True
    # Ipswich Alex Palmer and Man Utd Lisandro Martinez must NOT inherit unknown-team collision rows
    assert by_id.loc[102, "Future Importance"] == 10.0
    assert bool(by_id.loc[102, "In_Sheet"]) is False
    assert by_id.loc[103, "Future Importance"] == 10.0
    assert bool(by_id.loc[103, "In_Sheet"]) is False

    # Burnley + accent + Scandinavian transliteration matching
    assert by_id.loc[104, "Future Importance"] == 44.0
    assert by_id.loc[105, "Future Importance"] == 70.0
    assert by_id.loc[106, "Future Importance"] == 77.0

    # Captaincy override must exclude sheet-flagged Cole Palmer when unticked
    assert by_id.loc[101, "Captaincy_Boost"] == 0
    assert by_id.loc[106, "Captaincy_Boost"] == 1

    # Unmatched diagnostic must surface "Typo Player" (and unlinked collision rows)
    assert "Typo Player" in unmatched_df["Player"].tolist()


def test_compute_hit_penalty():
    assert compute_hit_penalty(15, free_transfers=1, is_wildcard=True) == 0
    assert compute_hit_penalty(1, free_transfers=1, is_wildcard=False) == 0
    assert compute_hit_penalty(2, free_transfers=2, is_wildcard=False) == 0
    assert compute_hit_penalty(3, free_transfers=1, is_wildcard=False) == 16


def test_recommend_transfer_plan_marginal_logic():
    # Move 1 = +30, Move 2 = +31 -> marginal gain for move 2 is +1 (< 10) -> do 1 and roll 1
    res = recommend_transfer_plan(
        [
            {"moves": 1, "net_fi_diff": 30.0, "avg_gain": 30.0},
            {"moves": 2, "net_fi_diff": 31.0, "avg_gain": 15.5},
        ],
        free_transfers=2,
    )
    assert res["action"] == "partial_ft"
    assert res["recommended_moves"] == 1
    assert res["rolled_fts"] == 1
    assert res["next_gw_fts"] == 2

    # Move 1 = +6, Move 2 = +24 -> 2-transfer combo averages +12/move -> use all 2 FTs
    res_combo = recommend_transfer_plan(
        [
            {"moves": 1, "net_fi_diff": 6.0, "avg_gain": 6.0},
            {"moves": 2, "net_fi_diff": 24.0, "avg_gain": 12.0},
        ],
        free_transfers=2,
    )
    assert res_combo["action"] == "all_ft"
    assert res_combo["recommended_moves"] == 2

    # Low gain with < 5 FTs -> roll
    res_roll = recommend_transfer_plan(
        [{"moves": 1, "net_fi_diff": 5.0, "avg_gain": 5.0}],
        free_transfers=2,
    )
    assert res_roll["action"] == "roll"
    assert res_roll["next_gw_fts"] == 3

    # Low gain at 5 FTs -> bank cap alert
    res_cap = recommend_transfer_plan(
        [{"moves": 1, "net_fi_diff": 5.0, "avg_gain": 5.0}],
        free_transfers=5,
    )
    assert res_cap["action"] == "bank_cap_alert"

    # Hit option outscores best FT plan
    res_hit = recommend_transfer_plan(
        [
            {"moves": 1, "net_fi_diff": 12.0, "avg_gain": 12.0},
            {"moves": 2, "net_fi_diff": 22.0, "avg_gain": 11.0},
        ],
        free_transfers=1,
    )
    assert res_hit["best_hit_option"]["moves"] == 2

    # Screenshot regression: FT=2, Move 1=+17.0, Move 2=+22.4, Move 3 (-4 hit)=+21.0
    # Hit must NOT trigger because +21.0 < both max_ft_net (+22.4) and effective (+27.0)
    res_screenshot = recommend_transfer_plan(
        [
            {"moves": 1, "net_fi_diff": 17.0, "avg_gain": 17.0},
            {"moves": 2, "net_fi_diff": 22.4, "avg_gain": 11.2},
            {"moves": 3, "net_fi_diff": 21.0, "avg_gain": 7.0},
        ],
        free_transfers=2,
    )
    assert res_screenshot["action"] == "partial_ft"
    assert res_screenshot["recommended_moves"] == 1
    assert res_screenshot["best_hit_option"] is None

    # Hit beats 2-FT raw net (+24.0 > +22.4) but still below effective (+17.0 + 10.0 = +27.0)
    res_below_roll_cost = recommend_transfer_plan(
        [
            {"moves": 1, "net_fi_diff": 17.0, "avg_gain": 17.0},
            {"moves": 2, "net_fi_diff": 22.4, "avg_gain": 11.2},
            {"moves": 3, "net_fi_diff": 24.0, "avg_gain": 8.0},
        ],
        free_transfers=2,
    )
    assert res_below_roll_cost["best_hit_option"] is None

    # Hit genuinely clears +27.0 effective bar
    res_clears_bar = recommend_transfer_plan(
        [
            {"moves": 1, "net_fi_diff": 17.0, "avg_gain": 17.0},
            {"moves": 2, "net_fi_diff": 22.4, "avg_gain": 11.2},
            {"moves": 3, "net_fi_diff": 28.0, "avg_gain": 9.3},
        ],
        free_transfers=2,
    )
    assert res_clears_bar["best_hit_option"]["moves"] == 3

    # Roll scenario: FT=1, Move 1=+5.0, Move 2 hit=+8.0 -> hit <= 10.0 rolled FT value
    res_roll_hit = recommend_transfer_plan(
        [
            {"moves": 1, "net_fi_diff": 5.0, "avg_gain": 5.0},
            {"moves": 2, "net_fi_diff": 8.0, "avg_gain": 4.0},
        ],
        free_transfers=1,
    )
    assert res_roll_hit["action"] == "roll"
    assert res_roll_hit["best_hit_option"] is None


def test_optimize_top_squads_constraints_budget_and_top_n():
    merged_df = _make_merged_df_for_solver()
    # 15 valid players: 2 GKP (1,2), 5 DEF (4,5,6,7,8), 5 MID (11,12,14,15,16), 3 FWD (18,19,20)
    current_ids = [1, 2, 4, 5, 6, 7, 8, 11, 12, 14, 15, 16, 18, 19, 20]

    # Exact current squad tenths sum: test float-precision robustness on 0 transfers
    exact_tenths = int(merged_df.loc[merged_df["id"].isin(current_ids), "now_cost_tenths"].sum())
    exact_budget = exact_tenths / 10.0

    baseline = optimize_top_squads(
        merged_df, current_ids, budget=exact_budget, exact_transfers=0, top_n=1
    )
    assert len(baseline) == 1
    assert set(baseline[0][0]) == set(current_ids)

    # Top 3 distinct 1-transfer plans with sufficient budget
    top3 = optimize_top_squads(
        merged_df, current_ids, budget=120.0, exact_transfers=1, top_n=3
    )
    assert len(top3) == 3
    squad_sets = [frozenset(ids) for ids, _ in top3]
    assert len(set(squad_sets)) == 3
    assert top3[0][1] >= top3[1][1] >= top3[2][1]

    # Verify FPL squad constraints on every solution
    for ids, _ in top3:
        sub = merged_df[merged_df["id"].isin(ids)]
        assert len(sub) == 15
        assert (sub["element_type"] == 1).sum() == 2
        assert (sub["element_type"] == 2).sum() == 5
        assert (sub["element_type"] == 3).sum() == 5
        assert (sub["element_type"] == 4).sum() == 3
        assert sub["team_code"].value_counts().max() <= 3


def test_optimize_top_squads_overrides_and_cheap_gkp():
    merged_df = _make_merged_df_for_solver()
    current_ids = [1, 2, 4, 5, 6, 7, 8, 11, 12, 14, 15, 16, 18, 19, 20]

    # Conflict returns empty list
    assert (
        optimize_top_squads(
            merged_df,
            current_ids,
            budget=120.0,
            exact_transfers=1,
            locked_ids=[13],
            excluded_ids=[13],
        )
        == []
    )

    # Lock in M.Salah (13) and exclude Palmer (11)
    forced = optimize_top_squads(
        merged_df,
        current_ids,
        budget=120.0,
        exact_transfers=1,
        locked_ids=[13],
        excluded_ids=[11],
        top_n=1,
    )
    assert len(forced) == 1
    assert 13 in forced[0][0]
    assert 11 not in forced[0][0]

    # Force cheap GKP allows unlisted £4.0m GKP (id=3) to be brought in
    cheap_gkp = optimize_top_squads(
        merged_df,
        current_ids,
        budget=120.0,
        exact_transfers=1,
        force_cheap_gkp=True,
        excluded_ids=[2],
        top_n=1,
    )
    assert len(cheap_gkp) == 1
    assert 3 in cheap_gkp[0][0]


def test_estimate_free_transfers_rollover_chips_and_late_join():
    history = {
        "current": [
            {"event": 1, "event_transfers": 0},
            {"event": 2, "event_transfers": 0},
            {"event": 3, "event_transfers": 0},
            {"event": 4, "event_transfers": 5},  # Wildcard week
            {"event": 5, "event_transfers": 0},
            {"event": 6, "event_transfers": 0},
            {"event": 7, "event_transfers": 0},
            {"event": 8, "event_transfers": 2},
            {"event": 9, "event_transfers": 4},  # Hit (-4/-8) resets to 0 + 1
            {"event": 10, "event_transfers": 0},
            {"event": 11, "event_transfers": 11},  # Free Hit week
        ],
        "chips": [
            {"name": "wildcard", "event": 4},
            {"name": "freehit", "event": 11},
        ],
    }

    assert estimate_free_transfers(history, up_to_gw=1) == 1
    assert estimate_free_transfers(history, up_to_gw=2) == 2
    assert estimate_free_transfers(history, up_to_gw=3) == 3
    # Wildcard in GW4 preserves 3 FTs without accruing an extra FT
    assert estimate_free_transfers(history, up_to_gw=4) == 3
    assert estimate_free_transfers(history, up_to_gw=5) == 4
    # Cap at 5 FTs
    assert estimate_free_transfers(history, up_to_gw=6) == 5
    assert estimate_free_transfers(history, up_to_gw=7) == 5
    # Used 2 of 5 -> 3 left + 1 = 4 FTs
    assert estimate_free_transfers(history, up_to_gw=8) == 4
    # Used 4 -> 0 left + 1 = 1 FT
    assert estimate_free_transfers(history, up_to_gw=9) == 1
    assert estimate_free_transfers(history, up_to_gw=10) == 2
    # Free Hit in GW11 preserves 2 FTs
    assert estimate_free_transfers(history, up_to_gw=11) == 2

    # Late-joining manager starting in GW5 gets 1 FT entering GW6
    late_history = {
        "current": [
            {"event": 5, "event_transfers": 0},
            {"event": 6, "event_transfers": 0},
        ],
        "chips": [],
    }
    assert estimate_free_transfers(late_history, up_to_gw=5) == 1
    assert estimate_free_transfers(late_history, up_to_gw=6) == 2


def test_optimize_top_squads_min_buy_chance_and_custom_weights():
    merged_df = _make_merged_df_for_solver()
    current_ids = [1, 2, 4, 5, 6, 7, 8, 11, 12, 14, 15, 16, 18, 19, 20]

    # Mark non-owned M.Salah (id=13) as 50% doubtful
    merged_df.loc[merged_df["id"] == 13, "chance_of_playing_next_round"] = 50

    # Allowed when min_buy_chance=1 (only 0% blocked)
    allow_doubtful = optimize_top_squads(
        merged_df,
        current_ids,
        budget=120.0,
        exact_transfers=1,
        locked_ids=[],
        excluded_ids=[11],
        min_buy_chance=1,
    )
    assert len(allow_doubtful) == 1
    assert 13 in allow_doubtful[0][0]

    # Blocked when min_buy_chance=75
    block_doubtful = optimize_top_squads(
        merged_df,
        current_ids,
        budget=120.0,
        exact_transfers=1,
        excluded_ids=[11],
        min_buy_chance=75,
    )
    assert len(block_doubtful) == 1
    assert 13 not in block_doubtful[0][0]

    # Already-owned 50% doubtful player (id=14) can still be kept even when min_buy_chance=100
    merged_df.loc[merged_df["id"] == 14, "chance_of_playing_next_round"] = 50
    keep_owned = optimize_top_squads(
        merged_df,
        current_ids,
        budget=120.0,
        exact_transfers=0,
        min_buy_chance=100,
    )
    assert len(keep_owned) == 1
    assert 14 in keep_owned[0][0]

    # Changing bench_weight and captain_boost_fi changes objective predictably
    low_weights = optimize_top_squads(
        merged_df,
        current_ids,
        budget=120.0,
        exact_transfers=0,
        bench_weight=0.1,
        captain_boost_fi=80.0,
    )
    high_weights = optimize_top_squads(
        merged_df,
        current_ids,
        budget=120.0,
        exact_transfers=0,
        bench_weight=0.5,
        captain_boost_fi=120.0,
    )
    assert high_weights[0][1] > low_weights[0][1]


def test_resolve_effective_team_data_reverts_free_hit():
    gw14 = {
        "picks": [1, 2, 4, 5, 6, 7, 8, 11, 12, 14, 15, 16, 18, 19, 20],
        "bank": 2.3,
        "bank_tenths": 23,
        "value": 104.1,
        "value_tenths": 1041,
        "active_chip": None,
    }
    gw15_fh = {
        "picks": [1, 3, 4, 5, 9, 10, 11, 13, 14, 15, 16, 17, 18, 21, 22],
        "bank": 0.4,
        "bank_tenths": 4,
        "value": 102.1,
        "value_tenths": 1021,
        "active_chip": "freehit",
    }

    calls = []

    def fake_fetch(gw):
        calls.append(gw)
        if gw == 14:
            return gw14
        if gw == 15:
            return gw15_fh
        return None

    # GW15 Free Hit reverts automatically to GW14 permanent squad & bank
    resolved = resolve_effective_team_data(fake_fetch, 15)
    assert calls == [15, 14]
    assert resolved["picks"] == gw14["picks"]
    assert resolved["bank"] == 2.3
    assert resolved["bank_tenths"] == 23
    assert resolved["value"] == 104.1
    assert resolved["value_tenths"] == 1041
    assert resolved["reverted_from_free_hit"] is True
    assert resolved["source_gw"] == 14
    assert resolved["free_hit_gw"] == 15
    assert resolved["requested_gw"] == 15

    # Explicit opt-out preserves the Free Hit squad
    calls.clear()
    unreverted = resolve_effective_team_data(fake_fetch, 15, revert_free_hit=False)
    assert calls == [15]
    assert unreverted["picks"] == gw15_fh["picks"]
    assert unreverted["reverted_from_free_hit"] is False
    assert unreverted["source_gw"] == 15
    assert unreverted["free_hit_gw"] is None

    # Non-Free-Hit chips do not trigger a prior-GW fetch
    for chip in (None, "wildcard", "bboost", "3xc"):
        chip_calls = []

        def fetch_chip(gw, chip_name=chip):
            chip_calls.append(gw)
            return {**gw14, "active_chip": chip_name}

        res_chip = resolve_effective_team_data(fetch_chip, 14)
        assert chip_calls == [14]
        assert res_chip["reverted_from_free_hit"] is False
        assert res_chip["source_gw"] == 14

    # Consecutive Free Hits walk back to the last non-Free-Hit GW
    consec_calls = []

    def fetch_consec(gw):
        consec_calls.append(gw)
        if gw == 13:
            return gw14
        if gw in (14, 15):
            return gw15_fh
        return None

    res_consec = resolve_effective_team_data(fetch_consec, 15)
    assert consec_calls == [15, 14, 13]
    assert res_consec["reverted_from_free_hit"] is True
    assert res_consec["source_gw"] == 13
    assert res_consec["free_hit_gw"] == 15

    # GW1 or missing prior GW falls back gracefully to the requested GW
    res_missing_prev = resolve_effective_team_data(
        lambda gw: gw15_fh if gw == 1 else None, 1
    )
    assert res_missing_prev["picks"] == gw15_fh["picks"]
    assert res_missing_prev["reverted_from_free_hit"] is False
    assert res_missing_prev["source_gw"] == 1

    # Missing requested GW returns None
    assert resolve_effective_team_data(lambda gw: None, 15) is None


def test_fetch_public_team_data_reverts_free_hit_over_http(monkeypatch):
    requested_urls = []

    class FakeResponse:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return self._payload

    def fake_get(url, headers=None, timeout=None):
        requested_urls.append(url)
        if url.endswith("/entry/68303/event/15/picks/"):
            return FakeResponse(
                200,
                {
                    "active_chip": "freehit",
                    "entry_history": {"bank": 5, "value": 1020},
                    "picks": [{"element": 100 + i} for i in range(15)],
                },
            )
        if url.endswith("/entry/68303/event/14/picks/"):
            return FakeResponse(
                200,
                {
                    "active_chip": None,
                    "entry_history": {"bank": 23, "value": 1041},
                    "picks": [{"element": 200 + i} for i in range(15)],
                },
            )
        return FakeResponse(404, {})

    monkeypatch.setattr(data_module.requests, "get", fake_get)

    team_data = fetch_public_team_data(68303, 15)
    assert requested_urls == [
        "https://fantasy.premierleague.com/api/entry/68303/event/15/picks/",
        "https://fantasy.premierleague.com/api/entry/68303/event/14/picks/",
    ]
    assert team_data["picks"] == [200 + i for i in range(15)]
    assert team_data["bank"] == 2.3
    assert team_data["value"] == 104.1
    assert team_data["reverted_from_free_hit"] is True
    assert team_data["source_gw"] == 14
    assert team_data["free_hit_gw"] == 15
