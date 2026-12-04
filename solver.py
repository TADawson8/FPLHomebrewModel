import pulp


def optimize_top_squads(
    merged_df,
    current_team_ids,
    budget,
    exact_transfers,
    prioritise_xi=True,
    force_cheap_gkp=False,
    locked_ids=None,
    excluded_ids=None,
    top_n=1,
    min_buy_chance=1,
    bench_weight=0.1,
    captain_boost_fi=80.0,
):
    """Solve for up to top_n distinct optimal 15-man squads using integer cuts."""
    locked_ids = set(locked_ids or [])
    excluded_ids = set(excluded_ids or [])
    current_team_set = set(current_team_ids or [])

    if locked_ids.intersection(excluded_ids):
        return []

    prob = pulp.LpProblem("FPL_Optimizer", pulp.LpMaximize)
    players = merged_df.index.tolist()

    has_tenths = "now_cost_tenths" in merged_df.columns
    cost_tenths = {
        p: (
            int(merged_df.loc[p, "now_cost_tenths"])
            if has_tenths
            else int(round(float(merged_df.loc[p, "now_cost"]) * 10))
        )
        for p in players
    }
    budget_tenths = int(round(float(budget) * 10))

    squad_vars = pulp.LpVariable.dicts("Squad", players, cat="Binary")
    captain_vars = pulp.LpVariable.dicts("Captain", players, cat="Binary")

    prob += pulp.lpSum([squad_vars[p] for p in players]) == 15
    prob += (
        pulp.lpSum(
            [squad_vars[p] for p in players if merged_df.loc[p, "element_type"] == 1]
        )
        == 2
    )
    prob += (
        pulp.lpSum(
            [squad_vars[p] for p in players if merged_df.loc[p, "element_type"] == 2]
        )
        == 5
    )
    prob += (
        pulp.lpSum(
            [squad_vars[p] for p in players if merged_df.loc[p, "element_type"] == 3]
        )
        == 5
    )
    prob += (
        pulp.lpSum(
            [squad_vars[p] for p in players if merged_df.loc[p, "element_type"] == 4]
        )
        == 3
    )

    if force_cheap_gkp:
        prob += (
            pulp.lpSum(
                [
                    squad_vars[p]
                    for p in players
                    if merged_df.loc[p, "element_type"] == 1 and cost_tenths[p] <= 40
                ]
            )
            >= 1
        )

    for team in merged_df["team_code"].unique():
        prob += (
            pulp.lpSum(
                [
                    squad_vars[p]
                    for p in players
                    if merged_df.loc[p, "team_code"] == team
                ]
            )
            <= 3
        )

    prob += pulp.lpSum([squad_vars[p] * cost_tenths[p] for p in players]) <= budget_tenths
    prob += pulp.lpSum([captain_vars[p] for p in players]) == 1

    transfers_in = pulp.lpSum(
        [
            squad_vars[p]
            for p in players
            if merged_df.loc[p, "id"] not in current_team_set
        ]
    )
    if exact_transfers >= 15:
        prob += transfers_in <= 15
    else:
        prob += transfers_in == exact_transfers

    for p in players:
        prob += captain_vars[p] <= squad_vars[p]
        pid = merged_df.loc[p, "id"]

        if pid in locked_ids:
            prob += squad_vars[p] == 1
            continue
        if pid in excluded_ids:
            prob += squad_vars[p] == 0
            continue

        is_injured = float(merged_df.loc[p, "chance_of_playing_next_round"]) < float(
            min_buy_chance
        )
        is_unlisted = not bool(merged_df.loc[p, "In_Sheet"])
        is_cheap_gkp = merged_df.loc[p, "element_type"] == 1 and cost_tenths[p] <= 40

        if pid not in current_team_set:
            if is_injured:
                prob += squad_vars[p] == 0
            elif is_unlisted and not (force_cheap_gkp and is_cheap_gkp):
                prob += squad_vars[p] == 0

    objective = []
    if prioritise_xi:
        starting_vars = pulp.LpVariable.dicts("Starter", players, cat="Binary")

        prob += pulp.lpSum([starting_vars[p] for p in players]) == 11
        prob += (
            pulp.lpSum(
                [
                    starting_vars[p]
                    for p in players
                    if merged_df.loc[p, "element_type"] == 1
                ]
            )
            == 1
        )
        prob += (
            pulp.lpSum(
                [
                    starting_vars[p]
                    for p in players
                    if merged_df.loc[p, "element_type"] == 2
                ]
            )
            >= 3
        )
        prob += (
            pulp.lpSum(
                [
                    starting_vars[p]
                    for p in players
                    if merged_df.loc[p, "element_type"] == 2
                ]
            )
            <= 5
        )
        prob += (
            pulp.lpSum(
                [
                    starting_vars[p]
                    for p in players
                    if merged_df.loc[p, "element_type"] == 3
                ]
            )
            >= 2
        )
        prob += (
            pulp.lpSum(
                [
                    starting_vars[p]
                    for p in players
                    if merged_df.loc[p, "element_type"] == 3
                ]
            )
            <= 5
        )
        prob += (
            pulp.lpSum(
                [
                    starting_vars[p]
                    for p in players
                    if merged_df.loc[p, "element_type"] == 4
                ]
            )
            >= 1
        )
        prob += (
            pulp.lpSum(
                [
                    starting_vars[p]
                    for p in players
                    if merged_df.loc[p, "element_type"] == 4
                ]
            )
            <= 3
        )

        for p in players:
            prob += starting_vars[p] <= squad_vars[p]
            prob += captain_vars[p] <= starting_vars[p]

            base_fi = float(merged_df.loc[p, "Future Importance"])
            cap_boost = float(merged_df.loc[p, "Captaincy_Boost"])
            objective.append(
                starting_vars[p] * base_fi
                + (squad_vars[p] - starting_vars[p]) * (base_fi * float(bench_weight))
                + captain_vars[p] * (base_fi + (cap_boost * float(captain_boost_fi)))
            )
    else:
        for p in players:
            base_fi = float(merged_df.loc[p, "Future Importance"])
            cap_boost = float(merged_df.loc[p, "Captaincy_Boost"])
            objective.append(
                squad_vars[p] * base_fi
                + captain_vars[p] * (base_fi + (cap_boost * float(captain_boost_fi)))
            )

    prob += pulp.lpSum(objective)

    solutions = []
    for k in range(top_n):
        prob.solve(pulp.PULP_CBC_CMD(msg=False))
        if pulp.LpStatus[prob.status] == "Optimal":
            selected_indices = [
                p
                for p in players
                if squad_vars[p].varValue is not None
                and round(squad_vars[p].varValue) == 1
            ]
            selected_ids = [int(merged_df.loc[p, "id"]) for p in selected_indices]
            total_fi = float(pulp.value(prob.objective))
            solutions.append((selected_ids, total_fi))

            if k < top_n - 1:
                # Standard integer ("no-good") cut: at most 14 players may repeat from this squad
                prob += (
                    pulp.lpSum([squad_vars[p] for p in selected_indices]) <= 14,
                    f"NoGoodCut_{k}",
                )
        else:
            break

    return solutions


def optimize_squad(
    merged_df,
    current_team_ids,
    budget,
    exact_transfers,
    prioritise_xi=True,
    force_cheap_gkp=False,
    locked_ids=None,
    excluded_ids=None,
    min_buy_chance=1,
    bench_weight=0.1,
    captain_boost_fi=80.0,
):
    """Return the single highest-FI valid squad and its objective value."""
    solutions = optimize_top_squads(
        merged_df,
        current_team_ids,
        budget,
        exact_transfers,
        prioritise_xi=prioritise_xi,
        force_cheap_gkp=force_cheap_gkp,
        locked_ids=locked_ids,
        excluded_ids=excluded_ids,
        top_n=1,
        min_buy_chance=min_buy_chance,
        bench_weight=bench_weight,
        captain_boost_fi=captain_boost_fi,
    )
    return solutions[0] if solutions else (None, 0)


def compute_hit_penalty(moves, free_transfers, is_wildcard=False, hit_cost=8):
    """Return the FI hit penalty for exceeding free transfers (0 on Wildcard)."""
    if is_wildcard:
        return 0
    return max(0, (moves - free_transfers) * hit_cost)


def recommend_transfer_plan(scenario_results, free_transfers, threshold=10.0):
    """Recommend how many free transfers to use based on marginal FI gain."""
    by_moves = {r["moves"]: r for r in scenario_results}

    best_k = 0
    best_net = 0.0
    for k in range(1, free_transfers + 1):
        if k not in by_moves:
            continue
        delta_moves = k - best_k
        delta_fi = by_moves[k]["net_fi_diff"] - best_net
        if delta_moves > 0 and (delta_fi / delta_moves) >= threshold:
            best_k = k
            best_net = by_moves[k]["net_fi_diff"]

    rolled_fts = free_transfers - best_k
    best_effective_val = best_net + (rolled_fts * threshold)
    max_ft_net = max(
        [0.0]
        + [r["net_fi_diff"] for r in scenario_results if r["moves"] <= free_transfers]
    )
    hit_bar = max(best_effective_val, max_ft_net)

    hit_candidates = [
        r
        for r in scenario_results
        if r["moves"] > free_transfers
        and r["net_fi_diff"] > hit_bar
        and r["net_fi_diff"] > 0
    ]
    best_hit_option = (
        max(hit_candidates, key=lambda r: r["net_fi_diff"]) if hit_candidates else None
    )

    if best_k == 0 and free_transfers >= 5:
        action = "bank_cap_alert"
    elif best_k == 0:
        action = "roll"
    elif best_k < free_transfers:
        action = "partial_ft"
    else:
        action = "all_ft"

    best_move_result = by_moves.get(best_k)
    next_gw_fts = min(5, rolled_fts + 1)

    return {
        "action": action,
        "recommended_moves": best_k,
        "rolled_fts": rolled_fts,
        "next_gw_fts": next_gw_fts,
        "net_fi_diff": best_move_result["net_fi_diff"] if best_move_result else 0.0,
        "avg_gain": best_move_result["avg_gain"] if best_move_result else 0.0,
        "best_move_result": best_move_result,
        "best_hit_option": best_hit_option,
    }
