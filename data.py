import io
import re
import unicodedata
import pandas as pd
import requests

FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
MODEL_SHEET_CSV_URL = (
    "https://docs.google.com/spreadsheets/d/e/"
    "2PACX-1vQW_3C7uC0pY0_CPCGcqWiOKq7t2esNSmmejclfaE5dTgAfxLsec_dnJ-m40qJk7TWxjSRcN7KMivZm"
    "/pub?output=csv"
)
REQUEST_TIMEOUT = 15
REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0"}

TEAM_NORMALISER = {
    "arsenal": "ARS",
    "ars": "ARS",
    "aston villa": "AVL",
    "villa": "AVL",
    "avl": "AVL",
    "bournemouth": "BOU",
    "afc bournemouth": "BOU",
    "bou": "BOU",
    "brentford": "BRE",
    "bre": "BRE",
    "brighton": "BHA",
    "brighton & hove albion": "BHA",
    "bha": "BHA",
    "burnley": "BUR",
    "burnley fc": "BUR",
    "bur": "BUR",
    "chelsea": "CHE",
    "che": "CHE",
    "crystal palace": "CRY",
    "palace": "CRY",
    "cry": "CRY",
    "everton": "EVE",
    "eve": "EVE",
    "fulham": "FUL",
    "ful": "FUL",
    "ipswich": "IPS",
    "ipswich town": "IPS",
    "ips": "IPS",
    "leicester": "LEI",
    "leicester city": "LEI",
    "lei": "LEI",
    "leeds": "LEE",
    "leeds united": "LEE",
    "lee": "LEE",
    "liverpool": "LIV",
    "liv": "LIV",
    "luton": "LUT",
    "luton town": "LUT",
    "lut": "LUT",
    "manchester city": "MCI",
    "man city": "MCI",
    "mci": "MCI",
    "manchester united": "MUN",
    "man utd": "MUN",
    "man united": "MUN",
    "mun": "MUN",
    "newcastle": "NEW",
    "newcastle united": "NEW",
    "new": "NEW",
    "nottingham forest": "NFO",
    "nott'm forest": "NFO",
    "nfo": "NFO",
    "sheffield united": "SHU",
    "sheffield utd": "SHU",
    "shu": "SHU",
    "southampton": "SOU",
    "sou": "SOU",
    "sunderland": "SUN",
    "sun": "SUN",
    "tottenham": "TOT",
    "tottenham hotspur": "TOT",
    "spurs": "TOT",
    "tot": "TOT",
    "west ham": "WHU",
    "west ham united": "WHU",
    "whu": "WHU",
    "wolverhampton wanderers": "WOL",
    "wolves": "WOL",
    "wol": "WOL",
}

POS_NORMALISER = {
    "GK": "GKP",
    "GKP": "GKP",
    "GOALKEEPER": "GKP",
    "DEF": "DEF",
    "D": "DEF",
    "DEFENDER": "DEF",
    "MID": "MID",
    "M": "MID",
    "MIDFIELDER": "MID",
    "FWD": "FWD",
    "FW": "FWD",
    "F": "FWD",
    "ST": "FWD",
    "FORWARD": "FWD",
}

POS_COLOURS = {
    "GKP": "#F59E0B",
    "DEF": "#3B82F6",
    "MID": "#10B981",
    "FWD": "#EF4444",
}

PRESET_MANAGERS = {
    "Toby": 68303,
    "Femi": 6179091,
    "James": 7312692,
    "Henry": 6407418,
    "Dara": 4565888,
    "David": 7971367,
    "Katie": 5378376,
    "Sandra": 1681884,
    "Liz": 3635391,
    "Other / Custom": None,
}

FALLBACK_CAPTAIN_NAMES = [
    "Palmer",
    "Saka",
    "Isak",
    "B.Fernandes",
    "Haaland",
    "M.Salah",
    "João Pedro",
]

_TRANSLIT_MAP = str.maketrans({
    "ø": "o",
    "æ": "ae",
    "œ": "oe",
    "ß": "ss",
    "ł": "l",
    "đ": "d",
    "ð": "d",
    "þ": "th",
})


def normalize_name(text):
    """Normalize a player or team string for accent- and spacing-insensitive matching."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    raw = str(text).strip()
    if not raw or raw.lower() == "nan":
        return ""
    decomposed = unicodedata.normalize("NFKD", raw)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    lowered = stripped.lower().translate(_TRANSLIT_MAP)
    collapsed = " ".join(lowered.split())
    return re.sub(r"\.\s*", ".", collapsed)


def fetch_bootstrap_static(timeout=REQUEST_TIMEOUT):
    """Fetch the raw FPL bootstrap-static JSON payload."""
    response = requests.get(
        FPL_BOOTSTRAP_URL, headers=REQUEST_HEADERS, timeout=timeout
    )
    response.raise_for_status()
    return response.json()


def get_latest_gw_from_bootstrap(bootstrap_data):
    """Return the active gameweek ID (or most recent finished GW) from bootstrap JSON."""
    events = bootstrap_data.get("events", [])
    for event in events:
        if event.get("is_current"):
            return int(event["id"])
    for event in events:
        if event.get("is_previous"):
            return int(event["id"])
    return 1


def parse_fpl_bootstrap(bootstrap_data):
    """Parse FPL bootstrap JSON into (players_df, dynamic_team_normaliser)."""
    teams_df = pd.DataFrame(bootstrap_data["teams"])
    team_mapping = dict(zip(teams_df["id"], teams_df["short_name"]))

    dynamic_team_normaliser = dict(TEAM_NORMALISER)
    for _, team_row in teams_df.iterrows():
        short_code = str(team_row["short_name"]).strip().upper()
        short_key = normalize_name(short_code)
        name_key = normalize_name(team_row.get("name", ""))
        if short_key:
            dynamic_team_normaliser[short_key] = short_code
        if name_key:
            dynamic_team_normaliser[name_key] = short_code

    players_df = pd.DataFrame(bootstrap_data["elements"])
    columns_to_keep = [
        "id",
        "web_name",
        "first_name",
        "second_name",
        "team",
        "element_type",
        "now_cost",
        "chance_of_playing_next_round",
    ]
    players_df = players_df[columns_to_keep].copy()
    players_df["now_cost_tenths"] = (
        pd.to_numeric(players_df["now_cost"], errors="coerce").fillna(0).astype(int)
    )
    players_df["now_cost"] = players_df["now_cost_tenths"] / 10.0
    players_df["chance_of_playing_next_round"] = pd.to_numeric(
        players_df["chance_of_playing_next_round"], errors="coerce"
    ).fillna(100)

    pos_mapping = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
    players_df["pos_norm"] = players_df["element_type"].map(pos_mapping)
    players_df["team_code"] = players_df["team"].map(team_mapping)
    players_df["full_name"] = (
        players_df["first_name"].astype(str) + " " + players_df["second_name"].astype(str)
    )
    return players_df, dynamic_team_normaliser


def fetch_model_sheet(csv_url=MODEL_SHEET_CSV_URL, timeout=REQUEST_TIMEOUT):
    """Fetch the external Future Importance CSV sheet."""
    response = requests.get(csv_url, headers=REQUEST_HEADERS, timeout=timeout)
    response.raise_for_status()
    df = pd.read_csv(io.StringIO(response.text))
    return df, "Google Sheet"


def fetch_gw_picks_data(team_id, gameweek, timeout=REQUEST_TIMEOUT):
    """Fetch public FPL squad picks, bank, value, and active chip for one gameweek."""
    url = f"https://fantasy.premierleague.com/api/entry/{int(team_id)}/event/{int(gameweek)}/picks/"
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=timeout)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    data = response.json()
    picks = [pick["element"] for pick in data.get("picks", [])]
    entry_history = data.get("entry_history") or {}
    bank_tenths = int(entry_history.get("bank", 0) or 0)
    value_tenths = int(entry_history.get("value", 0) or 0)
    raw_chip = data.get("active_chip")
    active_chip = str(raw_chip).strip().lower() if raw_chip else None
    return {
        "picks": picks,
        "bank": bank_tenths / 10.0,
        "bank_tenths": bank_tenths,
        "value": value_tenths / 10.0,
        "value_tenths": value_tenths,
        "active_chip": active_chip,
    }


def resolve_effective_team_data(fetch_gw_fn, gameweek, revert_free_hit=True):
    """Resolve effective squad data, reverting Free Hit weeks to the prior non-Free-Hit GW."""
    requested_gw = int(gameweek)
    data = fetch_gw_fn(requested_gw)
    if data is None:
        return None

    result = dict(data)
    result["requested_gw"] = requested_gw
    result["source_gw"] = requested_gw
    result["reverted_from_free_hit"] = False
    result["free_hit_gw"] = None

    chip = str(result.get("active_chip") or "").strip().lower()
    if not revert_free_hit or chip != "freehit":
        return result

    candidate_gw = requested_gw - 1
    while candidate_gw >= 1:
        prev_data = fetch_gw_fn(candidate_gw)
        if prev_data is None:
            break
        prev_chip = str(prev_data.get("active_chip") or "").strip().lower()
        if prev_chip != "freehit":
            reverted = dict(prev_data)
            reverted["requested_gw"] = requested_gw
            reverted["source_gw"] = candidate_gw
            reverted["reverted_from_free_hit"] = True
            reverted["free_hit_gw"] = requested_gw
            return reverted
        candidate_gw -= 1

    return result


def fetch_public_team_data(
    team_id, gameweek, timeout=REQUEST_TIMEOUT, revert_free_hit=True
):
    """Fetch public FPL squad picks and entry bank/value, reverting Free Hit weeks."""
    return resolve_effective_team_data(
        lambda gw: fetch_gw_picks_data(team_id, gw, timeout=timeout),
        gameweek,
        revert_free_hit=revert_free_hit,
    )


def fetch_entry_history(team_id, timeout=REQUEST_TIMEOUT):
    """Fetch public FPL entry history (per-GW transfers and chips) for a team ID."""
    url = f"https://fantasy.premierleague.com/api/entry/{int(team_id)}/history/"
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=timeout)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


def estimate_free_transfers(history_data, up_to_gw):
    """Estimate banked free transfers (1-5) entering the next GW using the 5-FT rollover rule."""
    if not history_data:
        return 1
    current = sorted(
        [
            e
            for e in history_data.get("current", [])
            if int(e.get("event", 0)) <= int(up_to_gw)
        ],
        key=lambda e: int(e["event"]),
    )
    if not current:
        return 1

    chip_by_event = {
        int(c["event"]): str(c.get("name", "")).lower()
        for c in history_data.get("chips", [])
        if "event" in c
    }

    # Initial GW squad setup grants 1 FT entering the following GW
    ft = 1
    for entry in current[1:]:
        ev = int(entry["event"])
        if chip_by_event.get(ev) in ("wildcard", "freehit"):
            ft = max(1, min(5, ft))
        else:
            used = int(entry.get("event_transfers", 0) or 0)
            ft = min(5, max(0, ft - used) + 1)

    return int(max(1, min(5, ft)))


def format_squad_table(merged_df, player_ids):
    """Return a display-ready DataFrame for a squad sorted by Future Importance."""
    squad_df = merged_df[merged_df["id"].isin(player_ids)]
    display_df = squad_df[
        ["Status", "web_name", "team_code", "now_cost", "Future Importance", "Value"]
    ].rename(
        columns={
            "web_name": "Player",
            "team_code": "Team",
            "now_cost": "Price (£m)",
        }
    )
    return display_df.sort_values(by="Future Importance", ascending=False).reset_index(
        drop=True
    )


def build_player_select_labels(fpl_df, current_squad_ids=None):
    """Build disambiguated dropdown labels sorted with current squad players first."""
    df = fpl_df.copy()
    squad_set = set(current_squad_ids or [])
    df["in_current"] = df["id"].isin(squad_set)

    base_labels = (
        df["web_name"].astype(str)
        + " ("
        + df["team_code"].astype(str)
        + " - "
        + df["pos_norm"].astype(str)
        + ")"
    )
    dup_mask = base_labels.duplicated(keep=False)
    df["select_label"] = base_labels.where(
        ~dup_mask,
        df["full_name"].astype(str)
        + " ("
        + df["team_code"].astype(str)
        + " - "
        + df["pos_norm"].astype(str)
        + ")",
    )

    sorted_df = df.sort_values(
        by=["in_current", "web_name"], ascending=[False, True]
    ).copy()
    label_to_id = dict(zip(sorted_df["select_label"], sorted_df["id"]))
    id_to_label = dict(zip(sorted_df["id"], sorted_df["select_label"]))
    all_labels = sorted_df["select_label"].tolist()
    return sorted_df, label_to_id, id_to_label, all_labels


def _is_truthy_sheet_flag(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    text = str(val).strip().lower()
    return text not in ("", "nan", "none", "false", "0", "no")


def _select_candidate(candidates, fpl_pos, allow_unknown_pos=True):
    """Pick the best matching sheet candidate, preferring exact position matches."""
    if not candidates:
        return None
    for cand in candidates:
        if cand["pos_norm"] == fpl_pos:
            return cand
    if allow_unknown_pos:
        for cand in candidates:
            if cand["pos_norm"] == "UNKNOWN":
                return cand
    return None


def merge_fpl_and_model_data(fpl_df, model_df, team_normaliser, captain_ids=None):
    """Merge FPL player data with the model CSV sheet and return (merged_df, unmatched_df)."""
    sheet_df = model_df.copy()
    sheet_df.columns = sheet_df.columns.str.strip()
    col_lower = {c.lower().strip(): c for c in sheet_df.columns}

    player_col = next(
        (col_lower[c] for c in col_lower if "player" in c), sheet_df.columns[0]
    )
    team_col = next(
        (col_lower[c] for c in col_lower if "team" in c or "club" in c), None
    )
    pos_col = next((col_lower[c] for c in col_lower if "pos" in c), None)
    fi_col = next(
        (col_lower[c] for c in col_lower if "importance" in c or "future" in c),
        sheet_df.columns[-1],
    )
    cap_col = next((col_lower[c] for c in col_lower if "captain" in c), None)

    cols_to_extract = [player_col, fi_col]
    rename_map = {player_col: "Player", fi_col: "Future Importance"}

    if team_col:
        cols_to_extract.append(team_col)
        rename_map[team_col] = "Team"
    if pos_col:
        cols_to_extract.append(pos_col)
        rename_map[pos_col] = "Position"
    if cap_col:
        cols_to_extract.append(cap_col)
        rename_map[cap_col] = "Captaincy_Option"

    cleaned = sheet_df[cols_to_extract].rename(columns=rename_map).copy()
    if "Team" not in cleaned.columns:
        cleaned["Team"] = "Unknown"
    if "Position" not in cleaned.columns:
        cleaned["Position"] = "UNKNOWN"

    cleaned["Player_norm"] = cleaned["Player"].apply(normalize_name)
    cleaned["team_norm"] = (
        cleaned["Team"]
        .apply(normalize_name)
        .map(team_normaliser)
        .fillna("UNKNOWN")
    )
    cleaned["pos_norm"] = (
        cleaned["Position"]
        .astype(str)
        .str.upper()
        .str.strip()
        .map(POS_NORMALISER)
        .fillna("UNKNOWN")
    )
    cleaned["Future Importance"] = pd.to_numeric(
        cleaned["Future Importance"], errors="coerce"
    )
    cleaned = cleaned[
        (cleaned["Player_norm"] != "") & cleaned["Future Importance"].notna()
    ].copy()
    cleaned = cleaned.reset_index(drop=True)

    has_cap_col = "Captaincy_Option" in cleaned.columns
    by_name_team = {}
    by_name_unknown_team = {}

    for idx, row in cleaned.iterrows():
        record = {
            "sheet_idx": idx,
            "fi": float(row["Future Importance"]),
            "pos_norm": row["pos_norm"],
            "is_captain": _is_truthy_sheet_flag(row["Captaincy_Option"])
            if has_cap_col
            else False,
        }
        p_norm = row["Player_norm"]
        t_norm = row["team_norm"]
        if t_norm != "UNKNOWN":
            by_name_team.setdefault((p_norm, t_norm), []).append(record)
        else:
            by_name_unknown_team.setdefault(p_norm, []).append(record)

    merged_df = fpl_df.copy()
    if "now_cost_tenths" not in merged_df.columns:
        merged_df["now_cost_tenths"] = (
            pd.to_numeric(merged_df["now_cost"], errors="coerce")
            .fillna(0)
            .mul(10)
            .round()
            .astype(int)
        )

    matched_sheet_indices = set()
    fi_values = []
    in_sheet_flags = []
    sheet_captain_flags = []

    for _, row in merged_df.iterrows():
        full_norm = normalize_name(row["full_name"])
        web_norm = normalize_name(row["web_name"])
        fpl_team = team_normaliser.get(
            normalize_name(row["team_code"]), str(row["team_code"]).upper()
        )
        fpl_pos = str(row["pos_norm"]).upper()

        match = None
        # 1. Exact team + full_name or web_name
        for name_key in (full_norm, web_norm):
            if not name_key:
                continue
            match = _select_candidate(
                by_name_team.get((name_key, fpl_team)), fpl_pos, allow_unknown_pos=True
            )
            if match is not None:
                break

        # 2. Team unknown in sheet: match full_name first, then web_name with collision guard
        if match is None and full_norm:
            match = _select_candidate(
                by_name_unknown_team.get(full_norm), fpl_pos, allow_unknown_pos=True
            )

        if match is None and web_norm:
            candidates = by_name_unknown_team.get(web_norm)
            cand = _select_candidate(candidates, fpl_pos, allow_unknown_pos=True)
            if cand is not None:
                # Guard against ambiguous surname-only matches when sheet lacks both team & position
                is_known_collision = (
                    cand["pos_norm"] == "UNKNOWN"
                    and (
                        (web_norm == "palmer" and fpl_team == "IPS")
                        or (web_norm == "martinez" and fpl_team == "MUN")
                    )
                )
                if not is_known_collision:
                    match = cand

        if match is not None:
            matched_sheet_indices.add(match["sheet_idx"])
            fi_values.append(match["fi"])
            in_sheet_flags.append(True)
            sheet_captain_flags.append(match["is_captain"])
        else:
            fi_values.append(10.0)
            in_sheet_flags.append(False)
            sheet_captain_flags.append(False)

    merged_df["Future Importance"] = fi_values
    merged_df["In_Sheet"] = in_sheet_flags
    merged_df["Sheet_Captain"] = sheet_captain_flags

    merged_df["Status"] = merged_df["chance_of_playing_next_round"].apply(
        lambda x: "✅" if x == 100 else ("❌" if x == 0 else "⚠️")
    )
    merged_df["Value"] = (
        merged_df["Future Importance"] / merged_df["now_cost"].replace(0, pd.NA)
    ).fillna(0.0).round(2)

    if captain_ids is not None:
        captain_set = set(captain_ids)
        merged_df["Captaincy_Boost"] = merged_df["id"].isin(captain_set).astype(int)
    else:
        merged_df["Captaincy_Boost"] = merged_df["Sheet_Captain"].astype(int)

    unmatched_rows = cleaned.loc[~cleaned.index.isin(matched_sheet_indices)].copy()
    display_cols = ["Player"]
    if team_col:
        display_cols.append("Team")
    if pos_col:
        display_cols.append("Position")
    display_cols.append("Future Importance")
    unmatched_df = unmatched_rows[display_cols].reset_index(drop=True)

    return merged_df, unmatched_df


def get_default_captain_ids(fpl_df, merged_preview_df=None):
    """Derive default captaincy boost player IDs from sheet flags or fallback names."""
    if merged_preview_df is not None and "Sheet_Captain" in merged_preview_df.columns:
        sheet_ids = merged_preview_df.loc[
            merged_preview_df["Sheet_Captain"], "id"
        ].tolist()
        if sheet_ids:
            return sheet_ids

    source_df = merged_preview_df if merged_preview_df is not None else fpl_df
    work_df = source_df.copy()
    work_df["_web_norm"] = work_df["web_name"].apply(normalize_name)

    selected_ids = []
    for name in FALLBACK_CAPTAIN_NAMES:
        target_norm = normalize_name(name)
        matches = work_df[work_df["_web_norm"] == target_norm]
        if matches.empty:
            continue
        non_gkp = matches[matches["element_type"] != 1]
        if not non_gkp.empty:
            matches = non_gkp
        if "Future Importance" in matches.columns and "In_Sheet" in matches.columns:
            matches = matches.sort_values(
                by=["In_Sheet", "Future Importance", "now_cost"],
                ascending=[False, False, False],
            )
        else:
            matches = matches.sort_values(by=["now_cost"], ascending=[False])
        selected_ids.append(int(matches.iloc[0]["id"]))

    return selected_ids
