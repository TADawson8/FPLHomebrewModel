import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"
MODEL_SHEET_CSV_URL = (
    "https://docs.google.com/spreadsheets/d/e/"
    "2PACX-1vQW_3C7uC0pY0_CPCGcqWiOKq7t2esNSmmejclfaE5dTgAfxLsec_dnJ-m40qJk7TWxjSRcN7KMivZm"
    "/pub?output=csv"
)
REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0"}
REQUEST_TIMEOUT = 20
PRE_DEADLINE_WINDOW_HOURS = 30.0
POST_DEADLINE_GRACE_HOURS = 18.0


def parse_iso_utc(ts_str):
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    dt = datetime.fromisoformat(str(ts_str).strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def normalize_csv_text(csv_text):
    """Normalize CSV line endings to LF so hashes match across OS platforms."""
    normalized = str(csv_text).replace("\r\n", "\n").replace("\r", "\n").rstrip()
    return (normalized + "\n") if normalized else ""


def compute_sha256(text):
    """Return the hex SHA-256 digest of normalized text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def count_csv_data_rows(csv_text):
    """Count non-empty data rows in a CSV string (excluding the header)."""
    norm = normalize_csv_text(csv_text)
    if not norm:
        return 0
    reader = csv.reader(io.StringIO(norm))
    header = next(reader, None)
    if header is None:
        return 0
    return sum(1 for row in reader if any(cell.strip() for cell in row))


def load_manifest(archive_dir):
    """Load archive/manifest.json if present, otherwise return an empty manifest."""
    manifest_path = Path(archive_dir) / "manifest.json"
    if not manifest_path.exists():
        return {"snapshots": {}}
    with manifest_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "snapshots" not in data or not isinstance(data["snapshots"], dict):
        data["snapshots"] = {}
    return data


def select_target_event(events, existing_gws, now_utc, forced_gw=None):
    """Select the target gameweek event to archive based on FPL status and deadlines."""
    if not events:
        raise ValueError("No events present in FPL bootstrap data.")

    if forced_gw is not None:
        for ev in events:
            if int(ev["id"]) == int(forced_gw):
                return ev
        raise ValueError(f"Gameweek {forced_gw} not found in FPL events.")

    existing_set = {int(gw) for gw in existing_gws}
    curr_ev = next((e for e in events if e.get("is_current")), None)
    next_ev = next((e for e in events if e.get("is_next")), None)

    # Safety net right after a deadline if the pre-deadline run was missed
    if (
        curr_ev is not None
        and not curr_ev.get("finished")
        and int(curr_ev["id"]) not in existing_set
        and curr_ev.get("deadline_time")
    ):
        curr_deadline = parse_iso_utc(curr_ev["deadline_time"])
        hours_since_curr = (now_utc - curr_deadline).total_seconds() / 3600.0
        if 0.0 <= hours_since_curr <= POST_DEADLINE_GRACE_HOURS:
            return curr_ev

    if next_ev is not None:
        return next_ev
    if curr_ev is not None:
        return curr_ev

    unfinished = [e for e in events if not e.get("finished")]
    return unfinished[0] if unfinished else events[-1]


def should_write_snapshot(
    target_event, sheet_sha256, manifest, now_utc, force=False
):
    """Decide whether to write/update the target GW snapshot and explain why."""
    target_gw = int(target_event["id"])
    gw_key = str(target_gw)
    snapshots = manifest.get("snapshots", {})

    prior_gws = sorted(int(k) for k in snapshots if int(k) < target_gw)
    prev_sha = (
        snapshots[str(prior_gws[-1])].get("sheet_sha256") if prior_gws else None
    )
    sheet_changed_from_prev = (prev_sha is None) or (sheet_sha256 != prev_sha)

    deadline_str = target_event.get("deadline_time")
    deadline_utc = parse_iso_utc(deadline_str) if deadline_str else None
    hours_until_deadline = (
        (deadline_utc - now_utc).total_seconds() / 3600.0 if deadline_utc else 0.0
    )

    if force:
        return True, "forced", sheet_changed_from_prev

    if gw_key not in snapshots:
        if sheet_changed_from_prev:
            return True, "new_gw_sheet_updated", True
        if hours_until_deadline <= PRE_DEADLINE_WINDOW_HOURS:
            return True, "new_gw_deadline_window", False
        return (
            False,
            f"waiting_for_sheet_or_deadline ({hours_until_deadline:.1f}h to deadline)",
            False,
        )

    existing = snapshots[gw_key]
    if sheet_sha256 != existing.get("sheet_sha256") and (
        deadline_utc is None or now_utc < deadline_utc
    ):
        return True, "pre_deadline_sheet_refreshed", sheet_changed_from_prev

    return False, "already_up_to_date", bool(existing.get("sheet_changed_from_prev", False))


def write_snapshot(
    archive_dir,
    target_event,
    bootstrap_data,
    fixtures_data,
    sheet_csv_text,
    now_utc,
    reason,
    sheet_changed_from_prev,
):
    """Write compressed FPL API payloads, Google Sheet CSV, metadata, and manifest."""
    archive_path = Path(archive_dir)
    gw_id = int(target_event["id"])
    gw_folder_name = f"gw{gw_id:02d}"
    gw_dir = archive_path / gw_folder_name
    gw_dir.mkdir(parents=True, exist_ok=True)

    norm_csv = normalize_csv_text(sheet_csv_text)
    sheet_sha256 = compute_sha256(norm_csv)
    sheet_row_count = count_csv_data_rows(norm_csv)

    deadline_str = target_event.get("deadline_time")
    deadline_utc = parse_iso_utc(deadline_str) if deadline_str else None
    is_pre_deadline = bool(deadline_utc is not None and now_utc < deadline_utc)

    with gzip.open(
        gw_dir / "bootstrap_static.json.gz", "wt", encoding="utf-8", compresslevel=9
    ) as f:
        json.dump(bootstrap_data, f, separators=(",", ":"))

    with gzip.open(
        gw_dir / "fixtures.json.gz", "wt", encoding="utf-8", compresslevel=9
    ) as f:
        json.dump(fixtures_data, f, separators=(",", ":"))

    with (gw_dir / "sheet.csv").open("w", encoding="utf-8", newline="\n") as f:
        f.write(norm_csv)

    metadata = {
        "gw": gw_id,
        "event_name": target_event.get("name", f"Gameweek {gw_id}"),
        "deadline_time": deadline_str,
        "captured_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_pre_deadline": is_pre_deadline,
        "trigger_reason": reason,
        "sheet_sha256": sheet_sha256,
        "sheet_row_count": sheet_row_count,
        "sheet_changed_from_prev": bool(sheet_changed_from_prev),
        "fpl_element_count": len(bootstrap_data.get("elements", [])),
        "fixture_count": len(fixtures_data),
    }

    with (gw_dir / "metadata.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")

    manifest = load_manifest(archive_path)
    snapshots = manifest.get("snapshots", {})
    snapshots[str(gw_id)] = {
        "path": gw_folder_name,
        **metadata,
    }
    ordered_snapshots = {
        str(k): snapshots[str(k)] for k in sorted(int(key) for key in snapshots)
    }
    manifest["snapshots"] = ordered_snapshots
    manifest["updated_at_utc"] = metadata["captured_at_utc"]

    with (archive_path / "manifest.json").open(
        "w", encoding="utf-8", newline="\n"
    ) as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    return metadata


def _fetch_with_retry(url, attempts=2):
    """Fetch a URL with a single retry on transient request failures."""
    last_exc = None
    for attempt in range(attempts):
        try:
            response = requests.get(
                url, headers=REQUEST_HEADERS, timeout=REQUEST_TIMEOUT
            )
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < attempts - 1:
                time.sleep(2)
    raise last_exc


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Archive weekly FPL API + Google Sheet snapshots."
    )
    default_archive = Path(__file__).resolve().parent.parent / "archive"
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=default_archive,
        help="Destination archive directory (default: <repo_root>/archive).",
    )
    parser.add_argument(
        "--gw",
        type=int,
        default=None,
        help="Optional explicit gameweek number to archive.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force writing the snapshot even if already up to date.",
    )
    args = parser.parse_args(argv)

    now_utc = datetime.now(timezone.utc)
    manifest = load_manifest(args.archive_dir)
    existing_gws = list(manifest.get("snapshots", {}).keys())

    bootstrap_data = _fetch_with_retry(FPL_BOOTSTRAP_URL).json()
    fixtures_data = _fetch_with_retry(FPL_FIXTURES_URL).json()
    sheet_csv_text = _fetch_with_retry(MODEL_SHEET_CSV_URL).text

    norm_csv = normalize_csv_text(sheet_csv_text)
    sheet_sha256 = compute_sha256(norm_csv)

    target_event = select_target_event(
        bootstrap_data.get("events", []),
        existing_gws=existing_gws,
        now_utc=now_utc,
        forced_gw=args.gw,
    )
    should_write, reason, sheet_changed = should_write_snapshot(
        target_event,
        sheet_sha256=sheet_sha256,
        manifest=manifest,
        now_utc=now_utc,
        force=args.force,
    )

    gw_id = int(target_event["id"])
    if not should_write:
        print(f"GW{gw_id:02d} skipped: {reason}")
        return 0

    meta = write_snapshot(
        archive_dir=args.archive_dir,
        target_event=target_event,
        bootstrap_data=bootstrap_data,
        fixtures_data=fixtures_data,
        sheet_csv_text=norm_csv,
        now_utc=now_utc,
        reason=reason,
        sheet_changed_from_prev=sheet_changed,
    )
    print(
        f"Archived GW{gw_id:02d} ({meta['trigger_reason']}) | "
        f"elements={meta['fpl_element_count']} | fixtures={meta['fixture_count']} | "
        f"sheet_rows={meta['sheet_row_count']} | sheet_changed={meta['sheet_changed_from_prev']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
