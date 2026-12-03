import gzip
import json
import pathlib
import sys
from datetime import datetime, timezone

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from scripts.archive_snapshot import (
    compute_sha256,
    count_csv_data_rows,
    load_manifest,
    normalize_csv_text,
    select_target_event,
    should_write_snapshot,
    write_snapshot,
)


def test_normalize_csv_and_sha256_cross_platform():
    lf_csv = "Player,Position,Future Importance\nHaaland,FWD,100\nSaka,MID,82\n"
    crlf_csv = "Player,Position,Future Importance\r\nHaaland,FWD,100\r\nSaka,MID,82\r\n\r\n"

    assert normalize_csv_text(lf_csv) == normalize_csv_text(crlf_csv)
    assert compute_sha256(normalize_csv_text(lf_csv)) == compute_sha256(
        normalize_csv_text(crlf_csv)
    )
    assert count_csv_data_rows(crlf_csv) == 2


def test_select_target_event_branches():
    events = [
        {
            "id": 13,
            "name": "Gameweek 13",
            "deadline_time": "2026-12-01T18:30:00Z",
            "is_current": True,
            "is_next": False,
            "finished": False,
        },
        {
            "id": 14,
            "name": "Gameweek 14",
            "deadline_time": "2026-12-05T11:00:00Z",
            "is_current": False,
            "is_next": True,
            "finished": False,
        },
    ]

    # Within 18h post-GW13 deadline and GW13 not archived -> safety-net captures GW13
    just_after_gw13 = datetime(2026, 12, 2, 2, 0, tzinfo=timezone.utc)
    picked = select_target_event(events, existing_gws=[], now_utc=just_after_gw13)
    assert picked["id"] == 13

    # If GW13 is already archived -> picks upcoming GW14 (is_next)
    picked_next = select_target_event(
        events, existing_gws=["13"], now_utc=just_after_gw13
    )
    assert picked_next["id"] == 14

    # Well past 18h grace window -> picks upcoming GW14 even if GW13 wasn't archived
    later = datetime(2026, 12, 3, 23, 0, tzinfo=timezone.utc)
    picked_later = select_target_event(events, existing_gws=[], now_utc=later)
    assert picked_later["id"] == 14

    # GW38 end-of-season (no is_next) -> falls back to is_current
    gw38_only = [
        {
            "id": 38,
            "name": "Gameweek 38",
            "deadline_time": "2027-05-23T13:30:00Z",
            "is_current": True,
            "is_next": False,
            "finished": False,
        }
    ]
    assert (
        select_target_event(gw38_only, existing_gws=["38"], now_utc=later)["id"] == 38
    )


def test_should_write_snapshot_decision_rules():
    ev14 = {
        "id": 14,
        "name": "Gameweek 14",
        "deadline_time": "2026-12-05T11:00:00Z",
    }
    prev_sha = "aaa111"
    new_sha = "bbb222"

    manifest_with_gw13 = {
        "snapshots": {
            "13": {"sheet_sha256": prev_sha, "sheet_changed_from_prev": True}
        }
    }

    # >30h before deadline and sheet unchanged -> skip
    early_now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)  # 47h before GW14
    write, reason, changed = should_write_snapshot(
        ev14, prev_sha, manifest_with_gw13, early_now
    )
    assert write is False
    assert "waiting_for_sheet_or_deadline" in reason
    assert changed is False

    # >30h before deadline, but sheet updated -> save immediately
    write, reason, changed = should_write_snapshot(
        ev14, new_sha, manifest_with_gw13, early_now
    )
    assert write is True
    assert reason == "new_gw_sheet_updated"
    assert changed is True

    # Within 30h pre-deadline window even with unchanged sheet -> save
    window_now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)  # 23h before GW14
    write, reason, changed = should_write_snapshot(
        ev14, prev_sha, manifest_with_gw13, window_now
    )
    assert write is True
    assert reason == "new_gw_deadline_window"
    assert changed is False

    # Existing GW14 pre-deadline snapshot gets upgraded if user refreshes sheet before deadline
    manifest_with_gw14_stale = {
        "snapshots": {
            "13": {"sheet_sha256": prev_sha, "sheet_changed_from_prev": True},
            "14": {"sheet_sha256": prev_sha, "sheet_changed_from_prev": False},
        }
    }
    write, reason, changed = should_write_snapshot(
        ev14, new_sha, manifest_with_gw14_stale, window_now
    )
    assert write is True
    assert reason == "pre_deadline_sheet_refreshed"
    assert changed is True

    # After deadline passes, existing GW14 snapshot is locked unless --force
    after_deadline = datetime(2026, 12, 5, 11, 5, tzinfo=timezone.utc)
    write, reason, _ = should_write_snapshot(
        ev14, new_sha, manifest_with_gw14_stale, after_deadline
    )
    assert write is False
    assert reason == "already_up_to_date"


def test_write_snapshot_creates_gzip_and_manifest(tmp_path):
    ev14 = {
        "id": 14,
        "name": "Gameweek 14",
        "deadline_time": "2026-12-05T11:00:00Z",
    }
    bootstrap = {"events": [ev14], "elements": [{"id": 1, "web_name": "Haaland"}]}
    fixtures = [{"id": 101, "event": 14, "team_h": 1, "team_a": 2}]
    csv_text = "Player,Position,Future Importance\r\nHaaland,FWD,100\r\n"
    now_utc = datetime(2026, 12, 3, 23, 50, tzinfo=timezone.utc)

    meta = write_snapshot(
        archive_dir=tmp_path,
        target_event=ev14,
        bootstrap_data=bootstrap,
        fixtures_data=fixtures,
        sheet_csv_text=csv_text,
        now_utc=now_utc,
        reason="new_gw_sheet_updated",
        sheet_changed_from_prev=True,
    )

    gw_dir = tmp_path / "gw14"
    assert (gw_dir / "bootstrap_static.json.gz").exists()
    assert (gw_dir / "fixtures.json.gz").exists()
    assert (gw_dir / "sheet.csv").exists()
    assert (gw_dir / "metadata.json").exists()
    assert (tmp_path / "manifest.json").exists()

    with gzip.open(gw_dir / "bootstrap_static.json.gz", "rt", encoding="utf-8") as f:
        loaded_bootstrap = json.load(f)
    assert loaded_bootstrap["elements"][0]["web_name"] == "Haaland"

    with gzip.open(gw_dir / "fixtures.json.gz", "rt", encoding="utf-8") as f:
        loaded_fixtures = json.load(f)
    assert loaded_fixtures[0]["id"] == 101

    manifest = load_manifest(tmp_path)
    assert "14" in manifest["snapshots"]
    assert manifest["snapshots"]["14"]["sheet_row_count"] == 1
    assert manifest["snapshots"]["14"]["is_pre_deadline"] is True
    assert meta["gw"] == 14
