"""Fetch EGFR (CHEMBL203), hERG (CHEMBL240), and approved drugs from ChEMBL."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any

from polite_http import http_client

BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"
UNIT_CONVERSION_TO_NM = {
    "nm": 1.0,
    "um": 1e3,
    "µm": 1e3,
    "mm": 1e6,
    "m": 1e9,
    "pm": 1e-3,
    "fm": 1e-6,
}


def _normalize_activity(record: dict[str, Any]) -> dict[str, Any]:
    units = (record.get("standard_units") or "").strip().lower()
    value = record.get("standard_value")
    if value is None or units not in UNIT_CONVERSION_TO_NM:
        record["normalized_value_nM"] = None
        return record
    try:
        record["normalized_value_nM"] = float(value) * UNIT_CONVERSION_TO_NM[units]
    except (TypeError, ValueError):
        record["normalized_value_nM"] = None
    return record


def _fetch_page_via_script(
    chembl_script: Path,
    subcommand: str,
    filters: list[str],
    limit: int,
    offset: int,
    output_path: Path,
    normalize: bool,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(chembl_script),
        subcommand,
        "--limit",
        str(limit),
        "--offset",
        str(offset),
        "--output",
        str(output_path),
    ]
    if filters:
        cmd.append("--filter")
        cmd.extend(filters)
    if normalize:
        cmd.append("--normalize")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"chembl_api.py failed (exit {proc.returncode}): {proc.stderr or proc.stdout}"
        )

    with open(output_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and data.get("status") == "error":
        raise RuntimeError(f"ChEMBL API error: {data}")
    return data


def _fetch_page_via_client(
    client: http_client.HttpClient,
    subcommand: str,
    filters: list[str],
    limit: int,
    offset: int,
    output_path: Path,
    normalize: bool,
) -> dict[str, Any]:
    params: dict[str, Any] = {"limit": limit, "offset": offset}
    for filt in filters:
        key, val = filt.split("=", 1)
        params[key] = val
    url = f"{BASE_URL}/{subcommand}.json?{urllib.parse.urlencode(params)}"
    data = client.fetch_json(url)
    if normalize and isinstance(data, dict) and "activities" in data:
        data["activities"] = [_normalize_activity(r) for r in data["activities"]]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


def fetch_all_pages(
    subcommand: str,
    list_key: str,
    filters: list[str],
    out_json: Path,
    temp_dir: Path,
    chembl_script: Path | None = None,
    page_size: int = 1000,
    max_records: int | None = None,
    normalize: bool = False,
) -> list[dict[str, Any]]:
    """Paginate through a ChEMBL endpoint and cache combined records."""
    if out_json.exists():
        with open(out_json, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if isinstance(cached, list) and len(cached) > 0:
            print(f"[cache] Loaded {len(cached)} records from {out_json}")
            return cached

    temp_dir.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    client = http_client.HttpClient(BASE_URL, qps=5.0) if chembl_script is None else None

    all_records: list[dict[str, Any]] = []
    offset = 0
    total_count: int | None = None

    while True:
        page_file = temp_dir / f"{out_json.stem}_offset_{offset}.json"
        if chembl_script is not None:
            data = _fetch_page_via_script(
                chembl_script, subcommand, filters, page_size, offset, page_file, normalize
            )
        else:
            assert client is not None
            data = _fetch_page_via_client(
                client, subcommand, filters, page_size, offset, page_file, normalize
            )

        records = data.get(list_key, [])
        page_meta = data.get("page_meta", {})
        if total_count is None:
            total_count = page_meta.get("total_count")
            print(f"[{out_json.stem}] Total available on ChEMBL: {total_count}")

        if not records:
            break

        all_records.extend(records)
        print(f"[{out_json.stem}] Fetched {len(all_records)} / {total_count or '?'} records")

        if max_records is not None and len(all_records) >= max_records:
            all_records = all_records[:max_records]
            break
        if page_meta.get("next") is None:
            break
        offset += page_size

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_records, f)
    print(f"[saved] {len(all_records)} records -> {out_json}")
    return all_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch EGFR, hERG, and approved drugs from ChEMBL.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--chembl-script",
        type=Path,
        default=Path(os.environ["CHEMBL_API_SCRIPT"]) if "CHEMBL_API_SCRIPT" in os.environ else None,
        help="Optional path to external chembl_api.py utility.",
    )
    parser.add_argument("--max-egfr", type=int, default=None)
    parser.add_argument("--max-herg", type=int, default=None)
    parser.add_argument("--max-drugs", type=int, default=None)
    args = parser.parse_args()

    chembl_script = args.chembl_script if (args.chembl_script and args.chembl_script.exists()) else None
    tmp_dir = args.data_dir / "_pages"

    fetch_all_pages(
        subcommand="activity",
        list_key="activities",
        filters=["target_chembl_id=CHEMBL203", "standard_type=IC50"],
        out_json=args.data_dir / "egfr_chembl203_ic50.json",
        temp_dir=tmp_dir,
        chembl_script=chembl_script,
        max_records=args.max_egfr,
        normalize=True,
    )

    fetch_all_pages(
        subcommand="activity",
        list_key="activities",
        filters=["target_chembl_id=CHEMBL240", "standard_type=IC50"],
        out_json=args.data_dir / "herg_chembl240_ic50.json",
        temp_dir=tmp_dir,
        chembl_script=chembl_script,
        max_records=args.max_herg,
        normalize=True,
    )

    fetch_all_pages(
        subcommand="molecule",
        list_key="molecules",
        filters=["max_phase=4"],
        out_json=args.data_dir / "approved_drugs_maxphase4.json",
        temp_dir=tmp_dir,
        chembl_script=chembl_script,
        max_records=args.max_drugs,
        normalize=False,
    )


if __name__ == "__main__":
    main()
