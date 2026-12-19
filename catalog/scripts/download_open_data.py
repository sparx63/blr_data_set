#!/usr/bin/env python3
"""Download the open catalogue files that do not need a publisher login."""

from __future__ import annotations

import csv
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DOWNLOADS = ROOT / "downloads"
USER_AGENT = "ooty-biodiversity-catalogue/1.0"

NILGIRIS = {"lat_min": 11.10, "lat_max": 11.72, "lon_min": 76.20, "lon_max": 77.05}
SITES = [
    {"site": "Ooty_Shola", "lat": 11.4102, "lon": 76.6950},
    {"site": "Avalanche", "lat": 11.3000, "lon": 76.5833},
    {"site": "Mudumalai", "lat": 11.5623, "lon": 76.5345},
    {"site": "Pykara", "lat": 11.4540, "lon": 76.5980},
    {"site": "Coonoor", "lat": 11.3530, "lon": 76.7959},
    {"site": "Sigur", "lat": 11.5167, "lon": 76.7667},
]

CAMTRAP = {
    "CamTrapAsia_Captures_20231031.csv": "https://zenodo.org/records/10780971/files/CamTrapAsia_Captures_20231031.csv?download=1",
    "CamTrapAsia_Metadata_20231031.csv": "https://zenodo.org/records/10780971/files/CamTrapAsia_Metadata_20231031.csv?download=1",
    "CamTrapAsia_Traits_20231031.csv": "https://zenodo.org/records/10780971/files/CamTrapAsia_Traits_20231031.csv?download=1",
}


def fetch(url: str, dest: Path, timeout: int = 180) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response, dest.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    print(f"saved {dest.relative_to(ROOT)} ({dest.stat().st_size} bytes)")


def fetch_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def india_season(calendar_date: str) -> str:
    month = int(calendar_date[5:7])
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "summer"
    if month in (6, 7, 8, 9):
        return "southwest_monsoon"
    return "northeast_monsoon"


def download_camtrap() -> None:
    folder = DATA / "animals" / "camtrapasia"
    for name, url in CAMTRAP.items():
        fetch(url, folder / name)


def download_soib() -> None:
    folder = DATA / "birds" / "soib_2026"
    record = fetch_json("https://zenodo.org/api/records/23657926")
    for item in record["files"]:
        name = item["key"]
        if name.lower().endswith(".pdf"):
            print(f"skip large report {name}")
            continue
        fetch(item["links"]["self"], folder / name.replace(" ", "_"))


def download_dwca(url: str, folder: Path) -> None:
    archive = DOWNLOADS / f"{folder.name}.zip"
    fetch(url, archive)
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(folder)
    print(f"extracted {folder.relative_to(ROOT)}")


def sample_seasonwatch(archive: Path) -> None:
    folder = DATA / "plants_forests" / "seasonwatch"
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        for name in ("eml.xml", "meta.xml"):
            (folder / name).write_bytes(zipped.read(name))
        with zipped.open("occurrence.txt") as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", newline=""), delimiter="\t")
            fields = reader.fieldnames or []
            kept = []
            for row in reader:
                try:
                    lat = float(row["decimalLatitude"])
                    lon = float(row["decimalLongitude"])
                except (KeyError, TypeError, ValueError):
                    continue
                if (
                    NILGIRIS["lat_min"] <= lat <= NILGIRIS["lat_max"]
                    and NILGIRIS["lon_min"] <= lon <= NILGIRIS["lon_max"]
                ):
                    kept.append(row)
        ids = {row.get("id") for row in kept}
        with zipped.open("measurementorfacts.txt") as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", newline=""), delimiter="\t")
            measure_fields = reader.fieldnames or []
            measures = [row for row in reader if row.get("id") in ids]

    def write_tsv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    write_tsv(folder / "occurrence_nilgiris.tsv", fields, kept)
    write_tsv(folder / "measurementorfacts_nilgiris.tsv", measure_fields, measures)
    print(f"SeasonWatch Nilgiris sample: {len(kept)} occurrences, {len(measures)} measurements")


def download_seasonwatch() -> None:
    archive = DOWNLOADS / "seasonwatch.zip"
    fetch("https://cloud.gbif.org/asia/archive.do?r=seasonwatch-ncfindia", archive, timeout=300)
    sample_seasonwatch(archive)


def download_modis(start_date: str = "2023-01-01") -> None:
    dates = fetch_json(
        "https://modis.ornl.gov/rst/api/v1/MOD13Q1/dates?latitude=11.4102&longitude=76.6950"
    )["dates"]
    selected = [item for item in dates if item["calendar_date"] >= start_date]
    rows = []
    for site in SITES:
        for band in ("250m_16_days_NDVI", "250m_16_days_EVI"):
            for index in range(0, len(selected), 10):
                group = selected[index : index + 10]
                url = (
                    "https://modis.ornl.gov/rst/api/v1/MOD13Q1/subset"
                    f"?latitude={site['lat']}&longitude={site['lon']}"
                    f"&band={band}&startDate={group[0]['modis_date']}&endDate={group[-1]['modis_date']}"
                    "&kmAboveBelow=0&kmLeftRight=0"
                )
                payload = None
                for attempt in range(4):
                    try:
                        payload = fetch_json(url)
                        break
                    except Exception as error:  # noqa: BLE001 - retry publisher timeouts
                        print(f"retry {site['site']} {band} {group[0]['modis_date']}: {error}")
                        time.sleep(2 + attempt)
                if payload is None:
                    raise SystemExit(f"MODIS request failed: {url}")
                scale = float(payload.get("scale") or 0.0001)
                for item in payload.get("subset", []):
                    raw = item["data"][0] if item.get("data") else None
                    valid = raw is not None and -2000 <= raw <= 10000
                    rows.append(
                        {
                            "site": site["site"],
                            "latitude": site["lat"],
                            "longitude": site["lon"],
                            "product": "MOD13Q1",
                            "band": band,
                            "modis_date": item["modis_date"],
                            "calendar_date": item["calendar_date"],
                            "india_season": india_season(item["calendar_date"]),
                            "tile": item.get("tile"),
                            "raw_value": raw,
                            "scaled_value": round(raw * scale, 4) if valid else "",
                            "valid": valid,
                        }
                    )
                time.sleep(0.15)
        print(f"MODIS site complete: {site['site']}")
    out = DATA / "plants_forests" / "modis_nilgiris" / "modis_nilgiris_ndvi_evi.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {out.relative_to(ROOT)} ({len(rows)} rows)")


def main() -> None:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    download_camtrap()
    download_soib()
    download_dwca(
        "https://cloud.gbif.org/asia/archive.do?r=anam-mammals-2023-26",
        DATA / "animals" / "western_ghats_mammals",
    )
    download_dwca(
        "https://cloud.gbif.org/asia/archive.do?r=ncf-ncbs-frugivory-anamalais",
        DATA / "animals" / "anamalai_frugivory",
    )
    download_seasonwatch()
    download_modis()
    print("open downloads finished")
    print("Kerala Bird Atlas files need a Dryad login: https://doi.org/10.5061/dryad.zpc866t8g")


if __name__ == "__main__":
    main()
