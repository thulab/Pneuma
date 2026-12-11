#!/usr/bin/env python3
"""Select event-local W30/W50/W80/W100 flight IDs for direct TsFile experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_provider.pneuma_files import list_flights, qar_time_key_int
from data_provider.pneuma_tsfile import read_pneuma


DATASETS = ("320-PRV", "777-PRSOV")
WINDOWS = (30, 50, 80, 100)
TAIL_RE = re.compile(r"(?<![A-Z0-9])(B-[A-Z0-9]+)")
EVENT_RE = re.compile(r"(?:^|/)event(\d+)_", re.IGNORECASE)
DATETIME_RE = re.compile(
    r"(20\d{2})[-_](\d{2})[-_](\d{2})(?:[_-](\d{2})[-_](\d{2})[-_](\d{2}))?"
)


def basename(value: str) -> str:
    return os.path.basename(value.replace("\\", "/"))


def parse_datetime(value: str) -> datetime:
    match = DATETIME_RE.search(basename(value))
    if not match:
        raise ValueError(f"timestamp not found in {value!r}")
    parts = [int(part) if part is not None else 0 for part in match.groups()]
    return datetime(*parts)


def read_positive_manifest(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        return [
            row["source"]
            for row in rows
            if row.get("label") == "1" and row.get("status") == "OK"
        ]


def read_event_manifest(path: Path) -> dict[str, str]:
    """Read an explicit ``source,event_id`` mapping for 320-PRV positives."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        required = {"source", "event_id"}
        if not rows.fieldnames or not required.issubset(rows.fieldnames):
            raise ValueError(
                f"event manifest must contain {sorted(required)}; "
                f"got {rows.fieldnames}"
            )
        mapping: dict[str, str] = {}
        for row in rows:
            key = source_key(row["source"])
            event_id = row["event_id"].strip()
            if not key or not event_id:
                raise ValueError(f"empty source/event_id in {path}: {row}")
            if key in mapping and mapping[key] != event_id:
                raise ValueError(f"conflicting event ids for {key}")
            mapping[key] = event_id
    return mapping


def event_groups(
    dataset: str,
    sources: list[str],
    prv_event_by_source: dict[str, str] | None = None,
    allow_prv_gap_inference: bool = False,
) -> tuple[dict[str, list[str]], str, bool]:
    grouped: dict[str, list[tuple[int | datetime, str]]] = defaultdict(list)
    if prv_event_by_source is not None:
        for source in sources:
            key = source_key(source)
            if key not in prv_event_by_source:
                raise ValueError(f"{dataset}: missing event ID for {source}")
            if re.fullmatch(r"sample_\d+\.tsfile", basename(source)):
                order = qar_time_key_int(source)
            else:
                order = int(parse_datetime(source).strftime("%Y%m%d%H%M%S"))
            grouped[prv_event_by_source[key]].append((order, source))
        boundary_method = "explicit source-to-maintenance-event manifest"
        semantically_strict = True
    elif dataset == "777-PRSOV":
        for source in sources:
            match = EVENT_RE.search(source.replace("\\", "/"))
            if not match:
                raise ValueError(f"777-PRSOV source lacks event id: {source}. Supply --b777-event-manifest.")
            grouped[f"event{int(match.group(1)):02d}"].append((parse_datetime(source), source))
        boundary_method = "explicit eventNN in released positive filename"
        semantically_strict = True
    elif dataset == "320-PRV":
        if allow_prv_gap_inference:
            by_tail: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
            for source in sources:
                match = TAIL_RE.search(basename(source))
                if not match:
                    raise ValueError(f"320-PRV source lacks tail: {source}")
                by_tail[match.group(1)].append((parse_datetime(source), source))
            for tail, values in by_tail.items():
                values.sort()
                block = 1
                previous: datetime | None = None
                for when, source in values:
                    if previous is not None and (when - previous).total_seconds() > 30 * 86400:
                        block += 1
                    grouped[f"{tail}_gapblock{block:02d}"].append((when, source))
                    previous = when
            boundary_method = "30-day inter-flight gap inference (reproduction only)"
            semantically_strict = False
        else:
            raise ValueError(
                "320-PRV has no explicit event id. Supply "
                "--prv-event-manifest for a strict build, or explicitly "
                "use --allow-prv-gap-inference for non-strict reproduction."
            )
    else:
        raise ValueError(dataset)
    groups = {
        event: [source for _, source in sorted(values)]
        for event, values in sorted(grouped.items())
    }
    return groups, boundary_method, semantically_strict


def source_key(value: str) -> str:
    return basename(value).lower()


def digest_sources(sources: np.ndarray, labels: np.ndarray) -> str:
    sha = hashlib.sha256()
    for source, label in zip(sources.astype(str), labels.astype(int)):
        sha.update(str(label).encode("ascii"))
        sha.update(b"\t")
        sha.update(source.encode("utf-8"))
        sha.update(b"\n")
    return sha.hexdigest()


def build_dataset(
    dataset: str,
    raw_root: Path,
    stats_path: Path | None,
    output_root: Path,
    prv_event_by_source: dict[str, str] | None = None,
    allow_prv_gap_inference: bool = False,
) -> list[dict[str, object]]:
    raw_sources = (read_positive_manifest(stats_path) if stats_path else
                   [f.source for f in list_flights(raw_root, dataset) if f.label == 1])
    groups, boundary_method, semantically_strict = event_groups(
        dataset,
        raw_sources,
        prv_event_by_source=prv_event_by_source,
        allow_prv_gap_inference=allow_prv_gap_inference,
    )

    rank_by_key: dict[str, tuple[str, int, int]] = {}
    duplicate_keys: list[str] = []
    for event, values in groups.items():
        size = len(values)
        for position, source in enumerate(values):
            key = source_key(source)
            if key in rank_by_key:
                duplicate_keys.append(key)
            rank_by_key[key] = (event, size - position, size)
    if duplicate_keys:
        raise ValueError(f"duplicate raw positive source keys: {duplicate_keys[:5]}")

    cache = read_pneuma(raw_root, dataset)
    labels = cache["labels"].astype(np.int64, copy=False)
    sources = cache["sources"].astype(str)
    positive = np.flatnonzero(labels == 1)

    event_ids = np.full(labels.shape[0], "", dtype="U64")
    ranks = np.full(labels.shape[0], -1, dtype=np.int64)
    raw_event_sizes = np.zeros(labels.shape[0], dtype=np.int64)
    missing: list[str] = []
    for index in positive:
        item = rank_by_key.get(source_key(sources[index]))
        if item is None:
            missing.append(sources[index])
            continue
        event_ids[index], ranks[index], raw_event_sizes[index] = item
    if missing:
        raise ValueError(
            f"{dataset}: {len(missing)} compact positives absent from raw manifest; "
            f"examples={missing[:5]}"
        )

    rows: list[dict[str, object]] = []
    original_digest = digest_sources(sources, labels)
    for window in WINDOWS:
        keep = (labels == 0) | ((labels == 1) & (ranks <= window))
        indices = np.flatnonzero(keep)
        destination = output_root / f"W{window}" / dataset
        destination.mkdir(parents=True, exist_ok=True)
        selection = destination / "flights.csv"
        with selection.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["source", "label", "time_key", "event_id", "rank", "raw_event_size"])
            for i in indices:
                writer.writerow([sources[i], labels[i], cache["time_keys"][i], event_ids[i], ranks[i], raw_event_sizes[i]])
        kept_labels = labels[indices]
        row = {
            "dataset": dataset,
            "window": window,
            "samples": int(kept_labels.size),
            "normal": int((kept_labels == 0).sum()),
            "positive": int((kept_labels == 1).sum()),
            "events": len(groups),
            "short_events": int(sum(len(values) < window for values in groups.values())),
            "min_raw_event_size": int(min(map(len, groups.values()))),
            "max_raw_event_size": int(max(map(len, groups.values()))),
            "event_boundary_method": boundary_method,
            "semantically_strict_event_boundary": semantically_strict,
            "source_label_sha256": digest_sources(sources[indices], kept_labels),
            "w100_matches_original_source_order": bool(
                window != 100 or digest_sources(sources[indices], kept_labels) == original_digest
            ),
            "selection": str(selection),
        }
        rows.append(row)
        (destination / "window_metadata.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--raw-stats-root", type=Path, help="Optional archived positive-flight manifest for exact historical ranking")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--b777-event-manifest", type=Path, help="CSV mapping anonymized B777 flight IDs to maintenance events")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--prv-event-manifest",
        type=Path,
        help="CSV with source,event_id columns from the maintenance-event table",
    )
    parser.add_argument(
        "--allow-prv-gap-inference",
        action="store_true",
        help="Reproduce the old 30-day grouping; generated 320-PRV metadata is non-strict",
    )
    args = parser.parse_args()

    prv_event_by_source = (
        read_event_manifest(args.prv_event_manifest)
        if args.prv_event_manifest else None
    )

    all_rows: list[dict[str, object]] = []
    for dataset in args.datasets:
        all_rows.extend(build_dataset(
            dataset,
            args.raw_root,
            args.raw_stats_root / dataset / "tsfile_conversion_stats.tsv" if args.raw_stats_root else None,
            args.output_root,
            prv_event_by_source=(prv_event_by_source if dataset == "320-PRV" else
                                 read_event_manifest(args.b777_event_manifest) if args.b777_event_manifest else None),
            allow_prv_gap_inference=args.allow_prv_gap_inference,
        ))
    args.output_root.mkdir(parents=True, exist_ok=True)
    fields = list(all_rows[0])
    with (args.output_root / "window_selection_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    main()
