#!/usr/bin/env python3
"""Build a leakage-safe subject map from real patient metadata.

This generator is intentionally strict: it refuses to invent subject IDs.
A valid subject map must contain multiple videos per patient, and those
videos must share the same subject_id across all recordings of that person.

Usage:
    python generate_subject_map.py

Expected behavior:
- If a real patient/subject column is found in metadata, it will generate
  subject_map.csv and validate that repeated patient groups exist.
- If no real patient metadata is available, it exits with a clear error.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT.parent.parent

VIDEO_NAME_KEYS = {"video_name", "sample_name", "filename", "file_name", "video", "clip_name", "recording_name"}
SUBJECT_ID_KEYS = {
    "subject_id", "subjectid", "patient_id", "patientid", "participant_id",
    "participantid", "person_id", "personid", "subject", "patient", "participant",
    "person", "case_id", "caseid", "subjectid", "patientid"
}


def normalize_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def iter_candidate_files(root: Path) -> Iterable[Path]:
    for candidate in sorted(root.rglob("*")):
        if not candidate.is_file():
            continue
        if candidate.suffix.lower() not in {".csv", ".tsv", ".txt", ".xlsx", ".json"}:
            continue
        yield candidate


def parse_video_name_from_path(value: str) -> str:
    if not value:
        return ""
    value = value.strip().strip('"').strip("'")
    value = value.replace('\\', '/')
    name = os.path.basename(value)
    name = os.path.splitext(name)[0]
    return name


def read_csv_map(path: Path) -> Optional[Dict[str, str]]:
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return None

            normalized = {normalize_key(k): k for k in reader.fieldnames}
            video_key = None
            for key in VIDEO_NAME_KEYS:
                if key in normalized:
                    video_key = normalized[key]
                    break
            if video_key is None:
                for key in normalized:
                    if "video" in key or "sample" in key or "filename" in key:
                        video_key = normalized[key]
                        break
            if video_key is None:
                return None

            subject_key = None
            for key in SUBJECT_ID_KEYS:
                if key in normalized:
                    subject_key = normalized[key]
                    break
            if subject_key is None:
                return None

            mapping: Dict[str, str] = {}
            for row in reader:
                video = parse_video_name_from_path(str(row.get(video_key, "") or "").strip())
                sid = str(row.get(subject_key, "") or "").strip()
                if video and sid:
                    mapping[video] = sid
            return mapping if mapping else None
    except Exception:
        return None


def scan_for_real_subject_map() -> Optional[Dict[str, str]]:
    candidates = list(iter_candidate_files(DATASET_ROOT))
    found = []
    for path in candidates:
        mapping = read_csv_map(path)
        if mapping:
            found.append((path, mapping))

    if not found:
        return None

    # Prefer the map with repeated subjects, not the one with all unique IDs.
    picked = None
    for path, mapping in found:
        subject_ids = list(mapping.values())
        if len(set(subject_ids)) < len(subject_ids):
            picked = mapping
            print(f"Found candidate subject map in: {path}")
            break
    if picked is None:
        return None
    return picked


def validate_subject_map(mapping: Dict[str, str], output_path: Path) -> None:
    n_samples = len(mapping)
    n_subjects = len(set(mapping.values()))
    if n_samples == 0:
        raise ValueError("Subject map is empty.")
    if n_subjects == n_samples:
        raise ValueError(
            "The detected subject map has one unique subject per sample. "
            "This is not a valid patient-level grouping for leakage-safe CV."
        )
    if n_subjects < 2:
        raise ValueError("At least two subject groups are required for grouped CV.")

    # Ensure every subject has at least one sample.
    counts = {}
    for sid in mapping.values():
        counts[sid] = counts.get(sid, 0) + 1
    if min(counts.values()) < 1:
        raise ValueError("At least one subject group is empty.")

    print(f"Valid patient-level map detected: {n_samples} samples, {n_subjects} unique subjects")
    print(f"Writing to: {output_path}")

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video_name", "subject_id"])
        for video_name, subject_id in sorted(mapping.items()):
            writer.writerow([video_name, subject_id])


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a subject map from real patient metadata.")
    parser.add_argument("--root", type=Path, default=DATASET_ROOT, help="Root folder to scan for metadata CSVs.")
    parser.add_argument("--output", type=Path, default=ROOT / "subject_map.csv", help="Output path for the generated map.")
    args = parser.parse_args()

    print("Scanning for patient/subject metadata...")
    mapping = scan_for_real_subject_map() if args.root.exists() else None

    if mapping is None:
        raise SystemExit(
            "No valid patient/subject metadata was found in the dataset. "
            "A leakage-safe CV map requires real subject IDs. "
            "The current dataset only contains video filenames, not patient IDs. "
            "Please add a CSV with columns like: video_name,subject_id"
        )

    validate_subject_map(mapping, args.output)


if __name__ == "__main__":
    main()
