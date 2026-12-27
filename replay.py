# Copyright (c) 2026 Hieu Phuoc Truong
# SPDX-License-Identifier: MIT
# See LICENSE-MIT for the applicable notice.

"""Offline verification of the TinyMind v1.2 aggregate evidence package."""

import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
from math import isclose, isfinite
from pathlib import Path
import re
import stat
import sys


ROOT = Path(__file__).resolve().parent
IDS = ("EXP021A", "EXP021B", "EXP021C", "EXP022A", "EXP023A", "EXP024A",
       "EXP025A", "EXP026A", "EXP027A", "EXP028A")
FILES = frozenset(("README.md", "METHODS.md", "INPUTS.md", "CITATION.cff", "LICENSING.md",
                   "environment.json", "evidence.json", "point-inputs.json", "coverage.csv",
                   "replay.py", "test_replay.py", "LICENSE-MIT"))
COUNTS = (5, 1, 1, 1, 1, 20, 12, 16, 12, 4)
PRIMARY = dict(zip(IDS, ("D800", "primary", "primary", "primary", "primary",
                         "direct_gap", "B-A", "B-A", "C-A", "B-A"), strict=True))
GATES = {"EXP021A": ("S800", "Self", "Shuffle", "Student-only"),
         "EXP025A": ("B-C", "B-D"), "EXP027A": ("C-B", "C-D")}
MARGINS = (1, 0, 0, 1, 0, 2, 1, 0.5, 1, 0.5)
QUERY_COUNTS = ((15000, 5000), (5000, 5000), (5000, 5000), (480000, 480000),
                (5000, 160000), *((480000, 480000),) * 5)
FIELDS = ("study", "documented_outcome", "primary_point_recomputed",
          "archived_gates_checked", "archived_intervals", "percentile_recalculated_intervals",
          "regenerated_intervals", "archived_precision_proxies", "regenerated_precision_proxies",
          "full_decision_replay", "full_inference_reproduction")
TOLERANCE_PP = 1e-12


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def git_metadata(path):
    """Recognize a normal checkout's root metadata without following links."""
    try:
        return (
            stat.S_ISDIR(path.lstat().st_mode)
            and stat.S_ISREG((path / "HEAD").lstat().st_mode)
            and all(stat.S_ISDIR((path / name).lstat().st_mode) for name in ("objects", "refs"))
        )
    except FileNotFoundError:
        return False


def integrity(root):
    entries = []
    for path in root.iterdir():
        if path.name == ".git":
            check(git_metadata(path), "invalid root Git metadata")
            continue
        check(stat.S_ISREG(path.lstat().st_mode), "unexpected directory or symlink")
        entries.append(path)
    actual = {p.name for p in entries}
    expected = FILES | {"SHA256SUMS"}
    missing = expected - actual
    extra = actual - expected
    check(not missing, f"missing file: {', '.join(sorted(missing))}")
    check(not extra, f"unexpected file: {', '.join(sorted(extra))}")
    rows = (root / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    check(len(rows) == len(FILES), "incorrect manifest length")
    check(all(re.fullmatch(r"[a-f0-9]{64}  [A-Za-z0-9._-]+", line) for line in rows),
          "malformed manifest line")
    entries = {line[66:]: line[:64] for line in rows}
    check(set(entries) == FILES, "manifest inventory mismatch")
    for path, digest in entries.items():
        check(sha256((root / path).read_bytes()).hexdigest() == digest, f"checksum mismatch: {path}")


def json_file(root, name):
    return json.loads((root / name).read_text(encoding="utf-8"))


def relative(bounds, margin):
    lo, hi = bounds
    if lo > margin:
        return "above"
    if hi < margin:
        return "below"
    return "unresolved"


def assess(study, point, bounds, controls, margin):
    lo, hi = bounds
    if study == "EXP021A":
        pipeline = "INCONCLUSIVE"
        if point >= margin and lo > 0:
            pipeline = "PASS"
        elif hi < margin:
            pipeline = "FAIL"
        attribution = "INCONCLUSIVE"
        if all(lo > 0 for lo, _ in controls):
            attribution = "PASS"
        elif any(hi <= 0 for _, hi in controls):
            attribution = "FAIL"
        return {"screens": [pipeline, attribution]}
    decision = {"direction": relative(bounds, 0)}
    if margin:
        decision["utility"] = relative(bounds, margin)
    if study in ("EXP025A", "EXP027A"):
        passed = decision["utility"] == "above" and all(lo > 0 for lo, _ in controls)
        decision["attribution"] = "supported" if passed else "unresolved"
    return decision


def point_estimate(row, denominators):
    check(set(row) == {"candidate_hits", "candidate_queries", "comparator_hits",
                       "comparator_queries"}, "unexpected aggregate fields")
    rates = []
    for arm, n in zip(("candidate", "comparator"), denominators, strict=True):
        hits, queries = row[f"{arm}_hits"], row[f"{arm}_queries"]
        check(type(queries) is int and queries == n, "invalid aggregate denominator")
        check(type(hits) is int and 0 <= hits <= queries, "invalid aggregate hit count")
        rates.append(Fraction(hits, queries))
    return float((rates[0] - rates[1]) * 100)


def check_archive(study, record, count, margin):
    check(record["threshold_pp"] == margin, f"{study}: threshold mismatch")
    intervals = record["intervals"]
    check(len(intervals) == count, f"{study}: interval count mismatch")
    rows = {r["key"]: r for r in intervals}
    check(len(rows) == count, f"{study}: duplicate interval key")
    primary = f"{PRIMARY[study]}:all"
    controls = tuple(f"{name}:all" for name in GATES.get(study, ()))
    check(primary in rows and all(k in rows for k in controls), f"{study}: primary/control coverage")
    check(rows[primary]["contrast"] == record["primary_contrast"], f"{study}: primary comparator")
    for key, row in rows.items():
        role = "primary" if key == primary else "gate" if key in controls else "descriptive"
        level = (98.75 if study == "EXP021A" else 97.5) if role == "gate" else 95
        lo, hi = row["archived_interval_pp"]
        values = (lo, hi, row["archived_point_pp"])
        check(all(type(v) in (int, float) and isfinite(v) for v in values) and lo <= hi,
              f"{study}/{key}: invalid interval or point")
        check(row["level_percent"] == level and row["unit"] == "pp" and row["role"] == role,
              f"{study}/{key}: confidence, unit or role mismatch")
    return rows[primary], [rows[k]["archived_interval_pp"] for k in controls]


def coverage_rows():
    for study, count in zip(IDS, COUNTS, strict=True):
        yield dict(zip(FIELDS, (study, "yes", "yes", "yes", str(count), "0", "0",
                               "32" if study == "EXP023A" else "0", "0", "no", "no"), strict=True))


def run(root=ROOT, verbose=True):
    integrity(root)
    data = json_file(root, "evidence.json")
    points = json_file(root, "point-inputs.json")
    check(tuple(data["studies"]) == tuple(points) == IDS, "study ID coverage mismatch")
    check(data["archive_scope"] == "archived_endpoints_only", "incorrect archive scope")
    coverage = list(csv.DictReader(StringIO((root / "coverage.csv").read_text())))
    check(coverage == list(coverage_rows()), "coverage tier discrepancy")
    check(data["precision_proxies"]["distributions"] == 32, "precision proxy coverage")
    results = {}
    for study, margin, count, denominators in zip(IDS, MARGINS, COUNTS, QUERY_COUNTS, strict=True):
        record = data["studies"][study]
        primary, controls = check_archive(study, record, count, margin)
        point = point_estimate(points[study], denominators)
        check(isclose(point, primary["archived_point_pp"], rel_tol=0, abs_tol=TOLERANCE_PP),
              f"{study}: point mismatch against archived record")
        outcome = assess(study, point, primary["archived_interval_pp"], controls, margin)
        check(outcome == record["documented_outcome"], f"{study}: archived gate mismatch")
        results[study] = (point, outcome)
        if verbose:
            print(f"{study}: point {point:+.8f} pp; archived gates {outcome}; "
                  "saved-distribution percentile check and bootstrap regeneration unavailable")
    if verbose:
        print("PASS: 10 documented, 10 primary points, 10 archived gate checks, "
              "0/73 saved-distribution percentile recalculations, 0/73 intervals and "
              "0/32 precision proxies regenerated, 0/10 full decisions, 0/10 full inference")
    return results


if __name__ == "__main__":
    try:
        run()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"FAIL: {exc}")
