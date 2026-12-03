#!/usr/bin/env python3
"""Insert m29637 board-audit verdict for m22319 GAP-ICE-GATE-POWER into tensor_maturity_verdicts.

verdict_by='m29637-audit' (distinct from stale verdict#901 'board-audit' on the same
repo+scope; UNIQUE(repo, scope, verdict_by) forces a distinct tag, precedent: m17587-audit).
"""

import json
import subprocess
import sys
from pathlib import Path

VERDICT_PATH = Path(__file__).parent / "verdict_evidence_m29637.json"


def main():
    with open(VERDICT_PATH) as f:
        data = json.load(f)

    evidence_json = json.dumps(data["evidence"], ensure_ascii=False)
    level = data["maturity_level"]
    mission_id = data["mission_id"]
    repo = data["repo"]
    scope = data["scope"]
    verdict_by = data["verdict_by"]

    def esc(s):
        return s.replace("'", "''")

    sql = (
        "INSERT INTO tensor_maturity_verdicts "
        "(repo, scope, mission_id, level, evidence, verdict_by) VALUES "
        f"('{esc(repo)}', '{esc(scope)}', {mission_id}, {level}, "
        f"'{esc(evidence_json)}'::jsonb, '{esc(verdict_by)}');"
    )

    result = subprocess.run(
        ["runuser", "-u", "postgres", "--", "psql", "-d", "tensorplatform",
         "-v", "ON_ERROR_STOP=1", "-c", sql],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        print(f"ERROR: {result.stderr}", file=sys.stderr)
        return result.returncode
    print(result.stdout)

    check = subprocess.run(
        ["runuser", "-u", "postgres", "--", "psql", "-d", "tensorplatform",
         "-c",
         "SELECT id, repo, scope, mission_id, level, verdict_by, gate_state "
         "FROM tensor_maturity_verdicts WHERE scope='m22319 GAP-ICE-GATE-POWER' "
         "ORDER BY id"],
        capture_output=True, text=True, timeout=30,
    )
    print(check.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
