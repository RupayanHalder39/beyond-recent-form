"""Writes SYNTHETIC inputs with the schema the pipeline expects.

Every value is random. This is NOT the study data, is not modelled on it, and says nothing about football.
It exists so that the code can be executed and tested without the licensed data.

Usage: python scripts/make_synthetic_data.py [output_dir]   (default: data/synthetic)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "features"))
from build_player_match_performance import ALL_RAW_COLS  # noqa: E402

SEASONS = json.loads((ROOT / "experiments/prospective_validation/configs/experiment.json").read_text())["seasons"]
SQUAD = ["gk"] + ["cb"] * 4 + ["dmf"] * 4 + ["cf"] * 2
ROLE = {"gk": "GKP", "cb": "DEF", "dmf": "MID", "cf": "FWD"}


def make(out_dir: Path, n_teams: int = 8, rounds: int = 30, seed: int = 0) -> None:
    """Round-robin seasons; every squad member appears in each of the team's matches."""
    rng = np.random.default_rng(seed)
    ability = rng.gamma(4.0, 0.25, n_teams * len(SQUAD))
    found, stats = [], []
    match_no = 0
    for s, season in enumerate(SEASONS):
        start = pd.Timestamp(f"{2023 + s}-08-05 15:00", tz="UTC")
        for rnd in range(rounds):
            kickoff = start + pd.Timedelta(days=7 * rnd)
            order = list(range(n_teams))
            order = [order[0]] + order[1:][rnd % (n_teams - 1):] + order[1:][: rnd % (n_teams - 1)]
            for k in range(n_teams // 2):
                home, away = order[k], order[n_teams - 1 - k]
                match_no += 1
                diff = float(rng.normal(0, 80))
                for team, opp, sign in ((home, away, 1), (away, home, -1)):
                    for slot, position in enumerate(SQUAD):
                        player = team * len(SQUAD) + slot
                        minutes = int(rng.choice([90, 70, 45, 12], p=[0.6, 0.15, 0.15, 0.1]))
                        key = {"match_id": f"M{match_no:05d}", "player_id": f"P{player:04d}"}
                        found.append({**key, "team_id": f"T{team}", "opponent_team_id": f"T{opp}",
                                      "season_id": season, "competition_id": "SYNTHETIC",
                                      "match_datetime_utc": kickoff, "position_code": position,
                                      "coarse_role": ROLE[position], "elo_difference": sign * diff,
                                      "pre_match_team_elo": 1500 + sign * diff / 2,
                                      "pre_match_opponent_elo": 1500 - sign * diff / 2,
                                      "minutes_played": float(minutes)})
                        counts = rng.poisson(ability[player] * 3.0 * minutes / 90.0, len(ALL_RAW_COLS))
                        stats.append({**key, "minutes_played": minutes,
                                      **dict(zip(ALL_RAW_COLS, counts.astype(float)))})
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(found).to_parquet(out_dir / "player_match_foundation.parquet")
    pd.DataFrame(stats).to_parquet(out_dir / "raw" / "player_match_stats_total_championship.parquet")
    (out_dir / "SYNTHETIC_DATA.txt").write_text("Random values made by scripts/make_synthetic_data.py. Not study data.\n")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "synthetic"
    make(target)
    print(f"wrote synthetic (random) inputs to {target}")
