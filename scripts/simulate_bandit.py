"""
Bonus: the warm-up of the prompt bandit. `uv run python scripts/simulate_bandit.py`

The app gets little traffic, so the policy starts from a few simulated ratings, kept apart
from real feedback (monitoring/bandit_warmup.json, its own column in the Monitoring tab).

Default: EXPECTED COUNTS, no random draw. Each prompt gets --ratings simulated ratings
(10), of which ratings x p are thumbs up, where p is the prompt's share of notices with all
key fields right in the offline evaluation (eval/prompt_comparison.json, written by
scripts/compare_prompts.py). With 0.75 and 0.70 that is 7.5 of 10 and 7.0 of 10. --p-a and
--p-b replace the two shares.

--random plays the epsilon-greedy policy for --rounds simulated requests instead, drawing each
thumbs up with probability p. That was the first warm-up (20 rounds, seed 0, 30 Nov 2026): it
left extract-v4 with 0 thumbs up of 3, a 2.7% draw, so the team replaced it with the expected
counts. Its result is kept in monitoring/bandit_warmup_random_seed0.json as the record; the
app does not read it. A --random run writes to that kind of file, never to the app's warm-up.

Delete monitoring/bandit_warmup.json to start from real feedback only. Nothing here calls Gemini.
"""

import argparse
import json
import random
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from bidsense import bandit  # noqa: E402

COMPARISON = config.ROOT / "eval" / "prompt_comparison.json"


def measured_shares() -> dict[str, float]:
    """Each prompt's share of notices with all key fields right, from the offline evaluation."""
    if not COMPARISON.is_file():
        raise SystemExit(f"{COMPARISON.relative_to(config.ROOT)} is missing: run scripts/compare_prompts.py, or give --p-a and --p-b.")
    shares = {row["prompt_version"]: float(row["all_key_fields_right"]) for row in json.loads(COMPARISON.read_text(encoding="utf-8"))["prompts"]}
    if missing := [arm for arm in bandit.ARMS if arm not in shares]:
        raise SystemExit(f"{COMPARISON.relative_to(config.ROOT)} has no result for {', '.join(missing)}.")
    return {arm: shares[arm] for arm in bandit.ARMS}


def expected_counts(probability: dict[str, float], ratings: int) -> dict:
    return {arm: {"n": ratings, "reward": round(ratings * probability[arm], 6)} for arm in bandit.ARMS}


def random_run(probability: dict[str, float], rounds: int, seed: int) -> dict:
    rng = random.Random(seed)
    counts = {arm: {"n": 0, "reward": 0.0} for arm in bandit.ARMS}
    for _ in range(rounds):
        untried = [arm for arm in bandit.ARMS if counts[arm]["n"] == 0]
        if untried:
            arm = rng.choice(untried)
        elif rng.random() < config.BANDIT_EPSILON:
            arm = rng.choice(bandit.ARMS)
        else:
            arm = max(bandit.ARMS, key=lambda a: counts[a]["reward"] / counts[a]["n"])
        counts[arm]["n"] += 1
        counts[arm]["reward"] += 1.0 if rng.random() < probability[arm] else 0.0
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--p-a", type=float, help="thumbs-up probability of the default prompt (default: from eval/prompt_comparison.json)")
    parser.add_argument("--p-b", type=float, help="thumbs-up probability of the step-by-step prompt (default: from eval/prompt_comparison.json)")
    parser.add_argument("--ratings", type=int, default=10, help="simulated ratings per prompt (expected counts)")
    parser.add_argument("--random", action="store_true", help="play the policy with random draws instead (kept for the record)")
    parser.add_argument("--rounds", type=int, default=20, help="with --random: simulated requests")
    parser.add_argument("--seed", type=int, default=0, help="with --random")
    args = parser.parse_args()

    if (args.p_a is None) != (args.p_b is None):
        raise SystemExit("Give both --p-a and --p-b, or neither.")
    measured = args.p_a is None
    probability = measured_shares() if measured else dict(zip(bandit.ARMS, (args.p_a, args.p_b)))
    source = ("share of notices with all key fields right, eval/prompt_comparison.json" if measured else "typed on the command line")

    if args.random:
        counts = random_run(probability, args.rounds, args.seed)
        path = bandit.WARMUP_FILE.with_name(f"bandit_warmup_random_seed{args.seed}.json")
        record = {"simulated": True, "method": "random draws of the epsilon-greedy policy; NOT read by the app", "created": date.today().isoformat(),
                  "rounds": args.rounds, "epsilon": config.BANDIT_EPSILON, "assumed_thumbs_up_probability": probability,
                  "probability_source": source, "seed": args.seed, "arms": counts}
    else:
        counts = expected_counts(probability, args.ratings)
        path = bandit.WARMUP_FILE
        record = {"simulated": True, "method": "expected counts: ratings_per_prompt x thumbs-up probability, no random draw",
                  "created": date.today().isoformat(), "ratings_per_prompt": args.ratings, "assumed_thumbs_up_probability": probability,
                  "probability_source": source, "arms": counts}

    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    for arm, row in counts.items():
        print(f"{arm}: {row['n']} simulated ratings, {row['reward']:g} thumbs up, mean reward {row['reward'] / max(row['n'], 1):.3f}")
    print(f"Wrote {path.relative_to(config.ROOT)} (simulated, kept apart from real feedback" + (")." if not args.random else "; the app does not read this file)."))


if __name__ == "__main__":
    main()
