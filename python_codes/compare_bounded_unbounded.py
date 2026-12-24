
#!/usr/bin/env python3
"""Expected number of user attempts for the bounded mechanism at each k.

Reads the optimized threshold vectors stored by
--unconstrained-convergence-only and reports, for every k, the mechanism's
success probability and the conditional mean number of user attempts. Use
it to find the bounded mechanism whose success matches a constrained
policy, and compare their means.

Usage:
    python3 bounded_mean_by_k.py
    python3 bounded_mean_by_k.py --match 0.6 0.7 0.75 --unbounded 1.3292 2.2714 2.9939
"""

import argparse
import json
from pathlib import Path

import numpy as np

SPOOF_DIR = Path("/Users/dormalka/Desktop/Dor/Paper/figs/fig_spoofed_users")


def load_grid(path):
    """Load the FAR/FRR grid the policies were optimized against."""
    with np.load(path, allow_pickle=False) as data:
        return (
            np.asarray(data["thresholds"], dtype=float),
            np.asarray(data["fars"], dtype=float),
            np.asarray(data["frrs"], dtype=float),
        )


def policy_success_and_mean(policy, thresholds, fars, frrs):
    """Success probability and conditional mean attempts for one policy.

    P_success = (1 - prod FRR_j) * prod (1 - FAR_j)
    P(N_U = j) = (prod_{i<j} FRR_i) * (1 - FRR_j)
    mean = sum j * P(N_U = j) / P(user accepted)
    """
    policy = np.asarray(policy, dtype=float)
    if policy.ndim != 1 or policy.size < 1:
        raise ValueError("A policy must contain at least one threshold.")

    attempt_fars = np.interp(policy, thresholds, fars)
    attempt_frrs = np.interp(policy, thresholds, frrs)

    rejected_before = np.concatenate(([1.0], np.cumprod(attempt_frrs[:-1])))
    first_success = rejected_before * (1.0 - attempt_frrs)
    p_user = float(np.sum(first_success))
    p_attacker_rejected = float(np.prod(1.0 - attempt_fars))
    success = p_user * p_attacker_rejected

    if p_user <= np.finfo(float).eps:
        mean = float("inf")
    else:
        attempts = np.arange(1, policy.size + 1, dtype=float)
        mean = float(np.dot(attempts, first_success) / p_user)

    return {
        "success": success,
        "mean": mean,
        "p_user": p_user,
        "p_attacker_rejected": p_attacker_rejected,
        "threshold_spread": float(np.ptp(policy)),
        "first_threshold": float(policy[0]),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Success and expected attempts per k for the bounded mechanism."
    )
    parser.add_argument("--checkpoint", type=Path,
                        default=SPOOF_DIR / "livdet_unconstrained_convergence_checkpoint.json")
    parser.add_argument("--inputs", type=Path,
                        default=SPOOF_DIR / "psafe_sweep_inputs.npz")
    parser.add_argument("--max-k", type=int, default=None,
                        help="Report only up to this k.")
    parser.add_argument("--match", type=float, nargs="+", default=None, metavar="P",
                        help="Find the smallest k whose success reaches each target.")
    parser.add_argument("--unbounded", type=float, nargs="+", default=None, metavar="MEAN",
                        help="Constrained means, in the same order as --match.")
    parser.add_argument("--out", type=Path, default=None,
                        help="Write the full per-k table to this file.")
    args = parser.parse_args()

    if args.unbounded and not args.match:
        parser.error("--unbounded requires --match.")
    if args.unbounded and len(args.unbounded) != len(args.match):
        parser.error("--match and --unbounded must have the same length.")

    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Convergence checkpoint not found: {args.checkpoint}\n"
            "Run fingerprint_scores_spoof.py --unconstrained-convergence-only first."
        )
    thresholds, fars, frrs = load_grid(args.inputs)
    saved = json.loads(args.checkpoint.read_text())

    rows = []
    for record in saved.get("records", []):
        k = int(record["k"])
        if args.max_k is not None and k > args.max_k:
            continue
        stats = policy_success_and_mean(record["thresholds"], thresholds, fars, frrs)
        if not np.isclose(stats["success"], record["P_success"], rtol=1e-8, atol=1e-10):
            raise ValueError(
                f"k={k}: recomputed success {stats['success']:.10f} does not match "
                f"the stored {record['P_success']:.10f}."
            )
        rows.append({"k": k, **stats})

    if not rows:
        raise ValueError("The checkpoint contains no usable records.")
    rows.sort(key=lambda row: row["k"])

    print(f"[i] Loaded {len(rows)} optimized policies, k = {rows[0]['k']} to {rows[-1]['k']}")
    print()
    print(f"{'k':>4}  {'P_success':>10}  {'E[N_U]':>8}  {'P_user':>8}  {'spread':>8}")
    print("-" * 48)
    for row in rows:
        print(f"{row['k']:>4}  {row['success']:>10.6f}  {row['mean']:>8.3f}  "
              f"{row['p_user']:>8.4f}  {row['threshold_spread']:>8.4f}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w") as handle:
            handle.write("k P_success E_N_U P_user P_attacker_rejected threshold_spread\n")
            for row in rows:
                handle.write(
                    f"{row['k']} {row['success']:.10f} {row['mean']:.10f} "
                    f"{row['p_user']:.10f} {row['p_attacker_rejected']:.10f} "
                    f"{row['threshold_spread']:.10f}\n"
                )
        print(f"\n[i] Table written to {args.out}")

    if args.match:
        print("\n" + "=" * 70)
        print("BOUNDED MECHANISM MATCHED TO EACH SUCCESS TARGET")
        print("=" * 70)
        comparisons = []
        for index, target in enumerate(args.match):
            reaching = [row for row in rows if row["success"] >= target]
            if not reaching:
                best = max(rows, key=lambda row: row["success"])
                print(f"\nP' = {target:g}: no k reaches it; the best is "
                      f"{best['success']:.6f} at k = {best['k']}.")
                continue
            # Smallest k reaching the target: fewest attacker opportunities,
            # and therefore the bounded mechanism most favourable to the user.
            row = min(reaching, key=lambda r: r["k"])
            print(f"\nP' = {target:g}")
            print(f"  bounded  : k = {row['k']}, P_success = {row['success']:.6f}, "
                  f"E[N_U] = {row['mean']:.4f}")
            if args.unbounded:
                mean = args.unbounded[index]
                reduction = 100.0 * (row["mean"] - mean) / row["mean"]
                print(f"  unbounded: E[N_U] = {mean:.4f}")
                print(f"  reduction: {reduction:.1f}%")
                comparisons.append((target, row["k"], row["mean"], mean, reduction))

        if comparisons:
            print("\n" + "-" * 70)
            print(f"{'P prime':>9}  {'k':>4}  {'bounded':>9}  {'unbounded':>10}  {'reduction':>10}")
            print("-" * 70)
            for target, k, bounded_mean, mean, reduction in comparisons:
                print(f"{target:>9.2f}  {k:>4}  {bounded_mean:>9.3f}  "
                      f"{mean:>10.3f}  {reduction:>9.1f}%")
            reductions = [c[4] for c in comparisons]
            print(f"\n[i] Reduction range: {min(reductions):.1f}% to {max(reductions):.1f}%")


if __name__ == "__main__":
    main()
