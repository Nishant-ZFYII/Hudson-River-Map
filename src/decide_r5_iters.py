#!/usr/bin/env python3
"""Set R5's iteration count from a MEASURED saturation curve, not a guess.

R5 at 15k is ~23 h; at 30k it is ~46 h. That is a real cost, so the choice is
made from the probe curve of a saturation run trained with the SAME config R5
will use (X2), rather than from X1, which measured a configuration we no longer
ship.

Writes experiments/R5_iters.conf containing a single integer.
"""
import json, os, sys
import numpy as np

RUNS = '/home/asas_labs/hudson/runs'
CONF = '/home/asas_labs/hudson/experiments/R5_iters.conf'
# A doubling of wall-clock has to buy more than this to be worth taking.
# Set from the scatter in X1's own curve: successive probes 24k/27k/30k ranged
# over ~5 points, so anything under ~5% is not distinguishable from noise.
THRESHOLD_PCT = 5.0


def curve(run):
    p = f'{RUNS}/{run}/train.jsonl'
    if not os.path.exists(p):
        return None
    rows = []
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        if j.get('kind') == 'probe_holdout' and j.get('b2_coh') is not None:
            rows.append((j['it'], j['b2_coh']))
    if len(rows) < 10:
        return None
    rows.sort()
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def tail_mean(it, coh, centre, halfwidth=2500):
    """Average the probes near `centre` instead of trusting a single point.

    Individual probes scatter by several percent; one point at exactly 15000
    would make this decision hostage to that noise.
    """
    sel = (it >= centre - halfwidth) & (it <= centre + halfwidth)
    return float(coh[sel].mean()) if sel.sum() else float('nan')


def main():
    # --dry-run inspects a curve WITHOUT writing R5_iters.conf. Added after a
    # dry run on X1 wrote the real config file, which then made the waiter fire
    # before X2 existed and overwrite the result with a fallback. Inspecting a
    # number must never set it.
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    dry = '--dry-run' in sys.argv
    run = args[0] if args else 'X2_sat30k_win'

    def commit(n, why):
        print(f"  -> R5 gets {n} iterations ({why})")
        if dry:
            print("     [--dry-run: R5_iters.conf NOT written]")
        else:
            open(CONF, 'w').write(f'{n}\n')

    c = curve(run)
    if c is None:
        print(f"  {run}: no usable probe curve")
        commit(15000, "fallback -- no curve to read")
        return
    it, coh = c
    a, b = tail_mean(it, coh, 15000), tail_mean(it, coh, 30000)
    gain = 100.0 * (b / a - 1.0) if a > 0 else float('nan')
    print(f"  {run}: {len(it)} probes to {int(it[-1])}")
    print(f"  mean b2 coherence near 15k: {a:.5f}")
    print(f"  mean b2 coherence near 30k: {b:.5f}")
    print(f"  measured gain for doubling:  {gain:+.2f}%   (threshold {THRESHOLD_PCT}%)")
    # Three-way, not two. The earlier version could only choose 15k or 30k, so
    # a curve that was STILL climbing at 30k had nowhere to go -- it would cap
    # at 46 h and silently leave measured gain on the table. The user has
    # authorised runs beyond three days, and the shipped-config probes (N3, P5)
    # peak at their final sample with final/peak = 1.000, i.e. not saturated.
    #
    # So: if the curve is still climbing at the END of X2's range as strongly as
    # it was over the previous doubling, take the next doubling too.
    tail_a = tail_mean(it, coh, 22000, 4000)
    tail_b = tail_mean(it, coh, 30000, 4000)
    late = 100.0 * (tail_b / tail_a - 1.0) if tail_a > 0 else float('nan')
    print(f"  late-window gain (22k -> 30k):{late:+.2f}%")

    if np.isfinite(gain) and gain >= THRESHOLD_PCT:
        if np.isfinite(late) and late >= THRESHOLD_PCT / 2:
            commit(60000, "~92 h -- still climbing at the end of the measured "
                          "range, so the next doubling is taken too")
        else:
            commit(30000, "~46 h -- the gain clears the bar but the curve is "
                          "flattening by 30k")
    else:
        commit(15000, "~23 h -- doubling does not pay here")


if __name__ == '__main__':
    main()
