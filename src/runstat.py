#!/usr/bin/env python3
"""One-line overall progress for a multi-chunk run, for progress.sh.

The trainer's own stdout line reports an ETA for the CURRENT CHUNK only. On a
19-chunk run that reads as "43 minutes left" when the truth is 19 times that, so
compute real progress here: chunks finished, iterations within the current chunk,
and a whole-run ETA from the recent iteration rate.
"""
import json, sys, time

RUNS = '/home/asas_labs/hudson/runs'


def main():
    run = sys.argv[1]
    nchunks = int(sys.argv[2]) if len(sys.argv) > 2 else 19
    p = f'{RUNS}/{run}/train.jsonl'
    try:
        rs = []
        for line in open(p):
            line = line.strip()
            if line:
                try: rs.append(json.loads(line))
                except json.JSONDecodeError: pass
    except OSError:
        print('queued'); return
    if not rs:
        print('starting'); return
    it = [r for r in rs if r['kind'] == 'iter' and r.get('wall') is not None]
    ce = [r for r in rs if r['kind'] == 'chunk_end']
    end = [r for r in rs if r['kind'] == 'run_end']
    done = len(ce)
    if end:
        tot = sum(r.get('n_exported', 0) for r in ce)
        print(f'DONE  {done} chunks, {tot:,} gaussians, '
              f'{end[0].get("dur", 0)/3600:.1f} h')
        return
    if not it:
        print(f'chunk {done}/{nchunks}  seeding ...'); return
    cur = it[-1]
    iters = cur.get('it', 0) + 1
    tgt = next((r.get('iters', 15000) for r in rs[::-1]
                if r['kind'] == 'chunk_start'), 15000)
    w = [r for r in it if r.get('chunk') == cur.get('chunk')]
    rate = None
    if len(w) > 200:
        a, b = w[-200], w[-1]
        d = b['it'] - a['it']
        if d > 0:
            rate = (b['wall'] - a['wall']) / d
    frac = (done + iters / max(tgt, 1)) / nchunks
    s = f'chunk {done + 1}/{nchunks}  it {iters}/{tgt}  {100 * frac:4.1f}% overall'
    if rate:
        left = ((tgt - iters) + (nchunks - done - 1) * tgt) * rate
        s += f'   {rate:.3f} s/it   ETA {left/3600:5.1f} h'
    age = time.time() - rs[-1]['t']
    if age > 600:
        s += f'   [STALE {age/60:.0f} min]'
    print(s)


if __name__ == '__main__':
    main()
