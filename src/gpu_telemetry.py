#!/usr/bin/env python3
"""Device-wide GPU telemetry sampler. Append-only JSONL, crash-safe.

Runs as its own process so a trainer crash does not lose telemetry and a telemetry
crash does not touch the trainer. Poll nvidia-smi rather than NVML bindings so there
is no dependency on the training venv.

    ./gpu_telemetry.py --out /home/asas_labs/hudson/runs/R5/gpu.jsonl --hz 1

Energy is NOT integrated here -- samples carry irregular timestamps and integration
belongs in analysis, where a trapezoid over the actual dt is correct and a restart
gap can be detected and excluded rather than silently bridged.
"""
import argparse, json, os, signal, subprocess, sys, time

FIELDS = [
    'timestamp', 'power.draw', 'power.limit', 'enforced.power.limit',
    'utilization.gpu', 'utilization.memory',
    'memory.used', 'memory.total', 'memory.reserved',
    'temperature.gpu', 'temperature.memory',
    'clocks.sm', 'clocks.mem', 'clocks.gr', 'pstate',
    'clocks_event_reasons.sw_power_cap',
    'clocks_event_reasons.hw_thermal_slowdown',
    'clocks_event_reasons.hw_power_brake_slowdown',
    'clocks_event_reasons.sw_thermal_slowdown',
    'fan.speed',
]
NUMERIC = {'power.draw', 'power.limit', 'enforced.power.limit', 'utilization.gpu',
           'utilization.memory', 'memory.used', 'memory.total', 'memory.reserved',
           'temperature.gpu', 'temperature.memory', 'clocks.sm', 'clocks.mem',
           'clocks.gr', 'fan.speed'}


def probe(fields):
    """Drop any field this driver refuses, so one bad name cannot kill the run."""
    ok = []
    for f in fields:
        r = subprocess.run(['nvidia-smi', f'--query-gpu={f}',
                            '--format=csv,noheader,nounits'],
                           capture_output=True, text=True)
        if r.returncode == 0 and 'not supported' not in r.stdout.lower() \
                and 'invalid' not in (r.stdout + r.stderr).lower():
            ok.append(f)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--hz', type=float, default=1.0)
    ap.add_argument('--run', default='', help='run id stamped into every record')
    ap.add_argument('--flush_every', type=int, default=10)
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fields = probe(FIELDS)
    pfields = ['pid', 'used_gpu_memory', 'process_name']

    stop = {'v': False}
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.__setitem__('v', True))

    # seq lets analysis prove nothing was lost: a gap in seq is a dropped sample,
    # a reset to 0 is a daemon restart (and therefore an energy-integration break).
    seq = 0
    period = 1.0 / a.hz
    f = open(a.out, 'a', buffering=1)
    meta = dict(kind='telemetry_start', run=a.run, t=time.time(),
                fields=fields, hz=a.hz, pid=os.getpid())
    f.write(json.dumps(meta) + '\n'); f.flush(); os.fsync(f.fileno())

    n = 0
    while not stop['v']:
        t0 = time.time()
        try:
            r = subprocess.run(
                ['nvidia-smi', f'--query-gpu={",".join(fields)}',
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=10)
            vals = [x.strip() for x in r.stdout.strip().split(',')]
            rec = {'kind': 'gpu', 'seq': seq, 't': t0}
            for k, v in zip(fields, vals):
                if k in NUMERIC:
                    try: rec[k] = float(v)
                    except ValueError: rec[k] = None
                else:
                    rec[k] = v
            p = subprocess.run(
                ['nvidia-smi', f'--query-compute-apps={",".join(pfields)}',
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=10)
            procs = []
            for line in p.stdout.strip().splitlines():
                if not line.strip(): continue
                c = [x.strip() for x in line.split(',')]
                if len(c) >= 2:
                    try: procs.append({'pid': int(c[0]), 'mem_mib': float(c[1]),
                                       'name': c[2] if len(c) > 2 else ''})
                    except ValueError: pass
            rec['procs'] = procs
            f.write(json.dumps(rec) + '\n')
            seq += 1; n += 1
            if n % a.flush_every == 0:
                f.flush(); os.fsync(f.fileno())
        except Exception as e:                       # never let a transient kill it
            f.write(json.dumps({'kind': 'error', 'seq': seq, 't': t0,
                                'err': repr(e)[:400]}) + '\n')
            seq += 1
        dt = period - (time.time() - t0)
        if dt > 0: time.sleep(dt)

    f.write(json.dumps({'kind': 'telemetry_stop', 't': time.time(),
                        'samples': seq}) + '\n')
    f.flush(); os.fsync(f.fileno()); f.close()


if __name__ == '__main__':
    main()
