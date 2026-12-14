#!/usr/bin/env python3
"""Give a single-run view set the SAME held-out intervals as a merged set.

Z1 (merged) and N3 (run2) hold out different views -- arc-length slabs versus
every 8th view -- and in chunk 02 their intersection is 2 views, far too few to
compare on. Retraining run2 with the merged set's intervals gives a control
that differs from Z1 in exactly one respect: whether run1's views are in the
training set. Same chunk, same held-out definition, same everything else.
"""
import hashlib, json, sys
import numpy as np

HERE = '/home/asas_labs/hudson/present'
src, dst = sys.argv[1], sys.argv[2]

ref = json.load(open(f'{HERE}/{src}/split.json'))
test_iv = [tuple(x) for x in ref['test_intervals']]
block_iv = [tuple(x) for x in ref['block_intervals']]
V = json.load(open(f'{HERE}/{dst}/cameras.json'))['views']
s = np.array([float(v['s']) for v in V])


def inside(si, ivs):
    return any(a <= si < b for a, b in ivs)


train, test, block = [], [], []
for i, si in enumerate(s):
    if inside(si, block_iv):
        block.append(i)
    elif inside(si, test_iv):
        test.append(i)
    else:
        train.append(i)

out = {'dir': dst, 'n_views': len(V), 'spatial': True,
       'matched_to': src,
       'test_intervals': [list(x) for x in test_iv],
       'block_intervals': [list(x) for x in block_iv],
       'train': train, 'test': test, 'block_test': block,
       'counts': {'train': len(train), 'test': len(test),
                  'block_test': len(block)}}
out['sha256_16'] = hashlib.sha256(
    json.dumps(out, sort_keys=True).encode()).hexdigest()[:16]
json.dump(out, open(f'{HERE}/{dst}/split_matched.json', 'w'), indent=1)
print(f'  {dst}/split_matched.json: train {len(train)}  test {len(test)}  '
      f'block {len(block)}   (intervals copied from {src})')
