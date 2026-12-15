"""
Generate samples from every trained run in out/ and score them with the
evaluator, next to Mickiewicz's own text as the baseline. Writes the table to
runs/results.md.

$ python compare.py                       # every run, temperature 0.8
$ python compare.py baseline --temperature 0.6 1.0 1.2
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'evaluator'))
from evaluate import evaluate, load_train  # noqa: E402

DATA = 'data/mymickiewicz_char'

parser = argparse.ArgumentParser()
parser.add_argument('runs', nargs='*', help='runs in out/ (default: all)')
parser.add_argument('--temperature', type=float, nargs='+', default=[0.8])
parser.add_argument('--output', default='runs/results.md')
args = parser.parse_args()

runs = args.runs or sorted(d for d in os.listdir('out') if os.path.exists(f'out/{d}/ckpt.pt'))
train_words, train_lines = load_train(f'{DATA}/train.txt')


def score(path):
    with open(path, encoding='utf-8') as f:
        return evaluate(f.read(), train_words, train_lines)


rows = [('Mickiewicz: train', score(f'{DATA}/train.txt')), ('Mickiewicz: val (unseen)', score(f'{DATA}/val.txt'))]
for run in runs:
    for t in args.temperature:
        name = run if args.temperature == [0.8] else f'{run} t={t}'
        path = f'samples/{run}-t{t}.txt'
        if not os.path.exists(path):
            subprocess.run([sys.executable, 'generate.py', f'out/{run}', path, f'--temperature={t}'], check=True)
        rows.append((name, score(path)))

keys = list(rows[0][1])
fmt = lambda v: f'{v:.1f}' if isinstance(v, float) else str(v)
table = ['| | ' + ' | '.join(keys) + ' |', '|' + '---|' * (len(keys) + 1)]
table += [f'| {name} | ' + ' | '.join(fmt(r[k]) for k in keys) + ' |' for name, r in rows]
os.makedirs(os.path.dirname(args.output), exist_ok=True)
with open(args.output, 'w', encoding='utf-8') as f:
    f.write('\n'.join(table) + '\n')
print('\n'.join(table))
