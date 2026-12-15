"""
Plot the loss curves from runs/*.log into runs/loss.png.

Losses are shown per character, so the BPE run (whose loss is per token) can be
compared with the char runs: loss per char = loss per token / chars per token.

$ python plot_runs.py
"""
import glob
import os
import pickle
import re

import matplotlib.pyplot as plt

STEP = re.compile(r'^step (\d+): train loss ([\d.]+), val loss ([\d.]+)')


def read_log(path):
    with open(path, encoding='utf-8') as f:
        lines = f.read().split('\n')
    dataset = 'mymickiewicz_char'
    for line in lines:
        m = re.match(r"^dataset = '(.+)'", line) or re.match(r'^Overriding: dataset = (.+)', line)
        if m:
            dataset = m[1]
    scale = {'train': 1, 'val': 1}
    meta_path = os.path.join('data', dataset, 'meta.pkl')
    if os.path.exists(meta_path):
        with open(meta_path, 'rb') as f:
            scale = pickle.load(f).get('chars_per_token', scale)
    steps, train, val = [], [], []
    for line in lines:
        m = STEP.match(line)
        if m:
            steps.append(int(m[1]))
            train.append(float(m[2]) / scale['train'])
            val.append(float(m[3]) / scale['val'])
    return steps, train, val


def main():
    runs = {os.path.basename(p)[:-4]: read_log(p) for p in sorted(glob.glob('runs/*.log'))}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for name, (steps, train, val) in runs.items():
        line, = ax1.plot(steps, val, label=name)
        best = min(range(len(val)), key=val.__getitem__)
        ax1.plot(steps[best], val[best], 'o', color=line.get_color())
    ax1.set_title('Validation loss per character (dot: best)')
    ax1.set_xlabel('step')
    ax1.set_ylim(1.4, 2.2)
    ax1.legend()
    ax1.grid(alpha=0.3)

    if 'baseline' in runs:
        steps, train, val = runs['baseline']
        ax2.plot(steps, train, label='train')
        ax2.plot(steps, val, label='val')
        ax2.fill_between(steps, train, val, alpha=0.15, label='gap: memorized, not learned')
        ax2.set_title('baseline: train vs val loss')
        ax2.set_xlabel('step')
        ax2.set_ylim(0.8, 2.2)
        ax2.legend()
        ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig('runs/loss.png', dpi=110)
    print('wrote runs/loss.png')
    for name, (steps, train, val) in runs.items():
        best = min(range(len(val)), key=val.__getitem__)
        print(f'{name:12} best val {val[best]:.4f} at step {steps[best]} (train {train[best]:.4f}), last val {val[-1]:.4f}')


if __name__ == '__main__':
    main()
