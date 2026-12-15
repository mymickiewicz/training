"""
Live progress of a fine-tuning run in the terminal: progress bar, time left,
training and validation loss (with a small chart) and the GPU's power,
temperature and load. Refreshes every 10 seconds; Ctrl+C to quit.

Reads runs/<name>.log and runs/train-stderr.txt (train.py's output), so it
works while training runs in another window or in the background.

$ python watch.py
$ python watch.py --name bielik-mickiewicz --every 5
"""
import argparse
import json
import os
import re
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCKS = ' ▁▂▃▄▅▆▇█'
PROGRESS = re.compile(r'(\d+)/(\d+) \[([\d:]+)<([\d:?]+),\s*([\d.]+)(s/it|it/s)')


def read(path):
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            return f.read()
    except FileNotFoundError:
        return ''


def steps(log):
    """[(step, {'loss': …} or {'eval_loss': …})] from train.py's log."""
    result = []
    for m in re.finditer(r'^step (\d+): (\{.*\})$', log, re.MULTILINE):
        result.append((int(m[1]), json.loads(m[2])))
    return result


def sparkline(values, width=60):
    if not values:
        return ''
    if len(values) > width:  # average into width buckets
        k = len(values) / width
        values = [sum(values[int(i * k):int((i + 1) * k)]) / len(values[int(i * k):int((i + 1) * k)]) for i in range(width)]
    lo, hi = min(values), max(values)
    return ''.join(BLOCKS[1 + int((v - lo) / (hi - lo + 1e-9) * (len(BLOCKS) - 2))] for v in values)


def gpu():
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,memory.total',
             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout.strip()
        p, pl, t, u, mu, mt = [float(x) for x in out.split(',')]
        return f'{p:.0f} / {pl:.0f} W   {t:.0f} °C   {u:.0f}% load   {mu / 1024:.1f} / {mt / 1024:.0f} GB'
    except Exception as e:
        return f'(nvidia-smi: {e})'


def render(name):
    log = read(os.path.join(HERE, 'runs', f'{name}.log'))
    err = read(os.path.join(HERE, 'runs', 'train-stderr.txt'))
    lines = [f' Fine-tuning: {name}    {time.strftime("%H:%M:%S")}', '']

    bars = PROGRESS.findall(err.replace('\r', '\n'))
    if bars:
        done, total, elapsed, left, rate, unit = bars[-1]
        done, total = int(done), int(total)
        width = 40
        fill = int(width * done / total)
        lines.append(f' [{"█" * fill}{"░" * (width - fill)}] {done}/{total} steps  {100 * done / total:.0f}%')
        sec = float(rate) if unit == 's/it' else 1 / float(rate)
        lines.append(f' elapsed {elapsed}   left ~{left} (+ evaluations)   {sec:.1f} s/step')
    else:
        lines.append(' waiting for the first step (loading the model, first evaluation)...')

    if 'saved the LoRA adapter' in log:
        lines.append(' ✔ finished: adapter saved')
    elif 'Traceback' in err:
        lines.append(' ✘ crashed: see runs/train-stderr.txt')

    s = steps(log)
    train = [(n, d['loss']) for n, d in s if 'loss' in d]
    evals = [(n, d['eval_loss']) for n, d in s if 'eval_loss' in d]
    lines.append('')
    if train:
        lines.append(f' train loss  {train[-1][1]:.3f}  (step {train[-1][0]})')
        lines.append(f'   {sparkline([v for _, v in train])}  {train[0][1]:.2f} → {train[-1][1]:.2f}')
    if evals:
        best = min(evals, key=lambda e: e[1])
        lines.append(f' val loss    {evals[-1][1]:.3f}  (step {evals[-1][0]}; before training {evals[0][1]:.3f}, best {best[1]:.3f} at step {best[0]})')
        lines.append('   ' + '   '.join(f'{n}: {v:.3f}' for n, v in evals[-6:]))
        if len(evals) >= 3 and evals[-1][1] > best[1] + 0.02:
            lines.append('   ! val loss is rising: the model may be starting to overfit')

    ckpts = sorted((d for d in os.listdir(os.path.join(HERE, 'out', name)) if d.startswith('checkpoint-')),
                   key=lambda d: int(d.split('-')[1])) if os.path.isdir(os.path.join(HERE, 'out', name)) else []
    lines += ['', f' last checkpoint: {ckpts[-1] if ckpts else "none yet"}', f' GPU: {gpu()}']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='bielik-mickiewicz')
    parser.add_argument('--every', type=float, default=10)
    args = parser.parse_args()
    try:
        while True:
            screen = render(args.name)
            print('\033[2J\033[H' + screen, flush=True)
            if '✔ finished' in screen or '✘ crashed' in screen:
                break
            time.sleep(args.every)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    os.system('')  # enables ANSI escape codes in the Windows console
    main()
