"""
Run training experiments one after another and keep their logs.

Every run trains with config/train_mymickiewicz_char.py plus its own overrides,
saves the best checkpoint to out/<name>/ (gitignored) and the console output to
runs/<name>.log (committed, plot it with plot_runs.py).

$ python experiments.py              # all runs that don't have a log yet
$ python experiments.py baseline     # only the named runs (re-runs them)
"""
import os
import subprocess
import sys

CONFIG = 'config/train_mymickiewicz_char.py'

RUNS = {
    # the default config, as in the first run
    'baseline': [],
    # the lr decays to its minimum by step 2500 instead of 5000
    'short': ['--max_iters=2500', '--lr_decay_iters=2500'],
    # more dropout against overfitting
    'dropout-0.3': ['--dropout=0.3'],
    # a smaller model: 3.2M parameters instead of 10.7M
    'small': ['--n_layer=4', '--n_head=4', '--n_embd=256'],
    # a bigger model with more dropout: 25M parameters
    'big': ['--n_layer=8', '--n_head=8', '--n_embd=512', '--dropout=0.3'],
    # twice the context: 512 characters, ~12 lines of verse
    'context-512': ['--block_size=512', '--batch_size=32'],
    # BPE tokens instead of characters (data/mymickiewicz_bpe/prepare.py)
    'bpe': ['--dataset=mymickiewicz_bpe', '--block_size=128', '--dropout=0.3'],
}


def run(name, overrides):
    os.makedirs('runs', exist_ok=True)
    cmd = [sys.executable, 'train.py', CONFIG, f'--out_dir=out/{name}', *overrides]
    print(f'=== {name}: {" ".join(cmd[1:])}', flush=True)
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONIOENCODING': 'utf-8'}
    with open(f'runs/{name}.log', 'w', encoding='utf-8') as log:
        log.write(f'$ python {" ".join(cmd[1:])}\n')
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, encoding='utf-8')
        for line in proc.stdout:
            log.write(line)
            if not line.startswith('iter '):
                print(line, end='', flush=True)
        if proc.wait() != 0:
            sys.exit(f'{name} failed, see runs/{name}.log')


if __name__ == '__main__':
    names = sys.argv[1:] or [n for n in RUNS if not os.path.exists(f'runs/{n}.log')]
    for name in names:
        run(name, RUNS[name])
