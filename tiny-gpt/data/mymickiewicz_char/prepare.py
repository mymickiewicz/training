"""
Prepare the MyMickiewicz dataset for character-level language modeling.

Reads train.txt / val.txt (from the data-preprocessor release, downloaded if
missing), maps every character to an integer and writes train.bin, val.bin and
meta.pkl for nanoGPT.

Unlike shakespeare_char:
- the train / val split comes from data-preprocessor (whole works held out for
  validation), so it is not re-split here
- `<|endoftext|>` (the separator between works) is one token, not 13 characters
"""
import os
import pickle
import urllib.request

import numpy as np

RELEASE_URL = 'https://github.com/mymickiewicz/data-preprocessor/releases/download/v1.0.0'
EOT = '<|endoftext|>'

here = os.path.dirname(__file__)


def load(split):
    path = os.path.join(here, f'{split}.txt')
    if not os.path.exists(path):
        print(f'downloading {split}.txt from {RELEASE_URL}')
        urllib.request.urlretrieve(f'{RELEASE_URL}/{split}.txt', path)
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


train_data = load('train')
val_data = load('val')

# the vocabulary: every character in the corpus, plus the end-of-text token
chars = sorted(set(train_data.replace(EOT, '')) | set(val_data.replace(EOT, '')))
vocab = chars + [EOT]
stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for i, ch in enumerate(vocab)}
print('all the unique characters:', repr(''.join(chars)))
print(f'vocab size: {len(vocab)} ({len(chars)} characters + {EOT})')

unseen = set(val_data.replace(EOT, '')) - set(train_data.replace(EOT, ''))
if unseen:
    print(f'warning: characters only in val, the model never learns them: {sorted(unseen)}')


def encode(s):
    ids = []
    for i, part in enumerate(s.split(EOT)):
        if i > 0:
            ids.append(stoi[EOT])
        ids.extend(stoi[c] for c in part)
    return ids


def decode(ids):
    return ''.join(itos[i] for i in ids)


train_ids = np.array(encode(train_data), dtype=np.uint16)
val_ids = np.array(encode(val_data), dtype=np.uint16)
assert decode(train_ids.tolist()) == train_data and decode(val_ids.tolist()) == val_data
print(f'train has {len(train_ids):,} tokens')
print(f'val has {len(val_ids):,} tokens ({len(val_ids) / (len(train_ids) + len(val_ids)):.1%})')

train_ids.tofile(os.path.join(here, 'train.bin'))
val_ids.tofile(os.path.join(here, 'val.bin'))

# sample.py uses stoi / itos to encode the prompt and decode the output
meta = {
    'vocab_size': len(vocab),
    'itos': itos,
    'stoi': stoi,
}
with open(os.path.join(here, 'meta.pkl'), 'wb') as f:
    pickle.dump(meta, f)
