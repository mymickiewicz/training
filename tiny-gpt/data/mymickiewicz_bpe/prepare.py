"""
Prepare the MyMickiewicz dataset with a BPE tokenizer trained on the corpus.

Same data and split as mymickiewicz_char (whose train.txt / val.txt are reused,
run its prepare.py first), but tokens are pieces of words learned by
byte-pair encoding: it starts from single bytes and keeps merging the most
frequent pair until it has VOCAB_SIZE tokens. The tokenizer is trained on
train.txt only, so val stays unseen.

Writes train.bin, val.bin, tokenizer.json and meta.pkl.

The loss per token isn't comparable with the char model's loss per character,
so meta.pkl keeps chars_per_token for each split: loss per char = loss per
token / chars per token.
"""
import os
import pickle

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

VOCAB_SIZE = 1024
EOT = '<|endoftext|>'

here = os.path.dirname(__file__)
char_dir = os.path.join(here, '..', 'mymickiewicz_char')


def load(split):
    path = os.path.join(char_dir, f'{split}.txt')
    if not os.path.exists(path):
        raise SystemExit(f'{path} not found: run data/mymickiewicz_char/prepare.py first')
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


train_data = load('train')
val_data = load('val')

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    special_tokens=[EOT],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
)
tokenizer.train_from_iterator([train_data.replace(EOT, '')], trainer=trainer)
tokenizer.save(os.path.join(here, 'tokenizer.json'))

meta = {'vocab_size': tokenizer.get_vocab_size(), 'tokenizer': 'tokenizer.json', 'chars_per_token': {}}
print(f'vocab size: {meta["vocab_size"]}')

for split, data in [('train', train_data), ('val', val_data)]:
    ids = tokenizer.encode(data).ids
    assert tokenizer.decode(ids, skip_special_tokens=False) == data, f'{split} does not round-trip'
    np.array(ids, dtype=np.uint16).tofile(os.path.join(here, f'{split}.bin'))
    meta['chars_per_token'][split] = len(data) / len(ids)
    print(f'{split} has {len(ids):,} tokens ({meta["chars_per_token"][split]:.2f} chars per token)')

with open(os.path.join(here, 'meta.pkl'), 'wb') as f:
    pickle.dump(meta, f)

example = 'Litwo! Ojczyzno moja! ty jesteś jak zdrowie;'
print('example:', [tokenizer.decode([i]) for i in tokenizer.encode(example).ids])
