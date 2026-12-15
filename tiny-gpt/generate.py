"""
Generate samples from a trained model into a text file, for the evaluator.

Like sample.py, but works with both the char and the BPE dataset, writes to a
file, and has a fixed length in characters, so models can be compared.

$ python generate.py out/baseline samples/baseline.txt
$ python generate.py out/baseline samples/baseline-t1.2.txt --temperature=1.2 --start="Litwo! Ojczyzno moja!"
"""
import argparse
import os
import pickle

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig

parser = argparse.ArgumentParser()
parser.add_argument('out_dir', help='the training out_dir with ckpt.pt')
parser.add_argument('file', help='where to write the samples')
parser.add_argument('--num_samples', type=int, default=20)
parser.add_argument('--chars', type=int, default=2000, help='length of every sample, in characters')
parser.add_argument('--start', default='\n', help='the prompt every sample starts from')
parser.add_argument('--temperature', type=float, default=0.8, help='< 1: safer, > 1: wilder')
parser.add_argument('--top_k', type=int, default=200)
parser.add_argument('--seed', type=int, default=1337)
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
checkpoint = torch.load(os.path.join(args.out_dir, 'ckpt.pt'), map_location=device, weights_only=False)
model = GPT(GPTConfig(**checkpoint['model_args']))
model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in checkpoint['model'].items()})
model.eval().to(device)

data_dir = os.path.join('data', checkpoint['config']['dataset'])
with open(os.path.join(data_dir, 'meta.pkl'), 'rb') as f:
    meta = pickle.load(f)
if 'tokenizer' in meta:
    tokenizer = Tokenizer.from_file(os.path.join(data_dir, meta['tokenizer']))
    encode = lambda s: tokenizer.encode(s).ids
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
    max_new_tokens = int(args.chars / meta['chars_per_token']['train'])
else:
    stoi, itos = meta['stoi'], meta['itos']
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda ids: ''.join(itos[i] for i in ids)
    max_new_tokens = args.chars

torch.manual_seed(args.seed)
x = torch.tensor(encode(args.start), dtype=torch.long, device=device)[None, ...]
os.makedirs(os.path.dirname(args.file) or '.', exist_ok=True)
with open(args.file, 'w', encoding='utf-8') as f, torch.no_grad(), torch.autocast(device, torch.bfloat16):
    for i in range(args.num_samples):
        y = model.generate(x, max_new_tokens, temperature=args.temperature, top_k=args.top_k)
        text = decode(y[0].tolist())[:len(args.start) + args.chars]
        # the last line is cut off mid-word, drop it
        text = text.rsplit('\n', 1)[0]
        f.write(text.strip('\n') + '\n\n---\n\n')
print(f'wrote {args.num_samples} samples to {args.file}')
