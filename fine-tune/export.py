"""
Export the fine-tuned model for LM Studio: merge the LoRA adapter into the
base model, convert it to GGUF with llama.cpp and put it where LM Studio finds
it.

The chat template is changed so the model works as Mickiewicz out of the box:
- Bielik's own ~1000-token system prompt is off by default (as in training)
- without a system message, the persona's one (data.SYSTEM_PROMPT) is used

Needs a llama.cpp checkout for its convert script (cloned to llama.cpp/ if
missing).

$ python export.py                  # out/bielik-mickiewicz → Q8_0 GGUF in LM Studio
$ python export.py --outtype bf16
"""
import argparse
import os
import subprocess
import sys

from data import SYSTEM_PROMPT

HERE = os.path.dirname(__file__)
LLAMA_CPP = os.path.join(HERE, 'llama.cpp')

parser = argparse.ArgumentParser()
parser.add_argument('--name', default='bielik-mickiewicz')
parser.add_argument('--outtype', default='q8_0', help='q8_0 (12 GB), bf16 (22 GB) or f16')
parser.add_argument('--lmstudio-dir', default=os.path.expanduser('~/.lmstudio/models/mymickiewicz'))
args = parser.parse_args()

adapter_dir = os.path.join(HERE, 'out', args.name)
merged_dir = os.path.join(HERE, 'out', f'{args.name}-merged')


def patch_template(path):
    """Patch the chat template; safe to run again on a patched one."""
    with open(path, encoding='utf-8') as f:
        t = f.read()
    replacements = [
        ('{%- set provider_system_prompt = provider_system_prompt if provider_system_prompt is defined else true %}',
         '{%- set provider_system_prompt = provider_system_prompt if provider_system_prompt is defined else false %}'),
        ('{%- else %}\n    {%- set loop_messages = messages %}\n{%- endif %}',
         '{%- else %}\n    {%- set user_system_message = ' + repr(SYSTEM_PROMPT) + ' %}\n'
         '    {%- set loop_messages = messages %}\n{%- endif %}'),
        # LM Studio's chat sends an empty system message when the system prompt box is empty
        ('    {%- set loop_messages = messages %}\n{%- endif %}\n',
         '    {%- set loop_messages = messages %}\n{%- endif %}\n'
         '{%- if user_system_message is string and user_system_message | trim == "" %}\n'
         '    {%- set user_system_message = ' + repr(SYSTEM_PROMPT) + ' %}\n{%- endif %}\n'),
    ]
    for old, new in replacements:
        if new in t:
            continue
        assert t.count(old) == 1, f'chat template changed, could not patch: {old[:60]}...'
        t = t.replace(old, new)
    # llama.cpp's template engine (LM Studio) doesn't know the \\u escape: write the zero-width space itself,
    # as SpeakLeash's own GGUF does
    t = t.replace('\\u200b', '\u200b')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(t)


# 1. merge
if not os.path.exists(os.path.join(merged_dir, 'config.json')):
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(model_name=adapter_dir, load_in_4bit=True, dtype=None)  # merged from the original 16-bit weights, shard by shard
    model.save_pretrained_merged(merged_dir, tokenizer, save_method='merged_16bit')

# 2. chat template
template = os.path.join(merged_dir, 'chat_template.jinja')
patch_template(template)
print(f'patched {template}')

# 3. convert
if not os.path.exists(LLAMA_CPP):
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/ggml-org/llama.cpp', LLAMA_CPP], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-e', os.path.join(LLAMA_CPP, 'gguf-py')], check=True)
out_dir = os.path.join(args.lmstudio_dir, f'{args.name}-GGUF')
os.makedirs(out_dir, exist_ok=True)
gguf = os.path.join(out_dir, f'{args.name}.{args.outtype.upper()}.gguf')
subprocess.run([sys.executable, os.path.join(LLAMA_CPP, 'convert_hf_to_gguf.py'), merged_dir,
                '--outtype', args.outtype, '--outfile', gguf], check=True)
print(f'wrote {gguf}: load it in LM Studio as {args.name}')
