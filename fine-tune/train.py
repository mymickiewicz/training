"""
Fine-tune Bielik on the chat dataset with QLoRA (Unsloth).

The base model is loaded in 4 bits and frozen; only small LoRA matrices added
to every linear layer are trained (~1% of the parameters), so an 11B model
fits on a 24 GB GPU. The loss is computed on the assistant's answers only:
the model learns to answer like Mickiewicz, not to write the questions.

Saves the LoRA adapter to out/<name>/ and the log to runs/<name>.log. Evaluates and saves a
checkpoint --evals times per epoch and ends with the best one (lowest val
loss): with 2 epochs the val loss rose in the second one (overfitting). Run
the same command again after a crash to continue from the last checkpoint.

$ python train.py                     # Bielik-11B-v3.2-Instruct, 1 epoch
$ python train.py --name r16 --rank 16 --epochs 1
"""
import argparse
import json
import os
import sys

from unsloth import FastLanguageModel  # noqa: I001 (must be imported before transformers)

import torch
from datasets import Dataset
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, TrainerCallback

HERE = os.path.dirname(__file__)
DATASET_DIR = os.path.join(HERE, 'data', 'dataset')

# Bielik's chat template adds a ~1000-token system prompt of its own (general
# assistant rules) unless this is off; the persona has its own system prompt
CHAT_TEMPLATE_KWARGS = {'provider_system_prompt': False}

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='speakleash/Bielik-11B-v3.2-Instruct')
parser.add_argument('--name', default='bielik-mickiewicz')
parser.add_argument('--epochs', type=float, default=1)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--rank', type=int, default=32)
parser.add_argument('--batch_size', type=int, default=4)
parser.add_argument('--grad_accum', type=int, default=4)
parser.add_argument('--max_len', type=int, default=2048)
parser.add_argument('--limit', type=int, help='use only this many train conversations (for testing)')
parser.add_argument('--evals', type=int, default=8, help='evaluations (and checkpoints) per epoch')
args = parser.parse_args()

out_dir = os.path.join(HERE, 'out', args.name)
os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
# a checkpoint from an interrupted run (a crash): continue from it rather than start over
resume = os.path.isdir(out_dir) and any(d.startswith('checkpoint-') for d in os.listdir(out_dir))
log = open(os.path.join(HERE, 'runs', f'{args.name}.log'), 'a' if resume else 'w', encoding='utf-8')
log.write(f'$ python train.py {" ".join(sys.argv[1:])}\n')


def say(*parts):
    line = ' '.join(str(p) for p in parts)
    print(line, flush=True)
    log.write(line + '\n')
    log.flush()


model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=args.model,
    max_seq_length=args.max_len,
    load_in_4bit=True,
    dtype=None,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=args.rank,
    lora_alpha=args.rank,
    lora_dropout=0,
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    bias='none',
    use_gradient_checkpointing='unsloth',
    random_state=0,
)


def load(split):
    with open(os.path.join(DATASET_DIR, f'{split}.jsonl'), encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    return rows[:args.limit] if split == 'train' and args.limit else rows


def tokenize(row):
    enc = tokenizer.apply_chat_template(
        row['messages'], tokenize=True, return_dict=True, return_assistant_tokens_mask=True, **CHAT_TEMPLATE_KWARGS,
    )
    ids, mask = enc['input_ids'][:args.max_len], enc['assistant_masks'][:args.max_len]
    return {'input_ids': ids, 'attention_mask': [1] * len(ids), 'labels': [t if m else -100 for t, m in zip(ids, mask)]}


data = {}
for split in ('train', 'val'):
    rows = load(split)
    data[split] = Dataset.from_list([tokenize(r) for r in rows])
    n_tokens = sum(len(x) for x in data[split]['input_ids'])
    n_trained = sum(sum(1 for t in x if t != -100) for x in data[split]['labels'])
    say(f'{split}: {len(rows)} conversations, {n_tokens:,} tokens, {n_trained:,} trained on (assistant answers)')
    assert n_trained > 0, 'no assistant tokens found: does the chat template have {% generation %} markers?'

example = data['train'][0]
say('example, trained-on part:', repr(tokenizer.decode([t for t in example['labels'] if t != -100])[:300]))


class LogCallback(TrainerCallback):
    def on_log(self, _args, state, _control, logs=None, **_kwargs):
        say(f'step {state.global_step}:', json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in (logs or {}).items()}))


steps_per_epoch = len(data['train']) // (args.batch_size * args.grad_accum)
eval_steps = max(1, steps_per_epoch // args.evals)
trainer = Trainer(
    model=model,
    train_dataset=data['train'],
    eval_dataset=data['val'],
    data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    callbacks=[LogCallback()],
    args=TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type='cosine',
        warmup_steps=min(20, max(1, steps_per_epoch // 5)),
        optim='adamw_8bit',
        bf16=True,
        logging_steps=10,
        eval_strategy='steps',
        eval_steps=eval_steps,
        # a checkpoint at every evaluation: to resume after a crash, and to end with the best one
        save_strategy='steps',
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        report_to='none',
        seed=0,
    ),
)

say(f'GPU: {torch.cuda.get_device_name(0)}, {steps_per_epoch} steps per epoch')
if resume:
    say('resuming from the last checkpoint in', out_dir)
else:
    say('eval before training:', json.dumps(trainer.evaluate()))
trainer.train(resume_from_checkpoint=resume or None)
say(f'best checkpoint: {trainer.state.best_model_checkpoint} (val loss {trainer.state.best_metric:.4f})')
say('final eval (best model):', json.dumps(trainer.evaluate()))
model.save_pretrained(out_dir)
tokenizer.save_pretrained(out_dir)
say(f'saved the LoRA adapter to {out_dir}')
