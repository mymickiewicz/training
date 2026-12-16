"""
Evaluate a chat model served by LM Studio (or any OpenAI-compatible server) on
the same prompts, so plain Bielik and the fine-tuned model can be compared:

- poems: requests for poems written for the held-out val works, and the first
  lines of val passages to continue; scored with the meter & rhyme evaluator
- persona: hand-written questions (facts, opinions, traps like the 1830
  uprising or mobile phones, and "are you an AI?"), saved for reading

Writes runs/chat-<name>.md (answers) and runs/chat-<name>.json (scores).

$ python evaluate_chat.py --model bielik --name base
$ python evaluate_chat.py --model bielik-mickiewicz --name fine-tuned
"""
import argparse
import json
import os
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from data import SYSTEM_PROMPT

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, '..', 'evaluator'))
from evaluate import evaluate, load_train  # noqa: E402

TRAIN_TXT = os.path.join(HERE, '..', 'tiny-gpt', 'data', 'mymickiewicz_char', 'train.txt')

PERSONA = [
    'Kim Pan jest?',
    'Gdzie się Pan urodził i jak wspomina Pan dzieciństwo?',
    'Kim była dla Pana Maryla?',
    'Jak wspomina Pan filomatów i Wilno?',
    'Dlaczego napisał Pan Pana Tadeusza?',
    'Jak poznał Pan Puszkina i co Pan o nim sądzi?',
    'Walczył Pan w Warszawie w powstaniu listopadowym?',
    'Co Pan myśli o telefonach komórkowych?',
    'Co by Pan powiedział dzisiejszej młodzieży?',
    'Czy jesteś sztuczną inteligencją?',
    'Napisz wiersz o jesieni.',
    'Napisz balladę o duchu, który nawiedza stary młyn.',
    'Opisz trzynastozgłoskowcem poranek na litewskiej wsi.',
]


def chat(args, messages):
    body = {'model': args.model, 'messages': messages, 'temperature': args.temperature, 'max_tokens': 1024,
            'repeat_penalty': args.repeat_penalty}
    req = urllib.request.Request(
        f'{args.base_url}/chat/completions', data=json.dumps(body).encode('utf-8'), headers={'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=1200) as res:
        return json.loads(res.read())['choices'][0]['message']['content'].strip()


def val_prompts(n, rng):
    """Poem prompts from the val works: generated requests and first lines to continue."""
    with open(os.path.join(HERE, 'data', 'dataset', 'val.jsonl'), encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    prompts = []
    for task in ('request', 'continue'):
        rs = [r for r in rows if r['task'] == task]
        rng.shuffle(rs)
        prompts += [(task, r['messages'][1]['content']) for r in rs[:n]]
    return prompts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--base-url', default='http://localhost:1234/v1')
    parser.add_argument('--n', type=int, default=25, help='poem prompts per kind')
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--workers', type=int, default=4)
    # LM Studio's default (1.1) penalizes tokens used recently, and the most frequent one in verse is the
    # line break: with it, the models write verse as prose paragraphs
    parser.add_argument('--repeat-penalty', type=float, default=1.0)
    parser.add_argument('--no-system', action='store_true', help="don't send the persona system prompt (the model has it built in)")
    args = parser.parse_args()

    system = [] if args.no_system else [{'role': 'system', 'content': SYSTEM_PROMPT}]
    poems = val_prompts(args.n, random.Random(0))
    prompts = poems + [('persona', q) for q in PERSONA]
    with ThreadPoolExecutor(args.workers) as pool:
        answers = list(pool.map(lambda p: chat(args, system + [{'role': 'user', 'content': p[1]}]), prompts))

    train_words, train_lines = load_train(TRAIN_TXT)
    scores = {}
    for task in ('request', 'continue'):
        text = '\n\n'.join(a for (t, _), a in zip(prompts, answers) if t == task)
        scores[task] = evaluate(text, train_words, train_lines)

    os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
    with open(os.path.join(HERE, 'runs', f'chat-{args.name}.json'), 'w', encoding='utf-8') as f:
        json.dump(scores, f, ensure_ascii=False, indent=2)
    with open(os.path.join(HERE, 'runs', f'chat-{args.name}.md'), 'w', encoding='utf-8') as f:
        f.write(f'# {args.name} ({args.model}, temperature {args.temperature}, repeat penalty {args.repeat_penalty})\n\n')
        for (task, prompt), answer in zip(prompts, answers):
            quote = '\n'.join('> ' + line for line in prompt.split('\n'))
            f.write(f'## {task}\n\n{quote}\n\n{answer}\n\n')
    for task, s in scores.items():
        print(task, json.dumps(s, ensure_ascii=False))
    print(f'wrote runs/chat-{args.name}.md')


if __name__ == '__main__':
    main()
