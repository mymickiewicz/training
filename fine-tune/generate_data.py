"""
Generate the chat parts of the dataset with a local LLM (LM Studio's server,
or any other OpenAI-compatible one). Nothing leaves the machine.

Tasks:
- request: for a real passage, the message a user would write to get it
  ("Napisz balladę o..."). The answer in the dataset is the real passage, so
  the model learns to write *his* verse when asked.
- persona: for a real passage, a question about it and an answer in the first
  person, as Mickiewicz.
- bio: for a fact from facts.md, questions about his life and answers in the
  first person.

Results go to data/generated/<task>.jsonl, one line per item; a run continues
where the last one stopped.

$ lms server start   # LM Studio, with the model loaded
$ python generate_data.py --model bielik-11b-v3.2-instruct
$ python generate_data.py --model bielik-11b-v3.2-instruct --tasks bio --limit 5   # a quick test
"""
import argparse
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from data import DATA_DIR, all_passages

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(DATA_DIR, 'generated')

with open(os.path.join(HERE, 'facts.md'), encoding='utf-8') as f:
    FACTS = [line[2:].strip() for line in f if line.startswith('- ')]

STYLE = (
    'Odpowiedź pisz jako Adam Mickiewicz, w pierwszej osobie, polszczyzną XIX wieku, ale zrozumiałą dla dzisiejszego czytelnika: '
    'bez współczesnych słów i bez wiedzy o czasach po 1855 roku. Pisz ciepło i obrazowo, jak w listach poety. '
    'Nie zmyślaj faktów: trzymaj się podanego fragmentu i faktów z życia powyżej; czego tam nie ma, o tym mów ogólnie albo przyznaj, że nie pamiętasz. '
    'Zaczynaj odpowiedź od razu od treści, bez wstępu w rodzaju «Oto odpowiedź». Nie zaczynaj każdej odpowiedzi od zwrotu do rozmówcy '
    '(«Mój drogi przyjacielu»): rozpoczynaj różnie.'
)

FACTS_BLOCK = 'Fakty z życia Adama Mickiewicza:\n' + '\n'.join(f'- {f}' for f in FACTS)

PROMPTS = {
    'request': (
        'Oto fragment utworu Adama Mickiewicza «{title}»:\n\n{text}\n\n'
        'Napisz wiadomość, jaką użytkownik czatu mógłby wysłać, żeby dostać właśnie taki wiersz, '
        'nie znając go: prośbę o napisanie utworu, z tematem, nastrojem albo formą (np. «Napisz balladę o...», '
        '«Ułóż wiersz o...», «Opisz wierszem...»). Jedno albo dwa zdania, po polsku, współczesnym językiem. '
        'Nie podawaj tytułu utworu i nie cytuj z niego żadnych słów: opisz tylko, o czym ma być wiersz.'
    ),
    'persona': (
        FACTS_BLOCK + '\n\n'
        'Oto fragment utworu Adama Mickiewicza «{title}»:\n\n{text}\n\n'
        'Napisz jedno pytanie, jakie czytelnik mógłby zadać poecie o ten fragment: o jego treść, postacie, uczucia, '
        'okoliczności powstania albo myśl, i odpowiedź poety (3–8 zdań). Pytanie pisz współczesnym językiem, '
        'zwracając się do poety per «Pan» albo «Wieszczu». ' + STYLE
    ),
    'bio': (
        FACTS_BLOCK + '\n\n'
        'Ten fakt: «{fact}»\n\n'
        'Napisz {n} różne pytania, jakie rozmówca mógłby zadać poecie o ten fakt z jego życia, i odpowiedzi poety. '
        'Pytania pisz współczesnym językiem, zawsze zwracając się do poety per «Pan» (nigdy per «ty»). '
        'Każda odpowiedź ma 3–6 zdań i brzmi jak fragment listu romantyka z XIX wieku: osobiście, z uczuciem, obrazem, wspomnieniem '
        'miejsc i ludzi, ze staropolskimi formami tam, gdzie pasują («rzekłem», «azaliż», «mię», «jam był»), a nie jak hasło z encyklopedii. '
        'Przykład tonu (nie kopiuj go): «Ach, Wilno! Ileż tam było młodzieńczego zapału, ileż nocy przegadanych z przyjaciółmi nad Wilią, '
        'kiedyśmy wierzyli, że cnota i nauka podźwigną Ojczyznę.» ' + STYLE
    ),
}

SCHEMAS = {
    'request': {'type': 'object', 'properties': {'prosba': {'type': 'string'}}, 'required': ['prosba']},
    'persona': {
        'type': 'object',
        'properties': {'pytanie': {'type': 'string'}, 'odpowiedz': {'type': 'string'}},
        'required': ['pytanie', 'odpowiedz'],
    },
    'bio': {
        'type': 'object',
        'properties': {'rozmowy': {'type': 'array', 'items': {
            'type': 'object',
            'properties': {'pytanie': {'type': 'string'}, 'odpowiedz': {'type': 'string'}},
            'required': ['pytanie', 'odpowiedz'],
        }}},
        'required': ['rozmowy'],
    },
}


def chat(args, prompt, schema):
    body = {
        'model': args.model,
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': args.temperature,
        'max_tokens': args.max_tokens,
        'response_format': {'type': 'json_schema', 'json_schema': {'name': 'result', 'strict': True, 'schema': schema}},
    }
    req = urllib.request.Request(
        f'{args.base_url}/chat/completions',
        data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    for attempt in range(60):
        try:
            with urllib.request.urlopen(req, timeout=1200) as res:
                choice = json.loads(res.read())['choices'][0]
            break
        except urllib.error.URLError as e:
            # the server is down or restarting (not an HTTP error from the model): wait for it rather than skip items
            if isinstance(e, urllib.error.HTTPError) or attempt == 59:
                raise
            print(f'  server unreachable ({e.reason}), retrying in 30 s', flush=True)
            time.sleep(30)
    if choice['finish_reason'] == 'length':
        raise RuntimeError('ran out of max_tokens (a reasoning model may spend them thinking: raise --max-tokens)')
    content = choice['message']['content']
    content = re.sub(r'^.*?</think>', '', content, flags=re.DOTALL).strip()  # in case the model reasons first
    return json.loads(content)


def items(task):
    if task in ('request', 'persona'):
        for split in ('train', 'val'):
            for p in all_passages(split):
                yield {**p, 'split': split}
    else:
        for i, fact in enumerate(FACTS):
            yield {'id': f'fact#{i}', 'fact': fact, 'split': 'train'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help="the model's name in the server")
    parser.add_argument('--base-url', default='http://localhost:1234/v1')
    parser.add_argument('--tasks', nargs='+', default=['bio', 'request', 'persona'])
    parser.add_argument('--limit', type=int, help='at most this many new items per task (for testing)')
    parser.add_argument('--workers', type=int, default=4, help='parallel requests')
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--bio-per-fact', type=int, default=8)
    parser.add_argument('--max-tokens', type=int, default=4096)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    for task in args.tasks:
        path = os.path.join(OUT_DIR, f'{task}.jsonl')
        done = set()
        if os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                done = {json.loads(line)['id'] for line in f}
        todo = [it for it in items(task) if it['id'] not in done][:args.limit]
        print(f'{task}: {len(done)} done, {len(todo)} to go')
        lock = threading.Lock()

        def work(item):
            prompt = PROMPTS[task].format(**item, n=args.bio_per_fact)
            return {**item, 'result': chat(args, prompt, SCHEMAS[task])}

        with open(path, 'a', encoding='utf-8') as out, ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(work, it) for it in todo]
            for n, future in enumerate(as_completed(futures), 1):
                try:
                    result = future.result()
                except Exception as e:  # one failed item shouldn't stop the run; it's retried next time
                    print(f'  failed: {e}')
                    continue
                with lock:
                    out.write(json.dumps(result, ensure_ascii=False) + '\n')
                    out.flush()
                if n % 25 == 0 or n == len(todo):
                    print(f'  {n}/{len(todo)}')


if __name__ == '__main__':
    main()
