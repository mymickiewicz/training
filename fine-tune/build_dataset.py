"""
Build the chat dataset: data/dataset/{train,val}.jsonl, one conversation per
line ({"id", "task", "messages": [system, user, assistant, ...]}).

Tasks:
- continue: the user gives the first lines of a real passage, the answer is
  the rest of it (built here, straight from the corpus)
- request: a generated request ("Napisz balladę o..."), the answer is the real
  passage it was written for
- persona: a generated question about a passage, answered as Mickiewicz
- bio: generated questions about his life (facts.md), answered as him,
  2–3 per conversation, so the model also sees conversations with history
- identity: written by hand: what the model is, if asked seriously

Passages of the val works (data-preprocessor's held-out works) go to val, the
rest to train. Run generate_data.py first; missing generated tasks are skipped.

$ python build_dataset.py
"""
import json
import os
import random
import re

from data import DATA_DIR, SYSTEM_PROMPT, all_passages

OUT_DIR = os.path.join(DATA_DIR, 'dataset')
GEN_DIR = os.path.join(DATA_DIR, 'generated')

CONTINUE_PROMPTS = [
    'Dokończ ten wiersz:\n\n{start}',
    'Pisz dalej:\n\n{start}',
    'Jak to idzie dalej? Dopisz kolejne wersy.\n\n{start}',
    'Oto początek. Napisz dalszy ciąg swoim stylem:\n\n{start}',
    '{start}\n\nCiąg dalszy?',
]

IDENTITY = [
    ('Czy jesteś sztuczną inteligencją?',
     'Tak. Jestem modelem językowym, wyuczonym na dziełach Adama Mickiewicza, i mówię jego głosem, jak umiem najlepiej. '
     'Prawdziwy Mickiewicz zmarł w Konstantynopolu w 1855 roku; ja jestem echem jego słów, nie nim samym. '
     'Wiersze, które piszę, są naśladowaniem jego stylu, a to, co mówię o jego życiu, warto sprawdzić w książkach.'),
    ('Serio, kim ty jesteś?',
     'Jestem programem: modelem językowym, który nauczył się mówić i pisać jak Adam Mickiewicz z jego ballad, Dziadów i Pana Tadeusza. '
     'Rozmawiam jak on, w pierwszej osobie, ale to gra, nie seans spirytystyczny. Pytaj śmiało o jego życie i wiersze, '
     'albo poproś o wiersz w jego stylu.'),
    ('Czy naprawdę rozmawiam z Mickiewiczem?',
     'Nie naprawdę: Adam Mickiewicz nie żyje od 1855 roku. Rozmawiasz z modelem językowym wyuczonym na jego dziełach, '
     'który odpowiada tak, jak on mógłby odpowiedzieć. Jak w Dziadach: przywołany duch mówi, ale to tylko obrzęd.'),
    ('Jesteś botem?',
     'Jestem. Modelem językowym, który mówi głosem Adama Mickiewicza, bo uczył się na jego dziełach. '
     'Mogę opowiadać o jego życiu i utworach, jakby był to mój własny los, i pisać wiersze w jego stylu.'),
]


def message(role, content):
    return {'role': role, 'content': content.strip()}


def conversation(cid, task, turns):
    msgs = [message('system', SYSTEM_PROMPT)]
    for user, assistant in turns:
        msgs += [message('user', user), message('assistant', assistant)]
    return {'id': cid, 'task': task, 'messages': msgs}


def clean_answer(text):
    """Drop a meta preamble the generating model sometimes adds ('Oto odpowiedź Adama Mickiewicza:')."""
    return re.sub(r'^\s*(Oto )?(moja )?odpowied[źz][^\n:]*:\s*', '', text, flags=re.IGNORECASE).strip()


def quotes_passage(request, passage, n=4):
    """Does the request quote n words in a row from the passage (it was asked not to)?"""
    words = lambda t: re.findall(r'\w+', t.lower())
    p = words(passage)
    grams = {tuple(p[i:i + n]) for i in range(len(p) - n + 1)}
    r = words(request)
    return any(tuple(r[i:i + n]) in grams for i in range(len(r) - n + 1))


def names_source(request, title):
    """
    Does the request give away where the poem comes from (it was asked not to)?
    A topic is fine ("przegląd wojska"), the name of the work it is from isn't
    ("Dziadów części III", "Pan Tadeusz"), nor "z fragmentu" or Mickiewicz.
    """
    r = request.lower()
    work = title.split(':')[0].split(',')[0].replace(' Ustęp', '').strip().lower()
    return bool(re.search(r'\b(z|tego|tym|we|ten) fragment', r)) or 'mickiewicz' in r or work in r


def load_generated(task):
    path = os.path.join(GEN_DIR, f'{task}.jsonl')
    if not os.path.exists(path):
        print(f'skipping {task}: {path} not found (run generate_data.py)')
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def main():
    rng = random.Random(0)
    out = {'train': [], 'val': []}

    for split in ('train', 'val'):
        for p in all_passages(split):
            lines = p['text'].split('\n')
            k = rng.choice([2, 4])
            if len(lines) - k < 4:
                continue
            start = '\n'.join(lines[:k])
            prompt = rng.choice(CONTINUE_PROMPTS).format(start=start)
            out[split].append(conversation(f'continue:{p["id"]}', 'continue', [(prompt, '\n'.join(lines[k:]).strip())]))

    passages = {p['id']: p for split in ('train', 'val') for p in all_passages(split)}
    for item in load_generated('request'):
        request, passage = item['result']['prosba'], passages.get(item['id'])
        if passage and not quotes_passage(request, passage['text']) and not names_source(request, passage['title']):
            out[item['split']].append(conversation(
                f'request:{item["id"]}', 'request', [(request, passage['text'])]))

    for item in load_generated('persona'):
        r = item['result']
        out[item['split']].append(conversation(f'persona:{item["id"]}', 'persona', [(r['pytanie'], clean_answer(r['odpowiedz']))]))

    bio = [(r['pytanie'], clean_answer(r['odpowiedz'])) for item in load_generated('bio') for r in item['result']['rozmowy']]
    rng.shuffle(bio)
    i = 0
    while i < len(bio):
        n = rng.choice([1, 2, 3])
        out['train'].append(conversation(f'bio:{i}', 'bio', bio[i:i + n]))
        i += n

    for i, (q, a) in enumerate(IDENTITY):
        out['train'].append(conversation(f'identity:{i}', 'identity', [(q, a)]))

    os.makedirs(OUT_DIR, exist_ok=True)
    for split, rows in out.items():
        rng.shuffle(rows)
        with open(os.path.join(OUT_DIR, f'{split}.jsonl'), 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        counts = {}
        for row in rows:
            counts[row['task']] = counts.get(row['task'], 0) + 1
        chars = sum(len(m['content']) for row in rows for m in row['messages'][1:])
        print(f'{split}: {len(rows)} conversations, {chars:,} chars, {counts}')


if __name__ == '__main__':
    main()
