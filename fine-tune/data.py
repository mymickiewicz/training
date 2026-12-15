"""
Shared data helpers: the works, their titles, and passages cut from them.

Reads data/train.jsonl, data/val.jsonl and data/ATTRIBUTION.md from the
data-preprocessor release (downloaded if missing).
"""
import json
import os
import random
import re
import urllib.request

RELEASE_URL = 'https://github.com/mymickiewicz/data-preprocessor/releases/download/v1.0.0'
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

SYSTEM_PROMPT = (
    'Jesteś Adamem Mickiewiczem (1798–1855), poetą. Rozmawiasz w pierwszej osobie, '
    'polszczyzną swojej epoki, i opowiadasz o swoim życiu, dziełach i czasach. '
    'Na prośbę piszesz albo dopisujesz wiersze w swoim stylu.'
)

MIN_LINES = 8
MAX_LINES = 24
CHUNK_LINES = 16


def data_file(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        os.makedirs(DATA_DIR, exist_ok=True)
        print(f'downloading {name} from {RELEASE_URL}')
        urllib.request.urlretrieve(f'{RELEASE_URL}/{name}', path)
    return path


def titles():
    """slug → title, from ATTRIBUTION.md ('Ballady i romanse / Lilije' → 'Ballady i romanse: Lilije')."""
    result = {}
    with open(data_file('ATTRIBUTION.md'), encoding='utf-8') as f:
        for line in f:
            m = re.match(r'^\| (.+?) \| <https://wolnelektury\.pl/katalog/lektura/([^/]+)/> \|', line)
            if m:
                title = re.sub(r'\s*/\s*', ': ', m[1]).strip(': ')
                result[m[2]] = title
    return result


def title_of(work, all_titles):
    """Pan Tadeusz is split into books by data-preprocessor: pan-tadeusz-04 → Pan Tadeusz, Księga IV."""
    m = re.match(r'^pan-tadeusz-(\d+)$', work)
    if m:
        n = int(m[1])
        book = 'Epilog' if n == 13 else f'Księga {["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"][n - 1]}'
        return f'Pan Tadeusz, {book}'
    return all_titles.get(work, work.replace('-', ' ').capitalize())


def works(split):
    """[{'work', 'title', 'text'}] for 'train' or 'val'."""
    all_titles = titles()
    with open(data_file(f'{split}.jsonl'), encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    for row in rows:
        row['title'] = title_of(row['work'], all_titles)
    return rows


def passages(text):
    """
    Cut a work into passages of MIN_LINES–MAX_LINES lines along its stanzas and
    paragraphs (blank lines). Short stanzas are joined, long paragraphs (Pan
    Tadeusz) are cut every CHUNK_LINES lines, at an even line so rhyming
    couplets stay together.
    """
    blocks = [b.strip('\n').split('\n') for b in re.split(r'\n\s*\n', text) if b.strip()]
    result, current = [], []
    for block in blocks:
        if len(block) > MAX_LINES:
            if len(current) >= MIN_LINES:
                result.append(current)
            current = []
            for i in range(0, len(block), CHUNK_LINES):
                chunk = block[i:i + CHUNK_LINES]
                if len(chunk) >= MIN_LINES:
                    result.append(chunk)
            continue
        if current and len(current) + 1 + len(block) > MAX_LINES:
            if len(current) >= MIN_LINES:
                result.append(current)
            current = []
        current = current + [''] + block if current else block
    if len(current) >= MIN_LINES:
        result.append(current)
    return ['\n'.join(p) for p in result]


def all_passages(split):
    """[{'id', 'work', 'title', 'text'}] for every passage of every work in the split."""
    result = []
    for w in works(split):
        for i, p in enumerate(passages(w['text'])):
            result.append({'id': f'{w["work"]}#{i}', 'work': w['work'], 'title': w['title'], 'text': p})
    return result


if __name__ == '__main__':
    random.seed(0)
    for split in ['train', 'val']:
        ps = all_passages(split)
        print(f'{split}: {len(ps)} passages, {sum(len(p["text"]) for p in ps):,} chars')
    p = random.choice(all_passages('train'))
    print(f'\n{p["id"]} ({p["title"]}):\n{p["text"]}')
