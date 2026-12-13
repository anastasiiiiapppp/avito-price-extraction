"""Подготовка данных и общие функции"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
from sklearn.model_selection import StratifiedGroupKFold
import re
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize


# Данные, метрика и извлечение QA-кандидатов
VERTICALS = ('Goods', 'Realty', 'Services', 'Transport')


def data_file(root, split):
    root = Path(root)
    src = root / (split + '.csv')
    if not src.exists():
        options = list(root.glob(split + '(*).csv'))
        if len(options) != 1:
            raise FileNotFoundError(f'Нужен один файл {src}')
        src = options[0]
    return src


def read_split(root, split):
    df = pd.read_csv(data_file(root, split), dtype=str, keep_default_na=False)
    if split != 'train' and not df.chat_id.is_unique:
        raise ValueError(f'Повторяющийся chat_id в {split}')
    if not set(df.vertical) <= set(VERTICALS) or df.chat_id.eq('').any():
        raise ValueError('Проверьте вертикали и идентификаторы')
    return prepare(df)


def prepare(df):
    df = df.reset_index(drop=True).copy()
    contexts, ranges = [], []
    for row in df.itertuples(index=False):
        text = f'Категория: {row.vertical}\n'
        buyer = []
        for m in json.loads(row.payload):
            if type(m['side']) is not bool:
                raise ValueError('side должен быть булевым значением')
            text += 'Продавец: ' if m['side'] else 'Покупатель: '
            if not m['side']:
                buyer.append((len(text), len(text) + len(m['text'])))
            text += m['text'] + '\n'
        contexts.append(text)
        ranges.append(buyer)
    df['context'], df['buyer_ranges'] = contexts, ranges
    return df


def stats(df, pred):
    y = df.target.to_numpy()
    p = np.asarray(pred, object)
    if p.shape != y.shape:
        raise ValueError('Проверьте количество строк')
    out = {}
    for v in VERTICALS:
        mask = df.vertical.to_numpy() == v
        correct = (p == y) & (y != 'NONE')
        c = int(sum(mask & correct))
        t = int(sum(mask & (y != 'NONE')))
        n = int(sum(mask & (p != 'NONE')))
        fp = int(sum(mask & (y == 'NONE') & (p != 'NONE')))
        fn = int(sum(mask & (y != 'NONE') & (p == 'NONE')))
        out[v] = [n, t, c, fp, fn, t - c - fn, 2 * c / max(n + t, 1)]
    return pd.DataFrame.from_dict(out, orient='index', columns=['P', 'T', 'C', 'FP', 'FN', 'Wrong', 'F1'])


def metric(df, pred):
    a = stats(df, pred).F1
    return pd.concat([a, pd.Series({'Macro-F1':a.mean()})])


def validate(test, out):
    if list(out.columns) != ['chat_id', 'target_price'] or len(out) != len(test):
        raise ValueError('Неверные столбцы или число строк')
    if not out.chat_id.is_unique or out.chat_id.tolist() != test.chat_id.tolist():
        raise ValueError('Неверные ID или порядок')
    for i, (p, r) in enumerate(zip(out.target_price, test.itertuples(index=False))):
        if not isinstance(p, str) or not p or p != p.strip():
            raise ValueError(f'Пустая цена или внешние пробелы, строка {i}')
        if p != 'NONE' and not any(p in m['text'] for m in json.loads(r.payload) if not m['side']):
            raise ValueError(f'Нет точного текста у покупателя, строка {i}')


def write_answer(test, pred, path):
    path = Path(path)
    out = pd.DataFrame({'chat_id':test.chat_id.to_numpy(), 'target_price':np.asarray(pred, object)})
    validate(test, out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, mode='x', index=False, encoding='utf-8', lineterminator='\n')
    check = pd.read_csv(path, dtype=str, keep_default_na=False)
    validate(test, check)
    if check.to_numpy().tolist() != out.to_numpy().tolist():
        raise ValueError('Изменения после чтения CSV')


def load_windows(path, df):
    result = []
    with np.load(path, allow_pickle=False) as z:
        if 'ids' in z and z['ids'].tolist() != df.chat_id.tolist():
            raise ValueError('Нарушен порядок диалогов в кэше')
        for k in ('r', 'x'):
            a = z[k]
            if a.ndim != 2 or a.shape[1] != 6 or not len(a) or not np.isfinite(a).all() or (a[:, :4] != a[:, :4].astype(int)).any():
                raise ValueError('Неверная матрица логитов')
            windows = [[] for _ in range(len(df))]
            boundaries = np.flatnonzero((a[1:, :2] != a[:-1, :2]).any(axis=1)) + 1
            for block in np.split(a, boundaries):
                i, j = map(int, block[0, :2])
                offsets = block[:, 2:4].astype(np.int64)
                if (not 0 <= i < len(df) or len(windows[i]) != j or len(block) > 384 or
                    (block[0, 2:] != 0).any() or offsets.min() < 0 or (offsets[:, 1] < offsets[:, 0]).any()
                    or offsets.max() > len(df.context.iat[i])):
                    raise ValueError('Кэш и CSV не согласованы')
                windows[i].append((offsets, block[:, 4].copy(), block[:, 5].copy()))
            if not all(windows):
                raise ValueError('Отсутствуют окна')
            result.append(windows)
    return tuple(result)


def save_windows(path, df, rw, xw):
    arrays = {'ids':np.asarray(df.chat_id.tolist(), dtype=str)}
    for k, rows in [('r', rw), ('x', xw)]:
        arrays[k] = np.vstack([np.column_stack((np.full(len(s), i), np.full(len(s), j), o, s, e))
                            for i, ws in enumerate(rows) for j, (o, s, e) in enumerate(ws)]).astype('float32')
    with Path(path).open('xb') as f:
        np.savez_compressed(f, **arrays)


def top_candidates(context, ranges, windows, k=12):
    candidates = {}

    for offsets, s, e in windows:
        for left, right in ranges:
            valid = np.flatnonzero(
                (offsets[:, 0] >= left) &
                (offsets[:, 1] <= right) &
                (offsets[:, 1] > offsets[:, 0])
            )

            if len(valid) == 0:
                continue

            scores = s[valid][:, None] + e[valid][None, :]
            lengths = valid[None, :] - valid[:, None]

            scores[
                (lengths < 0) | (lengths >= 32)
            ] = -np.inf

            flat = scores.ravel()
            count = min(k * 3, len(flat))

            indices = np.argpartition(flat, -count)[-count:]

            for idx in indices:
                if not np.isfinite(flat[idx]):
                    continue

                a, b = np.unravel_index(idx, scores.shape)

                start = offsets[valid[a], 0]
                end = offsets[valid[b], 1]

                text = context[start:end]

                if not text or text != text.strip() or text == 'NONE':
                    continue

                candidates[text] = max(
                    candidates.get(text, -np.inf),
                    float(flat[idx])
                )

    return dict(
        sorted(
            candidates.items(),
            key=lambda x: x[1],
            reverse=True
        )[:k]
    )


def score_candidate(text, context, ranges, windows):
    best = -np.inf

    for left, right in ranges:
        start = context.find(text, left, right)

        while start != -1:
            end = start + len(text)

            for offsets, s, e in windows:
                valid = offsets[:, 1] > offsets[:, 0]

                a = np.flatnonzero(
                    valid & (offsets[:, 0] == start)
                )

                b = np.flatnonzero(
                    valid & (offsets[:, 1] == end)
                )

                for i in a:
                    for j in b:
                        if 0 <= j - i < 32:
                            best = max(
                                best,
                                float(s[i] + e[j])
                            )

            start = context.find(text, start + 1, right)

    return best


def make_base(df, rw, xw):
    if len(rw) != len(df) or len(xw) != len(df):
        raise ValueError('Размеры кэша и CSV не совпадают')
    rows = []
    for row, wr, wx in zip(df.itertuples(index=False), rw, xw):
        context, ranges = row.context, row.buyer_ranges
        r = top_candidates(context, ranges, wr)
        x = top_candidates(context, ranges, wx)
        mr, mx = max(r.values(), default=-20.), max(x.values(), default=-20.)
        joint = {}
        for c in sorted(r.keys() | x.keys()):
            a = score_candidate(c, context, ranges, wr)
            b = score_candidate(c, context, ranges, wx)
            if not np.isfinite(a):
                a = min(0., mr)
            if not np.isfinite(b):
                b = min(0., mx)
            w = 2 / 3
            joint[c] = (a, b, w * a + (1 - w) * b)
        cand = max(joint, key=lambda t:joint[t][2], default='NONE')
        score = joint[cand][2] if joint else -np.inf
        rows.append(dict(union=joint, cand=cand, m=score,
                         guess=cand if score > 0 else 'NONE', rm=mr, xm=mx,
                         r=next(iter(r), 'NONE'), x=next(iter(x), 'NONE')))
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


# Токенизация и разметка
def occurrences(context, ranges, target):
    if target == 'NONE':
        return []
    if not target:
        raise ValueError('Пустой target')
    matches = []
    for left, right in ranges:
        a = context.find(target, left, right)
        while a != -1:
            b = a + len(target)
            matches.append((a, b))
            a = context.find(target, a + 1, right)
    return matches


def labels(offsets, spans):
    starts, ends = defaultdict(list), defaultdict(list)
    for j, (a, b) in enumerate(offsets):
        if b <= a:
            continue
        starts[a].append(j)
        ends[b].append(j)
    for a, b in spans:
        if not starts[a] or not ends[b]:
            continue
        s, e = starts[a][-1], ends[b][-1]
        if 0 <= e - s < 32:
            return [(s, e)]
    return [(0, 0)]


def tokenize(df, tok, training=False):
    if not tok.is_fast or tok.padding_side != 'right':
        raise ValueError('Нужен fast-токенизатор с правым padding')
    features = []
    coverage = set()
    for begin in range(0, len(df), 128):
        part = df.iloc[begin:begin + 128]
        enc = tok(part.context.tolist(), max_length=384, stride=96, truncation=True,
                  return_overflowing_tokens=True, return_offsets_mapping=True)
        chunk = []
        spans = []
        if training:
            spans = [occurrences(r.context, r.buyer_ranges, r.target)
                     for r in part.itertuples()]
        for n, local in enumerate(enc['overflow_to_sample_mapping']):
            i = begin + local
            offsets = enc['offset_mapping'][n]
            x = {k: enc[k][n] for k in tok.model_input_names if k in enc}
            if x['input_ids'][0] != tok.cls_token_id:
                raise ValueError('Нулевой токен не CLS')
            f = {'row': i, 'x': x}
            if training:
                f['pairs'] = labels(offsets, spans[local])
                if f['pairs'][0] != (0, 0):
                    coverage.add(i)
            else:
                f['offsets'] = offsets
            chunk.append(f)
        for f in chunk:
            i = f['row']
            if not training or df.target.iat[i] == 'NONE' or i in coverage:
                features.append(f)
    if training:
        print('Представимые ответы', len(coverage), 'из', int(df.target.ne('NONE').sum()))
    print('Окон', len(features))
    return features


# Групповое разбиение
def key(payload):
    return tuple((m['side'],' '.join(m['text'].casefold().split())) for m in json.loads(payload))


def group_ids(df):
    parent=list(range(len(df)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    ids,texts={},{}
    for i,r in enumerate(df.itertuples(index=False)):
        for store,k in [(ids,r.chat_id),(texts,key(r.payload))]:
            if k in store:
                parent[find(i)]=find(store[k])
            else:
                store[k]=i
    return np.array([find(i) for i in range(len(df))])


def choice_split(train):
    """Воспроизводит исходное разбиение Choice"""
    ids=group_ids(train)
    _,g=np.unique(ids,return_inverse=True)
    order=np.random.RandomState(2027).permutation(g.max()+1)
    shuffled=np.argsort(order)[g]
    strata=train.vertical+'_'+train.target.ne('NONE').astype(str)
    cv=StratifiedGroupKFold(n_splits=5,shuffle=False)
    _,rows=next(cv.split(train,strata,shuffled))
    # Сохраняем исходное соответствие номеров групп после перестановки
    hold=np.isin(g,shuffled[rows])
    a,b=np.flatnonzero(~hold),np.flatnonzero(hold)
    if not set(ids[a]).isdisjoint(ids[b]):
        raise ValueError('Группы Choice пересекаются')
    return a,b,ids[b]


# Денежные кандидаты и лексическая модель
NUM = r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?|\d{1,3}(?:[.,]\d{3}){2,}|\d+(?:[.,]\d+)?)"
UNIT = r"(?:тысяч(?:и|у|а)?|тыс\.?|тыщ|тысч|т\.? ?р\.?|т\.?|млн\.?|миллион(?:а|ов)?|мил|мл|м|кк?|лям(?:а|ов)?|[kK])"
CUR = r"(?:₽|\$|руб(?:лей|ля|\.)?|р\.?|рэ)"
MONEY = re.compile(rf"(?<!\d)({NUM})([ \u00a0]?{UNIT})?([ \u00a0]?{CUR})?", re.I)
WORDS = re.compile(r"\b(?:миллион(?:а|ов)?|лям(?:а|ов)?|сотку|сотка|полтинник|полтос|тысячу|тысяча|косарь|пятихатка)\b", re.I)
MASK = re.compile(r"<[^>]{1,60}>")
TOK = re.compile(r"\w+|[?!%₽$]+|[^\w\s]")


def snippets(t):
    # Маскируем теги без изменения индексов
    clean = MASK.sub(lambda m: ' ' * len(m[0]), t)
    for m in MONEY.finditer(clean):
        stops = {m.end(1), m.end()}
        if m[2]:
            stops.add(m.end(2))
        for end in sorted(stops):
            yield m.start(), end
            if t[end - 1] == '.' and end - 1 > m.end(1):
                yield m.start(), end - 1
    for m in WORDS.finditer(clean):
        yield m.span()


def norm(s):
    return ' '.join(re.sub(r'\d+', '#', MASK.sub(' @ ', s.lower())).split())


def context_features(msgs, i, start, end, v, count):
    t = msgs[i]['text']
    c = t[start:end]
    l, r = norm(t[max(0, start - 85):start]), norm(t[end:end + 85])
    shape = norm(c)
    digits = ''.join(re.findall(r'\d', c))
    count_digit = str(min(len(digits), 8))

    def reply(seq):
        return next((norm(msgs[j]['text'][:110]) for j in seq if msgs[j]['side']), '')
    before = reply(range(i - 1, -1, -1))
    after = reply(range(i + 1, len(msgs)))
    left, right = TOK.findall(l)[::-1], TOK.findall(r)
    f = ['v=' + v, 's=' + shape, 'raw=' + c.lower(), 'n=' + count_digit, 'vn=' + v + count_digit,
         'zs=' + str(len(digits) - len(digits.rstrip('0'))), 'num=' + str(min(count, 6)),
         'first=' + str(i == 0), 'last=' + str(i == len(msgs) - 1), 'who=' + str(bool(before)),
         'round=' + str(digits.endswith('0')), 'sep=' + str(bool(re.search(r'[.,]', c))),
         'f=' + str(min(i, 6)), 'e=' + str(min(len(msgs) - i - 1, 6)),
         'l=' + str(min(len(left), 5)), 'r=' + str(min(len(right), 5))]
    for tag, parts in [('A', left), ('B', right), ('P', TOK.findall(before)), ('S', TOK.findall(after))]:
        for j, token in enumerate(parts[:14]):
            f.append(tag + ':' + token)
            if j < 3:
                f.extend([tag + str(j) + '=' + token, tag + str(j) + 'p=' + '_'.join(parts[:j + 1])])
    a, b = (left or ['_'])[0], (right or ['_'])[0]
    f.extend(['pair=' + a + '/' + b, 'av=' + v + a, 'bv=' + v + b, 'as=' + shape + a, 'bs=' + shape + b,
              'rd=' + count_digit + b, 'ld=' + count_digit + a, 'char=' + norm(t[end:end + 1])])
    # Символьные n-граммы длины 3 и 4
    for prefix, s in [('m', l[-37:] + '|' + r[:37]), ('p', before[-24:]), ('s', after[:30])]:
        for n in (3, 4):
            f.extend(prefix + s[j:j + n] for j in range(len(s) - n + 1))
    return f


def examples(d):
    for i, row in enumerate(d.itertuples(index=False)):
        msgs = json.loads(row.payload)
        found = [(j, a, b) for j, m in enumerate(msgs) if not m['side'] for a, b in snippets(m['text'])]
        for j, a, b in found:
            yield i, msgs[j]['text'][a:b], context_features(msgs, j, a, b, row.vertical, len(found))


def training_data(train):
    # Конфликтующие разметки пропускаем целиком
    t = train[train.groupby('chat_id').target.transform('nunique') == 1]
    return t.drop_duplicates(['vertical', 'payload']).reset_index(drop=True)


def encode(d):
    pairs = []

    def stream():
        for i, c, x in examples(d):
            pairs.append((i, c))
            yield x
    h = FeatureHasher(n_features=2**19, input_type='string', alternate_sign=True)
    X = normalize(h.transform(stream()), copy=False)
    return X, pairs


def fit_lexical(train):
    d = training_data(train)
    X, pairs = encode(d)
    targets = d.target.to_numpy()
    y = np.array([targets[i] == c for i, c in pairs], dtype=int)
    mult = Counter(pairs)
    weights = np.array([1 / mult[key] for key in pairs])
    return LogisticRegression(C=12, solver='liblinear', max_iter=150, random_state=42).fit(X, y, sample_weight=weights)


def local_scores(model, d):
    scores = [{} for _ in range(len(d))]
    X, pairs = encode(d)
    for (i, c), s in zip(pairs, model.decision_function(X)):
        scores[i][c] = max(scores[i].get(c, -np.inf), float(s))
    return scores

