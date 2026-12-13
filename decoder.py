"""Декодирование, ансамбль и коррекция границ"""
import re
from decimal import Decimal
import numpy as np
from scipy.special import expit
from pathlib import Path
import pandas as pd
from scipy.special import logsumexp
import json
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
import argparse
from utils import (read_split, metric, write_answer, load_windows, make_base,
                   top_candidates, local_scores, fit_lexical, snippets)
from models import fingerprint

# Правила выбора цены
NUMBER = r'(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?'
SUFFIX = r'(?:[ \u00a0]*(?:тыс(?:яч[аиу]?)?\.?|тыщ|[тt]\.?\s?[рp]\.?|[ткk]|млн\.?|миллион(?:а|ов)?|лям(?:а|ов)?|руб(?:лей|ля|\.)?|р\.?|₽|\$)){0,2}'
PRICE = re.compile(rf'({NUMBER})({SUFFIX})', re.I)
RANGE = re.compile(rf'({NUMBER})\s*(?:-|–|—|до)\s*(({NUMBER}){SUFFIX})', re.I)


def number(s):
    # Значение используется только для сравнения. В CSV идёт исходный фрагмент
    return Decimal(''.join(s.split()).replace(',', '.'))


def interval(c):
    m = RANGE.fullmatch(c)
    if m and number(m[1]) < number(m[3]):
        return m[2]
    return c


def simple_amount(text):
    m = PRICE.fullmatch(text)
    if not m:
        return None
    suffix = m[2].lower().replace(' ', '').replace('.', '')
    unit = 1
    if suffix.startswith(('млн', 'миллион', 'лям')):
        unit = 1000000
    elif suffix.startswith(('т', 'к', 'k', 't')):
        unit = 1000
    return number(m[1]) * unit


PROPOSE = re.compile(r'(?:\bза|\bдава(?:й|йте)|\bпредлагаю|\bмогу дать|\bдо|\bбюджет)\s*[:\-]?\s*$', re.I)
ACTION = re.compile(r'^\s*[,!?]?\s*(?:могу предложить|заберу|возьму|отда(?:шь|дите)|предлагаю|куплю|по рукам)\b', re.I)


def locate(row, c):
    for j, (left, right) in enumerate(row.buyer_ranges):
        for m in re.finditer(r'(?<!\d)' + re.escape(c) + r'(?![\dа-яёa-z])', row.context[left:right], re.I):
            a, b = left + m.start(), left + m.end()
            if row.context[a:b] == c:
                yield j, row.context[left:a], row.context[b:right]


def explicit_raise(row, c):
    v = simple_amount(c)
    if not v or min(row.union.get(c, (-1, -1))[:2]) <= 0:
        return c
    first = min((i for i, _, _ in locate(row, c)), default=len(row.buyer_ranges))
    choices = [(v, row.m, c)]
    for s, (r, x, joint) in row.union.items():
        w = simple_amount(s)
        if not w or min(r, x) <= 0 or joint < row.m / 2 or not v < w <= 2 * v or s in c or c in s:
            continue
        if any(j > first and (PROPOSE.search(l) or ACTION.match(u)) for j, l, u in locate(row, s)):
            choices.append((w, joint, s))
    return max(choices)[2]


def strict(row, c):
    if c == 'NONE':
        return c
    fixed = interval(c)
    if c != fixed:
        return fixed
    return explicit_raise(row, c)


# Базовый QA-декодер
def consensus(row, cut=0.1):
    # Согласование решения о наличии цены
    if row.cand == 'NONE':
        return 'NONE'
    opinions = [(row.r, row.rm), (row.x, row.xm), (row.w, row.wm)]
    support = sum(c == row.cand and s > 0 for c, s in opinions)
    reject = sum(s <= 0 for _, s in opinions)
    local = row.lex.get(row.cand)
    if local is None:
        return row.guess
    if row.guess == 'NONE' and support >= 2 and expit(local) >= cut:
        return row.cand
    if row.guess != 'NONE' and reject >= 2 and expit(local) < cut:
        return 'NONE'
    return row.guess


def final(df, cut=0.1, apply_rules=True):
    answers = []
    for row in df.itertuples(index=False):
        c = consensus(row, cut)
        answers.append(strict(row, c) if apply_rules and c == row.guess else c)
    return np.array(answers, dtype=object)


# Чтение дополнительных оценок
def extra_windows(path, split, reference):
    with np.load(path, allow_pickle=False) as z:
        a = z[split]
    rows = []
    pos = 0
    for i, windows in enumerate(reference):
        row = []
        for j, (o, s, e) in enumerate(windows):
            part = a[pos:pos + len(o)]
            pos += len(o)
            if (part.shape != (len(o), 6) or not np.isfinite(part).all() or
                not (part[:, :2] == [i, j]).all() or not (part[:, 2:4] == o).all() or (part[0, 4:] != 0).any()):
                raise ValueError('Окна Weighted и RuBERT различаются')
            row.append((o, part[:, 4], part[:, 5]))
        rows.append(row)
    if pos != len(a):
        raise ValueError('Лишние логиты')
    return rows


def attach_extra(df, windows):
    df = df.copy()
    top = [top_candidates(row.context, row.buyer_ranges, w)
           for row, w in zip(df.itertuples(index=False), windows)]
    df['w'] = [next(iter(t), 'NONE') for t in top]
    df['wm'] = [max(t.values(), default=-20.) for t in top]
    return df


# Объединение QA-ветвей
def resolve(folder, name):
    f=Path(folder)/name
    if f.is_file():
        return f
    copies=list(f.parent.glob(f.stem+'(*)'+f.suffix))
    if len(copies)!=1:
        raise FileNotFoundError(f'Нужен один файл {name}')
    return copies[0]


def mean_windows(a,b):
    # Оба набора сопоставлены с исходной ветвью XLM-R при чтении
    return [[(o,(s+u)/2,(e+v)/2) for (o,s,e),(_,u,v) in zip(aa,bb,strict=True)]
            for aa,bb in zip(a,b,strict=True)]


def family(df, rw, xw, ww, lex):
    d=attach_extra(make_base(df,rw,xw),ww)
    d['lex']=lex
    return d


def standalone(df, windows, k=12):
    pool=[top_candidates(r.context,r.buyer_ranges,w,k=k) for r,w in zip(df.itertuples(),windows,strict=True)]
    cand=np.array([next(iter(s),'NONE') for s in pool],object)
    score=np.array([max(s.values(),default=-np.inf) for s in pool])
    return np.where(score>0,cand,'NONE'),cand,score,pool


def qa_inputs(data,cache,split,model):
    raw=read_split(data,split)
    rw,xw=load_windows(resolve(cache,'qa_'+split+'.npz'),raw)
    ww=extra_windows(resolve(cache,'qa_extra.npz'),split,rw)
    lex=local_scores(model,raw)
    return raw,rw,xw,ww,lex


def v7_windows(cache,split,x):
    path=resolve(cache,'qa_v7_pair.npz')
    return tuple(extra_windows(path,split+'_'+str(seed),x) for seed in (42,123))


# Согласование с Choice
def candidate_list(d,source,key):
    with np.load(source,allow_pickle=False) as z:
        if not np.array_equal(fingerprint(d),z[key+'_digest']):
            raise ValueError(f'Вход {key} отличается от запомненного порядка')
        m=z[key]
    if m.ndim!=2 or m.shape[1]!=4 or not np.isfinite(m).all() or (m[:,:3]!=m[:,:3].astype(int)).any():
        raise ValueError('Неверные оценки кандидатов')
    result=[{} for _ in range(len(d))]
    valid=[]
    for row in d.itertuples():
        valid.append({(l+i,l+j) for l,r in row.buyer_ranges for i,j in snippets(row.context[l:r])})
    for i,a,b,s in m:
        i,a,b=map(int,(i,a,b))
        if not 0<=i<len(d) or (a,b) not in valid[i]:
            raise ValueError('Не найдена сумма в реплике покупателя')
        word=d.context.iat[i][a:b]
        if word in result[i]:
            raise ValueError('Повтор варианта')
        result[i][word]=float(s)
    return result


def selection(pool):
    # Первый класс NONE со значением 0. При равенстве оценок остаётся NONE
    raw=np.array([max({'NONE':0.,**p},key={'NONE':0.,**p}.get) for p in pool],object)
    mass=np.array([np.exp(p.get(w,0.)-logsumexp([0.,*p.values()])) if p else 0.
                   for w,p in zip(raw,pool)])
    return raw,mass


def combine(mix,v7,pool):
    raw,mass=selection(pool)
    # Не заменяем ответ при отсутствии подходящих кандидатов
    can=np.array([bool(p) and (b=='NONE' or b in p) for b,p in zip(mix,pool)])
    agree=can & (raw==v7.pred.to_numpy())
    high=agree & (mass>=.8)
    return {'Choice alone':raw,'Choice agreement':np.where(agree,raw,mix),
            'V8 choice':np.where(high,raw,mix)}


# Уточнение границ
NUMRE = re.compile(r'\d[\d \u00a0\u202f.,]*\d|\d')
MARGIN = 2.0  # Порог задан до проверки ансамбля на val
C_REG = 1.0


def core(s):
    m = NUMRE.search(s)
    return re.sub(r'\D', '', m.group(0)) if m else None


def feats(t, s, e, vertical):
    c = t[s:e]; m = NUMRE.search(c); a, b = m.span() if m else (0, len(c))
    pre, suf = c[:a], c[b:]
    nxt, prv = t[e:e + 1], t[s - 1:s]
    # Сохраняем исходный признак: для пустого суффикса sufspace также равен 1
    f = {'v=' + vertical: 1, 'suf=' + re.sub(r'\d', '9', suf.lower()): 1, 'pre=' + pre.lower(): 1,
         'len_suf=%d' % min(len(suf), 6): 1, 'sufspace': int(suf[:1] in ' \u00a0'),
         'next=' + ('END' if nxt == '' else 'L' if nxt.isalpha() else 'D' if nxt.isdigit() else nxt): 1,
         'prev=' + ('START' if prv == '' else 'L' if prv.isalpha() else 'D' if prv.isdigit() else prv): 1,
         'grouped': int(bool(re.search(r'\d[ \u00a0]\d{3}', c))), 'ndig': len(core(c) or ''), 'caps': int(c.isupper()),
         'rest=' + re.sub(r'\d', '9', t[e:e + 4].lower()): 1,
         'tail_unit': int(bool(re.match(r'^ ?(тыс|т\.?р|к\b|млн|руб|р\b|₽)', t[e:e + 8].lower())))}
    return f


def groups_for(payload, answer, vertical):
    """Перекрывающиеся варианты суммы с одинаковым числовым ядром"""
    D = core(answer)
    out = []
    if D is None:
        return out
    for m in json.loads(payload):
        if m['side'] or answer not in m['text']:
            continue
        t = m['text']; k = t.find(answer)
        while k != -1:
            e = k + len(answer)
            var = sorted({(s, x) for s, x in snippets(t) if core(t[s:x]) == D and s < e and x > k})
            if (k, e) in var:
                out.append((t, var, (k, e)))
            k = t.find(answer, k + 1)
    return out


class BoundaryModel:
    def fit(self, train):
        X, y = [], []
        for r in train.itertuples():
            if r.target == 'NONE':
                continue
            gs = groups_for(r.payload, r.target, r.vertical)
            if not gs:
                continue
            t, var, gold = gs[0]
            if len(var) < 2:
                continue
            for s, e in var:
                X.append(feats(t, s, e, r.vertical)); y.append(int((s, e) == gold))
        self.dv = DictVectorizer(); A = self.dv.fit_transform(X)
        self.clf = LogisticRegression(C=C_REG, max_iter=3000).fit(A, np.array(y))
        return self

    def _score(self, t, s, e, v):
        return float(self.clf.decision_function(self.dv.transform([feats(t, s, e, v)]))[0])

    def refine(self, payload, vertical, answer, margin=MARGIN):
        if answer == 'NONE' or core(answer) is None:
            return answer
        scores = {}
        for t, var, _ in groups_for(payload, answer, vertical):
            for s, e in var:
                w = t[s:e]; sc = self._score(t, s, e, vertical)
                scores[w] = max(scores.get(w, -1e9), sc)
        if answer not in scores or len(scores) < 2:
            return answer
        best = max(scores, key=scores.get)
        return best if best != answer and scores[best] - scores[answer] > margin else answer

    def refine_frame(self, df, pred, margin=MARGIN):
        return np.array([self.refine(r.payload, r.vertical, p, margin) for r, p in zip(df.itertuples(), pred)], dtype=object)


# Итоговое предсказание
def blend_pools(first, second):
    if len(first) != len(second):
        raise ValueError('Разное число диалогов')
    result = []
    for a, b in zip(first, second):
        if a.keys() != b.keys():
            raise ValueError('Наборы кандидатов не совпадают')
        result.append({k: .25*a[k] + .75*b[k] for k in a})
    return result


def predict(data, cache, split, linear):
    d, r, x, w, lex = qa_inputs(data, cache, split, linear)
    q4 = extra_windows(resolve(cache, 'qa_v4_scores.npz'), split, x)
    baseline = final(family(d, r, mean_windows(x, q4), w, lex))
    seven = standalone(d, mean_windows(*v7_windows(cache, split, x)))
    top = pd.DataFrame(dict(pred=seven[0], candidate=seven[1], score=seven[2]))
    a = candidate_list(d, resolve(cache, 'v8_choice_scores.npz'), split)
    b = candidate_list(d, resolve(cache, 'v10_full_scores.npz'), split)
    pred = combine(baseline, top, blend_pools(a, b))['V8 choice']
    return d, pred


def refine_predictions(model, data, pred):
    result = model.refine_frame(data, pred)
    if not np.array_equal(pred == 'NONE', result == 'NONE'):
        raise ValueError('Изменился класс NONE')
    if any(core(a) != core(b) for a, b in zip(pred, result) if a != b):
        raise ValueError('Изменилось числовое ядро')
    return result


def run(data='data', cache='cache', out='answer.csv', validation_only=False):
    train = read_split(data, 'train')
    linear = fit_lexical(train)
    boundary = BoundaryModel().fit(train)
    val, pred = predict(data, cache, 'val', linear)
    refined = refine_predictions(boundary, val, pred)
    print(pd.DataFrame({
        'Choice ensemble': metric(val, pred),
        'Boundary refinement': metric(val, refined)}).round(6).to_string())
    if not validation_only:
        test, pred = predict(data, cache, 'test', linear)
        write_answer(test, refine_predictions(boundary, test, pred), Path(out))
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data')
    parser.add_argument('--cache', default='cache')
    parser.add_argument('--out', default='answer.csv')
    parser.add_argument('--validation-only', action='store_true')
    run(**vars(parser.parse_args()))
