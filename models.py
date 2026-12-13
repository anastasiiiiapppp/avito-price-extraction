"""Обучение моделей и сохранение оценок"""
import argparse
import gc
import json
import math
import random
from pathlib import Path
import numpy as np
import hashlib
import tempfile
import pandas as pd
from types import SimpleNamespace
import shutil
from utils import (read_split, save_windows, tokenize, snippets, group_ids, choice_split, prepare, data_file)

# RuBERT и XLM-R
NAMES = {'rubert': 'DeepPavlov/rubert-base-cased', 'xlm': 'FacebookAI/xlm-roberta-base'}
SEEDS = {'rubert': 42, 'weighted': 123, 'xlm': 42}
GROUPS = {'rubert': (2, 3, 4), 'weighted': (2, 3), 'xlm': (2, 3)}


def batches(features, size, seed=None):
    order = sorted(range(len(features)), key=lambda i: len(features[i]['x']['input_ids']))
    blocks = [order[i:i + size] for i in range(0, len(order), size)]
    if seed is not None:
        random.Random(seed).shuffle(blocks)
    return blocks


def pad(tok, items):
    data = tok.pad([f['x'] for f in items], padding=True, pad_to_multiple_of=8,
                   return_tensors='pt')
    return {k: v.to('cuda', non_blocking=True) for k, v in data.items()}


def loss_per_window(out, items):
    import torch
    import torch.nn.functional as F
    s, e = out.start_logits.float(), out.end_logits.float()
    pairs = torch.tensor([f['pairs'][0] for f in items], device=s.device)
    return (F.cross_entropy(s, pairs[:, 0], reduction='none') +
            F.cross_entropy(e, pairs[:, 1], reduction='none')) / 2


def train_qa(args, kind):
    import torch
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    from transformers import get_linear_schedule_with_warmup

    seed = SEEDS[kind]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    df = read_split(args.data, 'train')
    name = 'xlm' if kind == 'xlm' else 'rubert'
    source = NAMES[name]
    revision = args.xlm_revision if name == 'xlm' else args.rubert_revision
    tok = AutoTokenizer.from_pretrained(source, use_fast=True, revision=revision)
    features = tokenize(df, tok, training=True)
    model = AutoModelForQuestionAnswering.from_pretrained(source, revision=revision).to('cuda')
    args.weights.mkdir(exist_ok=True, parents=True)
    metadata = dict(name=source, requested_revision=revision, seed=seed, kind=kind,
                    commit=getattr(model.config, '_commit_hash', None))
    with (args.weights / f'{kind}_source.json').open('x') as f:
        json.dump(metadata, f, indent=2)
    if kind == 'weighted':
        weights = df.vertical.map({'Goods':1., 'Realty':1.5, 'Services':2.5, 'Transport':1.}).to_numpy()
        weights /= np.mean([weights[f['row']] for f in features])
    # После второй эпохи RuBERT переинициализируем оптимизатор и scheduler
    phases = [(2, 2e-5), (2, 1e-5)] if kind == 'rubert' else [(3, 2e-5)]
    steps = math.ceil(math.ceil(len(features) / 8) / 2)
    epoch = 0
    for phase, (n_epochs, lr) in enumerate(phases):
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
        warmup = int(.06 * steps * n_epochs) if phase == 0 else int(.03 * steps)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup, n_epochs * steps)
        scaler = torch.amp.GradScaler('cuda')
        for _ in range(n_epochs):
            model.train()
            loader = DataLoader(features, batch_sampler=batches(features, 8, seed + epoch),
                                collate_fn=list, num_workers=0)
            optimizer.zero_grad(set_to_none=True)
            total = 0.
            for j, items in enumerate(tqdm(loader, desc=f'{kind} {epoch + 1}')):
                with torch.autocast('cuda', dtype=torch.float16):
                    output = model(**pad(tok, items))
                losses = loss_per_window(output, items)
                if kind == 'weighted':
                    w = torch.tensor([weights[f['row']] for f in items],
                                     dtype=torch.float32, device='cuda')
                    losses = losses * w
                loss = losses.mean()
                total += loss.item()
                divisor = min(2, len(loader) - (j//2) * 2)
                scaler.scale(loss / divisor).backward()
                if (j + 1) % 2 == 0 or j + 1 == len(loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    old = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
            epoch += 1
            print(f'{kind} {epoch} loss {total / len(loader):.5f}')
            if epoch >= 2:
                target = args.weights / f'{kind}_epoch{epoch}'
                target.mkdir(exist_ok=False)
                model.save_pretrained(target)
                tok.save_pretrained(target)
        del optimizer, scheduler, scaler
        gc.collect()
        torch.cuda.empty_cache()


def windows(df, models, tok):
    import torch
    from tqdm.auto import tqdm
    features = tokenize(df, tok)
    rows = [[] for _ in range(len(df))]
    with torch.inference_mode():
        for ids in tqdm(batches(features, 16)):
            items = [features[i] for i in ids]
            inputs = pad(tok, items)
            with torch.autocast('cuda', dtype=torch.float16):
                outs = [m(**inputs) for m in models]
            s = torch.stack([o.start_logits.float() for o in outs]).mean(0).cpu().numpy()
            e = torch.stack([o.end_logits.float() for o in outs]).mean(0).cpu().numpy()
            for j, item in enumerate(items):
                n = len(item['offsets'])
                rows[item['row']].append((np.array(item['offsets']), s[j, :n] - s[j, 0], e[j, :n] - e[j, 0]))
    return rows


def from_weights(weights, groups, frames):
    import torch
    from transformers import AutoTokenizer, AutoModelForQuestionAnswering
    bundles = {k:{} for k in frames}
    for kind, epochs in groups.items():
        paths = [Path(weights) / f'{kind}_epoch{i}' for i in epochs]
        tok = AutoTokenizer.from_pretrained(paths[0], use_fast=True, local_files_only=True)
        models = [AutoModelForQuestionAnswering.from_pretrained(path, local_files_only=True)
                  .to('cuda').eval() for path in paths]
        for key, frame in frames.items():
            bundles[key][kind] = windows(frame, models, tok)
        del models
        gc.collect()
        torch.cuda.empty_cache()
    return bundles


def write_cache(args):
    targets = [args.cache / f'qa_{s}.npz' for s in ('val', 'test', 'extra')]
    if any(p.exists() for p in targets):
        raise FileExistsError('Для новых логитов выберите другую папку')
    args.cache.mkdir(exist_ok=True, parents=True)
    frames = {k:read_split(args.data, k) for k in ('val', 'test')}
    bundles = from_weights(args.weights, GROUPS, frames)
    extra = {}
    for k, df in frames.items():
        w = bundles[k]
        save_windows(args.cache / f'qa_{k}.npz', df, w['rubert'], w['xlm'])
        extra[k] = np.vstack([np.column_stack((np.full(len(s), i), np.full(len(s), j), o, s, e))
                              for i, row in enumerate(w['weighted'])
                              for j, (o, s, e) in enumerate(row)]).astype('float32')
    with (args.cache / 'qa_extra.npz').open('xb') as f:
        np.savez_compressed(f, **extra)


# XLM-R с QA-инициализацией
def fit_advanced(train,weights,tag,seed,epochs,revision,tok_revision):
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm
    if list(weights.glob(tag+'_epoch*')):
        raise FileExistsError('Выберите новый каталог для весов')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tok=AutoTokenizer.from_pretrained('FacebookAI/xlm-roberta-base',use_fast=True,revision=tok_revision)
    model=AutoModelForQuestionAnswering.from_pretrained('deepset/xlm-roberta-base-squad2',
                                                       revision=revision).cuda()
    if not tok.is_fast or model.config.vocab_size!=len(tok):
        raise ValueError('Несовместимый токенизатор')
    features=tokenize(train,tok,training=True)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    # Расписание рассчитано на три эпохи, в том числе для V7
    total=math.ceil(math.ceil(len(features)/8)/2)*3
    sched=get_linear_schedule_with_warmup(opt,int(.06*total),total)
    scaler=torch.amp.GradScaler('cuda')
    if tag=='v4':
        torch.cuda.manual_seed_all(seed)
    for epoch in range(epochs):
        model.train()
        order=batches(features,8,seed+epoch)
        loader=DataLoader(features,batch_sampler=order,collate_fn=list,num_workers=0)
        opt.zero_grad(set_to_none=True)
        for j,items in enumerate(tqdm(loader,desc=f'{tag} epoch {epoch+1}')):
            inputs=pad(tok,items)
            a,b=zip(*(f['pairs'][0] for f in items))
            count=min(2,len(loader)-2*(j//2))
            with torch.autocast('cuda',dtype=torch.float16):
                loss=model(**inputs,start_positions=torch.tensor(a,device='cuda'),
                           end_positions=torch.tensor(b,device='cuda')).loss/count
            scaler.scale(loss).backward()
            if (j+1)%2==0 or j+1==len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                old=scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale()>=old:
                    sched.step()
                opt.zero_grad(set_to_none=True)
        if epoch>=1:
            dst=weights/f'{tag}_epoch{epoch+1}'
            dst.mkdir(parents=True,exist_ok=False)
            tok.save_pretrained(dst)
            model.save_pretrained(dst)
            (dst/'run.json').write_text(json.dumps(dict(seed=seed,epoch=epoch+1,planned=3,
                model_revision=getattr(model.config,'_commit_hash',None),
                tokenizer_revision=tok.init_kwargs.get('_commit_hash')),indent=2))


def window_array(windows):
    return np.vstack([np.column_stack([np.full(len(o),i),np.full(len(o),j),o,s,e])
                      for i,ws in enumerate(windows) for j,(o,s,e) in enumerate(ws)]).astype('float32')


def run_advanced(args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Нужен GPU для обучения и сбора логитов')
    if args.action=='train' and args.kind=='v7':
        raise ValueError('Укажите отдельный seed или all для обучения')
    if args.action=='train':
        t=read_split(args.data,'train')
        for tag,seed,n in [('v4',42,3),('v7_42',42,2),('v7_123',123,2)]:
            if args.kind in [tag,'all']:
                fit_advanced(t,args.weights,tag,seed,n,args.revision,args.tokenizer_revision)
                gc.collect()
                torch.cuda.empty_cache()
        return
    frames={k:read_split(args.data,k) for k in ('val','test')}
    args.cache.mkdir(exist_ok=True,parents=True)
    targets = {
        'qa_v4_scores.npz': {'v4': (2, 3)},
        'qa_v7_pair.npz': {'v7_42': (2,), 'v7_123': (2,)}
    }
    if args.kind=='v4':
        targets={n:v for n,v in targets.items() if 'v4' in n}
    elif args.kind=='v7':
        targets={n:v for n,v in targets.items() if 'v7' in n}
    elif args.kind!='all':
        raise ValueError('При сборке кэша используйте v4, v7 или all')
    if any((args.cache/name).exists() for name in targets):
        raise FileExistsError('Кэши уже есть. Укажите новую папку.')
    for name,models in targets.items():
        data=from_weights(args.weights,models,frames)
        out={}
        for split,df in frames.items():
            for tag in models:
                field=split if tag=='v4' else split+'_'+tag.split('_')[-1]
                out[field]=window_array(data[split][tag])
            out[split+'_digest']=fingerprint(df)
        with (args.cache/name).open('xb') as f:
            np.savez_compressed(f,**out)


# Choice: ранжирование по всем кандидатам
def fingerprint(d):
    dig=hashlib.sha256()
    for r in d.itertuples():
        for s in (r.chat_id,r.vertical,r.payload):
            b=s.encode()
            dig.update(len(b).to_bytes(8,'big'))
            dig.update(b)
    return np.frombuffer(dig.digest(),np.uint8)


def anchor_map(row,windows):
    anchors=sorted({(l+i,l+j) for l,r in row.buyer_ranges for i,j in snippets(row.context[l:r])})
    best={}
    for k,off in enumerate(windows):
        first={a:j for j,(a,b) in enumerate(off) if b>a}
        last={b:j for j,(a,b) in enumerate(off) if b>a}
        for a,b in anchors:
            if a not in first or b not in last:
                continue
            i,j=first[a],last[b]
            if 0<=j-i<32:
                width=min(i,len(off)-1-j)
                if (a,b) not in best or width>best[a,b][0]:
                    best[a,b]=(width,k,i,j)
    table={}
    for (a,b),(_,k,i,j) in sorted(best.items()):
        table.setdefault(row.context[a:b],[]).append((k,i,j,a,b))
    return table


def format_examples(d,tok,training):
    from tqdm.auto import tqdm
    result=[]
    missing=over=0
    for start in tqdm(range(0,len(d),128),desc='Токенизация'):
        batch=d.iloc[start:start+128]
        enc=tok(batch.context.tolist(),max_length=384,stride=96,truncation=True,
                return_overflowing_tokens=True,return_offsets_mapping=True)
        indexes=[[] for _ in range(len(batch))]
        for i,j in enumerate(enc['overflow_to_sample_mapping']):
            indexes[j].append(i)
        for ii,(r,ws) in enumerate(zip(batch.itertuples(),indexes)):
            groups=anchor_map(r,[enc['offset_mapping'][j] for j in ws])
            if training and r.target!='NONE' and r.target not in groups:
                missing+=1
                continue
            if not groups:
                continue
            used=sorted({o[0] for group in groups.values() for o in group})
            if training and len(used)>8:
                over+=1
                continue
            windows=[enc['input_ids'][ws[j]] for j in used]
            table=[[(used.index(k),i,j,a,b) for k,i,j,a,b in grp] for grp in groups.values()]
            label=(list(groups).index(r.target)+1 if training and r.target!='NONE' else 0)
            result.append((start+ii,windows,table,label))
    print('Чатов с кандидатами',len(result),'Пропущено положительных',missing,'Слишком длинных',over)
    return result


def pack(groups,limit):
    chunks=[]
    block=[]
    n=0
    for g in sorted(groups,key=lambda g:max(map(len,g[1]))):
        if block and n+len(g[1])>limit:
            chunks.append(block)
            block=[]
            n=0
        block.append(g)
        n+=len(g[1])
    if block:
        chunks.append(block)
    return chunks


def neural_training(frames, parent='.', full=False):
    import torch
    from transformers import AutoModelForQuestionAnswering,AutoTokenizer
    from transformers import get_linear_schedule_with_warmup
    from tqdm.auto import tqdm
    from torch.nn.utils.rnn import pad_sequence
    assert torch.cuda.is_available()
    name = 'v10_full' if full else 'v8_choice'
    root=Path(tempfile.mkdtemp(prefix=name+'_',dir=parent))
    seed=73
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    train,val,test=[prepare(f) for f in frames]
    if full:
        tr = train.reset_index(drop=True)
    else:
        a,b,_=choice_split(train)
        hold=train.iloc[b].reset_index(drop=True)
        tr=train.iloc[a].reset_index(drop=True)
    gid=group_ids(tr)
    ok=tr.groupby(gid).target.transform('nunique')==1
    tr=tr[ok & ~pd.Series(gid).duplicated()].reset_index(drop=True)
    tok=AutoTokenizer.from_pretrained('FacebookAI/xlm-roberta-base',use_fast=True)
    assert tok.is_fast and tok.padding_side=='right'
    groups=format_examples(tr,tok,True)
    chunks=pack(groups,8)
    model=AutoModelForQuestionAnswering.from_pretrained('deepset/xlm-roberta-base-squad2').cuda()
    assert len(tok)==model.config.vocab_size

    def forward(batch):
        seqs=[]
        coords=[]
        counts=[]
        samples=[]
        for _,w,table,_ in batch:
            k0=len(seqs)
            seqs.extend(w)
            counts.append(len(table))
            for options in table:
                coords.extend((k+k0,i,j) for k,i,j,a,b in options)
                samples.append(len(options))
        inputs=tok.pad({'input_ids':seqs},padding=True,pad_to_multiple_of=8,
                       return_attention_mask=True,return_tensors='pt')
        zs=[]
        for begin in range(0,len(seqs),8):
            with torch.autocast('cuda',dtype=torch.float16):
                y=model(input_ids=inputs['input_ids'][begin:begin+8].cuda(),
                        attention_mask=inputs['attention_mask'][begin:begin+8].cuda())
            zs.append(torch.stack([y.start_logits,y.end_logits]).float())
        s,e=torch.cat(zs,dim=1).unbind(0)
        k,i,j=torch.as_tensor(coords,device='cuda').T
        z=.5*((s[k,i]-s[k,0])+(e[k,j]-e[k,0]))
        # log-mean-exp по повторным вхождениям одной записи
        padded=pad_sequence(z.split(samples),batch_first=True,padding_value=-torch.inf)
        values=padded.logsumexp(1)-torch.as_tensor(samples,device='cuda',dtype=torch.float32).log()
        real=pad_sequence(values.split(counts),batch_first=True,padding_value=-torch.inf)
        # NONE с нулевым логитом
        return torch.nn.functional.pad(real,(1,0),value=0.)

    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    steps=2*math.ceil(len(chunks)/2)
    sched=get_linear_schedule_with_warmup(opt,int(.06*steps),steps)
    scaler=torch.amp.GradScaler('cuda')
    model.train()
    for epoch in range(2):
        order=chunks.copy()
        random.Random(seed+epoch).shuffle(order)
        losses=[]
        for start in tqdm(range(0,len(order),2),desc=f'Эпоха {epoch+1}'):
            opt.zero_grad(set_to_none=True)
            block=order[start:start+2]
            count=sum(map(len,block))
            for mini in block:
                scores=forward(mini)
                target=torch.as_tensor([g[-1] for g in mini],device='cuda')
                loss=torch.nn.functional.cross_entropy(scores,target,reduction='sum')/count
                scaler.scale(loss).backward()
                losses.append(loss.detach())
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scale=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale()>=scale:
                sched.step()
        print('Loss',float(torch.stack(losses).sum()/math.ceil(len(order)/2)))
    del opt,sched,groups,chunks
    model.eval()
    model.save_pretrained(root/'model')
    tok.save_pretrained(root/'model')
    out = {} if full else {'fold_index':b.astype('int64')}
    parts = [('val',val),('test',test)]
    if not full:
        parts.insert(0, ('hold',hold))
    with torch.inference_mode():
        for split,df in parts:
            data=format_examples(df,tok,False)
            rows=[]
            for mini in tqdm(pack(data,16),desc=split):
                scores=forward(mini).cpu().numpy()
                for (idx,_,table,_),line in zip(mini,scores):
                    for grp,score in zip(table,line[1:]):
                        _,_,_,i,j=grp[0]
                        rows.append((idx,i,j,score))
            out[split]=np.asarray(rows,np.float32)
            assert np.isfinite(out[split]).all()
            out[split+'_digest']=fingerprint(df)
    path=root/(name+'_scores.npz')
    np.savez_compressed(path,**out)
    return path


def train_baseline(data='data', weights='weights'):
    args = SimpleNamespace(data=Path(data), weights=Path(weights),
                           rubert_revision='main', xlm_revision='main')
    for kind in GROUPS:
        if any(args.weights.glob(f'{kind}_epoch*')) or (args.weights / f'{kind}_source.json').exists():
            raise FileExistsError(f'Чекпоинты {kind} уже существуют')
        train_qa(args, kind)


def cache_baseline(data='data', weights='weights', cache='cache'):
    write_cache(SimpleNamespace(data=Path(data), weights=Path(weights), cache=Path(cache)))


def advanced_stage(action, data='data', weights='weights', cache='cache', kind='all'):
    run_advanced(SimpleNamespace(action=action, data=Path(data), weights=Path(weights),
                                 cache=Path(cache), kind=kind, revision='main', tokenizer_revision='main'))


def train_choice(data='data', weights='weights', cache='cache', full=False):
    weights, cache = Path(weights), Path(cache)
    weights.mkdir(exist_ok=True, parents=True)
    cache.mkdir(exist_ok=True, parents=True)
    dest = cache / ('v10_full_scores.npz' if full else 'v8_choice_scores.npz')
    if dest.exists():
        raise FileExistsError(dest)
    frames = [pd.read_csv(data_file(data, k), dtype=str, keep_default_na=False)
              for k in ('train', 'val', 'test')]
    saved = neural_training(frames, parent=weights, full=full)
    with saved.open('rb') as src, dest.open('xb') as dst:
        shutil.copyfileobj(src, dst)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['qa-train', 'qa-cache', 'advanced-train', 'advanced-cache', 'choice', 'choice-full'])
    parser.add_argument('--data', default='data')
    parser.add_argument('--weights', default='weights')
    parser.add_argument('--cache', default='cache')
    args = parser.parse_args()
    if args.stage == 'qa-train':
        train_baseline(args.data, args.weights)
    elif args.stage == 'qa-cache':
        cache_baseline(args.data, args.weights, args.cache)
    elif args.stage.startswith('advanced-'):
        advanced_stage(args.stage.split('-')[1], args.data, args.weights, args.cache)
    else:
        train_choice(args.data, args.weights, args.cache, full=args.stage == 'choice-full')
