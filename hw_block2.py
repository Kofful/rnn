"""ДЗ блоку 2 (NLP, УКУ): усе, що потрібно ноутбуку, в одному файлі.

Що тут є:
  текст і дані:  tokenize, lm_ids, read_jsonl / write_jsonl, DATASETS, load_data — однаковий поділ train / val / test
  метрики:       f1_macro, entity_f1, token_accuracy, tag_f1_macro, mrr_at_k, recall_at_k, perplexity
  пул моделей:   MODELS, models_for, check_choice, make_seq_layer, check_against_reference
  ембединги:     load_probe, eval_embeddings (однакова перевірка для всіх), init_embedding, load_pretrained
  бонус:         layer_factory, SynthNet, train_synthetic — синтетичний тест «чорна скринька»
  шари «з нуля»: RNNCellScratch, LSTMCellScratch, GRUCellScratch, RecurrentLayer (bidirectional=True — BiLSTM),
                 sequential_scan, parallel_scan, S4DLayer, MambaBlockScratch, Mamba2Layer, Mamba3Layer,
                 LinearAttentionLayer, DeltaNetLayer, GatedDeltaNetLayer, KDALayer
  готові вектори: load_pretrained — перші n слів wiki.uk.align.vec (fastText) по HTTP

Не змінюйте токенізацію і метрики: прихований тест рахується саме ними. Шари можна імпортувати й змінювати.

Правила шарів: жодних готових рекурентних шарів (nn.RNN / nn.LSTM / nn.GRU, mamba-ssm) — лише nn.Parameter,
nn.Linear (це просто W x + b), елементарні функції і цикл по часу. Шари PyTorch з'являються лише в smoke-тесті
як еталон для звірки. Наївні цикли по часу на CPU повільні: ручки — d_hidden / d_state / d_head / n_heads і max_len.

Smoke-тест (випадкові тензори, без навчання): python hw_block2.py
Залежності: torch.
"""
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- токенізація
APOS = str.maketrans({"'": "ʼ", "’": "ʼ", "`": "ʼ", "‘": "ʼ"})
WORD = re.compile(r"[^\W\d_]+(?:ʼ[^\W\d_]+)*|\d+|[^\w\s]")


def normalize(text):
    """Нижній регістр і один варіант апострофа (ʼ)."""
    return str(text).lower().translate(APOS)


def tokenize(text, lower=True):
    """Слова (з апострофом усередині), числа і окремі знаки пунктуації."""
    t = str(text).translate(APOS)
    return WORD.findall(t.lower() if lower else t)


UNK, BOS, EOS = "<unk>", "<s>", "</s>"


def lm_ids(text, stoi):
    """T2: токени речення/документа -> id за фіксованим словником meta.json, з </s> у кінці.
    Перплексію рахують по всіх цілях, включно з </s> і <unk>."""
    unk = stoi[UNK]
    return [stoi.get(w, unk) for w in tokenize(text)] + [stoi[EOS]]


# ---------------------------------------------------------------- дані
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- пул датасетів
# Код датасету -> сумісні задачі (повний опис — у ДЗ блок 2.md).
DATASETS = {
    "ua-news":        ["T1", "T2", "T3"],
    "ua-news-titles": ["T1"],
    "emobench-ua":    ["T1"],
    "ud-uk-iu":       ["T2", "T4"],
    "ner-uk-2":       ["T2", "T4"],
    "ner-uk-1":       ["T4"],
    "wikiann-uk":     ["T4"],
    "uaquad":         ["T3"],
    "ua-squad":       ["T3"],
    "xlsum-uk":       ["T2", "T3"],
    "sed-sts-uk":     ["T3"],
    "belebele-uk":    ["T3"],
    "ukr-lit":        ["T2"],
}


def datasets_for(task):
    return [d for d, ts in DATASETS.items() if task in ts]


# ---------------------------------------------------------------- метрики
def f1_macro(y_true, y_pred, labels=None):
    """Середнє F1 по класах (класи з y_true, якщо labels не задано)."""
    labels = sorted(set(y_true)) if labels is None else labels
    f1s = []
    for c in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def bio_spans(tags):
    """Сутності з BIO-тегів як множина (початок, кінець, тип). I-X без B-X відкриває нову сутність
    (як у seqeval за замовчуванням)."""
    spans, start, typ = set(), None, None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != typ):
            if start is not None:
                spans.add((start, i, typ))
            start, typ = (i, t[2:]) if t != "O" else (None, None)
    return spans


def entity_f1(gold_seqs, pred_seqs):
    """Мікро-F1 по сутностях: сутність зараховано, якщо збіглися межі й тип."""
    tp = n_gold = n_pred = 0
    for g, p in zip(gold_seqs, pred_seqs):
        gs, ps = bio_spans(g), bio_spans(p)
        tp += len(gs & ps); n_gold += len(gs); n_pred += len(ps)
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_gold if n_gold else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def token_accuracy(gold_seqs, pred_seqs):
    pairs = [(g, p) for gs, ps in zip(gold_seqs, pred_seqs) for g, p in zip(gs, ps)]
    return sum(g == p for g, p in pairs) / len(pairs) if pairs else 0.0


def tag_f1_macro(gold_seqs, pred_seqs):
    g = [t for s in gold_seqs for t in s]
    p = [t for s in pred_seqs for t in s]
    return f1_macro(g, p)


def mrr_at_k(rankings, positives, k=10):
    """rankings: список списків id документів (найкращий перший); positives: список множин релевантних id."""
    total = 0.0
    for r, pos in zip(rankings, positives):
        for i, d in enumerate(r[:k]):
            if d in pos:
                total += 1.0 / (i + 1)
                break
    return total / len(rankings) if rankings else 0.0


def recall_at_k(rankings, positives, k=10):
    hits = sum(1 for r, pos in zip(rankings, positives) if set(r[:k]) & set(pos))
    return hits / len(rankings) if rankings else 0.0


def perplexity(nll_sum, n_tokens):
    """PP = exp(сума NLL у натах / кількість цілей)."""
    return math.exp(nll_sum / max(n_tokens, 1))


def build_vocab(texts, size):
    """T2: словник фіксованого розміру: <unk>, <s>, </s> + size найчастіших токенів."""
    cnt = Counter(w for t in texts for w in tokenize(t))
    itos = [UNK, BOS, EOS] + [w for w, _ in cnt.most_common(size)]
    return itos


# ================================================================== дані: однаковий поділ для всіх
# Інструктор роздає теку pool_public/<датасет>/ (t1.jsonl / t2.jsonl / t4.jsonl, для T3 — t3_queries.jsonl і t3_docs.jsonl,
# meta_T<k>.json). load_data ділить її на train / val / test з фіксованим seed: однаковий датасет і профіль дають
# однакові частини в усіх студентів. Нічого в дані не додається й не псується: проблеми, які знайде аудит, — справжні.

PROFILES = {
    # T1, T3, T4 — кількість прикладів (T3 — запитів); T2 — кількість токенів
    "cpu": {"T1": (6000, 1000, 1500), "T2": (300_000, 30_000, 30_000), "T3": (3000, 500, 1000), "T4": (4000, 500, 1000),
            "T3_docs": 10_000},
    "gpu": {"T1": (30000, 3000, 5000), "T2": (2_000_000, 100_000, 100_000), "T3": (15000, 1000, 2000), "T4": (20000, 1000, 2000),
            "T3_docs": 50_000},
}


def _seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def _size(task, row):
    return len(tokenize(row["text"])) + 1 if task == "T2" else 1


def _split_groups(rows, task, caps, rng):
    """Поділ за групами (документ / контекст): частини одного документа не потрапляють у різні частини."""
    groups = defaultdict(list)
    for r in rows:
        groups[str(r.get("doc", r["id"]))].append(r)
    keys = sorted(groups)
    rng.shuffle(keys)
    total = sum(_size(task, r) for r in rows)
    n_tr, n_va, n_te = caps
    if n_tr + n_va + n_te > total:                       # малий датасет: 80 / 10 / 10
        n_tr, n_va, n_te = int(total * 0.8), int(total * 0.1), total - int(total * 0.8) - int(total * 0.1)
    parts, need, cur = {"val": [], "test": [], "train": []}, {"val": n_va, "test": n_te, "train": n_tr}, "val"
    order = ["val", "test", "train"]
    filled = Counter()
    for k in keys:
        while cur and filled[cur] >= need[cur]:
            i = order.index(cur)
            cur = order[i + 1] if i + 1 < len(order) else None
        if cur is None:
            break
        parts[cur].extend(groups[k])
        filled[cur] += sum(_size(task, r) for r in groups[k])
    return parts


def load_data(task, dataset, profile="cpu", pool="pool_public"):
    """-> (data, meta). data: {"train", "val", "test"} (+ "docs" для T3) — списки словників з jsonl пулу."""
    if task not in TASKS:
        raise ValueError("task ∈ T1..T4")
    if dataset not in DATASETS or task not in DATASETS[dataset]:
        raise ValueError(f"датасет {dataset} не сумісний із {task}; сумісні: {datasets_for(task)}")
    src = os.path.join(pool, dataset)
    meta = json.load(open(os.path.join(src, f"meta_{task}.json"), encoding="utf-8"))
    rng = random.Random(_seed(task, dataset, "block2"))
    caps = PROFILES[profile][task]
    if task == "T3":
        queries = read_jsonl(os.path.join(src, "t3_queries.jsonl"))
        docs = {d["did"]: d for d in read_jsonl(os.path.join(src, "t3_docs.jsonl"))}
        for q in queries:                               # група = перший релевантний документ
            q.setdefault("doc", q["pos"][0])
            q.setdefault("id", q["qid"])
        data = _split_groups(queries, task, caps, rng)
        need = sorted({d for p in data.values() for q in p for d in q["pos"]})
        rest = sorted(set(docs) - set(need))
        rng.shuffle(rest)
        keep = need + rest[:max(0, PROFILES[profile]["T3_docs"] - len(need))]
        data["docs"] = [docs[d] for d in sorted(keep)]
    else:
        data = _split_groups(read_jsonl(os.path.join(src, f"{task.lower()}.jsonl")), task, caps, rng)
    meta.update(task=task, dataset=dataset, profile=profile, sizes={k: len(v) for k, v in data.items()})
    return data, meta


# ================================================================== пул моделей: етапи і сумісність із задачами

TASKS = ["T1", "T2", "T3", "T4"]

MODELS = {
    # код: (етап, назва, де в лекціях і в цьому файлі, задачі)
    "sparse":   ("A", "розріджений бейзлайн задачі", "L1; L3, картка B1", "T1 T2 T3 T4"),
    "ppmi_svd": ("B", "PPMI + усічене SVD", "L3, картка A1", "T1 T2 T3 T4"),
    "sgns":     ("B", "word2vec skip-gram з негативним семплюванням (SGNS)", "L2, картки A2, A3", "T1 T2 T3 T4"),
    "cbow":     ("B", "word2vec CBOW з негативним семплюванням", "L2, картка A2′", "T1 T2 T3 T4"),
    "glove":    ("B", "GloVe (зважена регресія на log лічильників співзустрічності)", "L3, картка A4", "T1 T2 T3 T4"),
    "fasttext": ("B", "fastText (вектори символьних n-грам)", "L3, картка A5", "T1 T2 T3 T4"),
    "pretrained": ("B", "готові вектори fastText wiki.uk.align (перші 50 тис. слів, як у демо L3)", "L3, демо розділ 4; load_pretrained", "T1 T2 T3 T4"),
    "rnn":      ("R", "(bi-)RNN — проста рекурентна мережа", 'L4, картки 1, 1б; RecurrentLayer("rnn")', "T1 T2 T3 T4"),
    "lstm":     ("R", "(bi-)LSTM", 'L4, картки 2, 1б; RecurrentLayer("lstm")', "T1 T2 T3 T4"),
    "gru":      ("R", "(bi-)GRU", 'L4, картки 3, 1б; RecurrentLayer("gru")', "T1 T2 T3 T4"),
    "s4d":      ("S1", "S4D (діагональна SSM, параметри не залежать від токена)", "L4, картка 4; S4DLayer", "T1 T2 T3 T4"),
    "mamba":    ("S2", "Mamba-блок (селективна SSM)", "L4, картка 5; MambaBlockScratch", "T1 T2 T3 T4"),
    "mamba2":   ("S2", "Mamba-2 (один кран на голову, матричний стан)", "L4, картка 5 і розділ порівняння; Mamba2Layer", "T1 T2 T3 T4"),
    "mamba3":   ("S2", "Mamba-3 (трапецієподібний крок, обертання стану)", "L4, картка 5; Mamba3Layer", "T1 T2 T3 T4"),
    "linattn":  ("S1", "лінійна увага (матрична пам'ять S += v kᵀ)", "L4, картка 6; LinearAttentionLayer", "T1 T2 T3 T4"),
    "deltanet": ("S1", "DeltaNet (дельта-правило)", "L4, картка 7; DeltaNetLayer", "T1 T2 T3 T4"),
    "gdn":      ("S2", "Gated DeltaNet (дельта-правило + одне забування α_t на голову)", "L4, картка 8; GatedDeltaNetLayer", "T1 T2 T3 T4"),
    "kda":      ("S2", "KDA (Kimi Delta Attention: забування по кожному виміру ключа)", "L4, картка 9; KDALayer", "T1 T2 T3 T4"),
}


def models_for(task, stage):
    return [m for m, (st, _, _, ts) in MODELS.items() if st == stage and task in ts.split()]


# Сімейства SSM-подібних шарів: S1 (слабша) і S2 (сильніша) беруться з одного сімейства, щоб різниця була в одному механізмі.
FAMILIES = {
    "ssm":    ["s4d", "mamba", "mamba2", "mamba3"],          # вектор стану, кран a_t; S2 додає селективність (і далі)
    "matrix": ["linattn", "deltanet", "gdn", "kda"],         # матрична пам'ять S; S2 додає забування (і дельта-правило)
}


def family(code):
    return next(f for f, ms in FAMILIES.items() if code in ms)


def check_choice(task, choice):
    """choice: {"B1": код, "B2": код, "R": код, "BI": True/False, "S1": код, "S2": код}. B1, B2 — дві різні моделі ембедингів;
    BI — двонапрямна рекурентна модель (bi-). Падає з поясненням, якщо модель не з того етапу, несумісна з задачею,
    B1 = B2, S1 і S2 з різних сімейств або BI у T2."""
    for stage in ("B1", "B2", "R", "S1", "S2"):
        m, pool = choice.get(stage), models_for(task, stage.rstrip("12") if stage.startswith("B") else stage)
        if m not in pool:
            raise ValueError(f"етап {stage}: '{m}' не можна обрати в {task}; можна: {pool}")
    if choice["B1"] == choice["B2"]:
        raise ValueError("B1 і B2 мають бути різними моделями ембедингів")
    if choice.get("BI") and task == "T2":
        raise ValueError("у T2 рекурентна модель лише однонапрямна: зворотний напрям уже бачив наступне слово")
    if family(choice["S1"]) != family(choice["S2"]):
        raise ValueError(f"S1 і S2 мають бути з одного сімейства: {FAMILIES}")
    return True


def make_seq_layer(code, d, max_len=None, hidden=None, d_state=8, n_heads=2, d_head=16, bidirectional=False):
    """Еталонний шар етапу R, S1 або S2 за кодом. Вихід (B, T, d_out): d_out = hidden (×2, якщо bidirectional) або d."""
    hidden = hidden or d
    match code:
        case "rnn" | "lstm" | "gru":
            return RecurrentLayer(code, d, hidden, bidirectional=bidirectional, max_len=max_len)
        case "s4d":
            return S4DLayer(d, d_state=d_state, max_len=max_len)
        case "mamba":
            return MambaBlockScratch(d, d_state=d_state, max_len=max_len)
        case "mamba2":
            return Mamba2Layer(d, n_heads=n_heads, d_head=d_head, d_state=d_state, max_len=max_len)
        case "mamba3":
            return Mamba3Layer(d, n_heads=n_heads, d_head=d_head, d_state=d_state, max_len=max_len)
        case "linattn":
            return LinearAttentionLayer(d, n_heads=n_heads, d_head=d_head, max_len=max_len)
        case "deltanet":
            return DeltaNetLayer(d, n_heads=n_heads, d_head=d_head, max_len=max_len)
        case "gdn":
            return GatedDeltaNetLayer(d, n_heads=n_heads, d_head=d_head, max_len=max_len)
        case "kda":
            return KDALayer(d, n_heads=n_heads, d_head=d_head, max_len=max_len)
        case _:
            raise ValueError(f"невідомий код моделі: {code}")


def load_pretrained(n_words=50_000, cache=None,
                    url="https://dl.fbaipublicfiles.com/fasttext/vectors-aligned/wiki.uk.align.vec"):
    """Готові вирівняні вектори fastText (300 вимірів): перші n_words рядків по HTTP, як у демо L3. ≈ 55 МБ трафіку один раз.
    -> (words: list[str], M: torch.Tensor (n_words, 300)). Кеш: uk_align_<n_words/1000>k.pt."""
    cache = cache or f"uk_align_{n_words // 1000}k"
    if os.path.exists(cache + ".pt"):
        words, M = torch.load(cache + ".pt")
        return words, M
    import io
    import urllib.request
    words, rows, seen = [], [], set()
    with urllib.request.urlopen(url, timeout=60) as resp:
        f = io.TextIOWrapper(resp, encoding="utf-8", errors="replace", newline="\n")
        _, dim = map(int, f.readline().split())
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) != dim + 1 or parts[0] in seen:
                continue
            seen.add(parts[0]); words.append(parts[0]); rows.append([float(v) for v in parts[1:]])
            if len(words) >= n_words:
                break
    M = torch.tensor(rows, dtype=torch.float32)
    torch.save((words, M), cache + ".pt")
    return words, M


# ================================================================== етап B: перевірка ембедингів (однакова для всіх задач)

NEIGHBOUR_WORDS = ["київ", "україна", "гривня", "футбол", "вода", "добрий", "говорити", "червоний", "лікар", "зима"]
PROBE_TAGS = ["NOUN", "VERB", "ADJ", "ADV", "PROPN", "PRON", "ADP", "CCONJ", "SCONJ", "PART", "DET", "NUM", "AUX"]


def load_probe(pool="pool_public", min_count=3):
    """Слово -> частина мови (UPOS) для зондувального класифікатора: найчастіший тег слова в трибанку ud-uk-iu.
    Береться pool/probe_pos.tsv, якщо є, інакше рахується з pool/ud-uk-iu/t4.jsonl. Слова — як після tokenize."""
    path = os.path.join(pool, "probe_pos.tsv")
    if os.path.exists(path):
        return dict(line.rstrip("\n").split("\t") for line in open(path, encoding="utf-8") if line.strip())
    cnt = defaultdict(Counter)
    for r in read_jsonl(os.path.join(pool, "ud-uk-iu", "t4.jsonl")):
        for w, t in zip(r["tokens"], r["tags"]):
            cnt[normalize(w)][t] += 1
    out = {}
    for w, c in cnt.items():
        tag, n = c.most_common(1)[0]
        if sum(c.values()) >= min_count and tag in PROBE_TAGS and WORD.fullmatch(w):
            out[w] = tag
    return out


def eval_embeddings(words, M, probe, test_tokens, query_words=NEIGHBOUR_WORDS, k=5, epochs=200, seed=0):
    """Однакова для всіх перевірка моделі ембедингів. words: список слів, M: (len(words), dim).
    -> {"coverage": частка токенів test з вектором, "probe_acc": точність зондувального класифікатора частини мови
        на відкладених словах, "probe_words": скільки слів у зонді, "neighbours": {слово: k найближчих за косинусом}}."""
    M = torch.as_tensor(M, dtype=torch.float32)
    idx = {w: i for i, w in enumerate(words)}
    cov = sum(t in idx for t in test_tokens) / max(len(test_tokens), 1)
    Mn = F.normalize(M, dim=-1)
    neigh = {}
    for q in query_words:
        if q in idx:
            sims = Mn @ Mn[idx[q]]
            sims[idx[q]] = -2
            neigh[q] = [words[j] for j in sims.topk(k).indices.tolist()]
        else:
            neigh[q] = None                                               # слова немає у словнику моделі
    # зонд: логістична регресія «вектор слова -> частина мови»; слова діляться на train / test за хешем (однаково для всіх)
    pairs = [(w, PROBE_TAGS.index(t)) for w, t in sorted(probe.items()) if w in idx]
    tr = [p for p in pairs if _seed(p[0], "probe") % 5]
    te = [p for p in pairs if not _seed(p[0], "probe") % 5]
    acc = float("nan")
    if tr and te:
        g = torch.Generator().manual_seed(seed)
        X = lambda ps: Mn[[idx[w] for w, _ in ps]]
        y = lambda ps: torch.tensor([c for _, c in ps])
        clf = nn.Linear(M.shape[1], len(PROBE_TAGS))
        nn.init.normal_(clf.weight, std=0.01, generator=g); nn.init.zeros_(clf.bias)
        opt = torch.optim.Adam(clf.parameters(), lr=0.05, weight_decay=1e-4)
        Xtr, ytr = X(tr), y(tr)
        for _ in range(epochs):
            opt.zero_grad(); F.cross_entropy(clf(Xtr), ytr).backward(); opt.step()
        with torch.no_grad():
            acc = (clf(X(te)).argmax(-1) == y(te)).float().mean().item()
    return {"coverage": cov, "probe_acc": acc, "probe_words": len(pairs), "neighbours": neigh}


def init_embedding(itos, words, M, seed=0, pad_idx=0):
    """Стартова таблиця nn.Embedding для словника itos з векторів (words, M): рядок слова = його вектор,
    слова без вектора — випадкові з тим самим розкидом; рядок pad_idx (<pad>) — нулі (None — без паддингу, як у T2).
    -> (tensor (len(itos), dim), частка знайдених)."""
    M = torch.as_tensor(M, dtype=torch.float32)
    idx = {w: i for i, w in enumerate(words)}
    g = torch.Generator().manual_seed(seed)
    E = torch.randn(len(itos), M.shape[1], generator=g) * M.std()
    found = 0
    for i, w in enumerate(itos):
        if w in idx:
            E[i] = M[idx[w]]; found += 1
    if pad_idx is not None:
        E[pad_idx] = 0
    return E, found / max(len(itos), 1)


# ================================================================== бонус: синтетичний тест «чорна скринька»
# Ви пишете генератор даних make_data(n, seed) -> (x (n, T) long, y (n,) long, V) або (x, y, V, group (n,)):
# group — тип запиту, щоб бачити точність окремо по типах. Відповідь — один токен з останньої позиції.

def layer_factory(code):
    """Фабрика make_layer(d, n_heads) -> шар моделі code. Чорна скринька на захисті — така сама фабрика з прихованим кодом."""
    return lambda d, n_heads: make_seq_layer(code, d=d, hidden=d, d_state=8, n_heads=n_heads, d_head=d // n_heads)


class SynthNet(nn.Module):
    """Ембединги -> n_layers шарів з make_layer -> відповідь з останньої позиції."""
    def __init__(self, make_layer, V, d=32, n_layers=2, n_heads=2):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.layers = nn.ModuleList([make_layer(d, n_heads) for _ in range(n_layers)])
        self.head = nn.Linear(getattr(self.layers[-1], "d_out", d), V)

    def forward(self, x):
        h = self.emb(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(h[:, -1])


def train_synthetic(make_layer, make_data, n_layers=2, n_heads=2, d=32, steps=3000, batch=64, lr=3e-3, seed=0):
    """Навчає SynthNet(make_layer) на make_data(20000, seed=1), рахує точність на make_data(1000, seed=2).
    make_layer — фабрика (layer_factory(code) або чорна скринька) чи просто код моделі.
    seed змінює лише початкові ваги (дані — завжди seed=1 / seed=2).
    -> (модель, {"acc": точність на test, "acc_train": на перших 1000 прикладах train, "acc_by_group": {група: точність на test},
    "sec": секунд}). ≈ 1–4 хв на CPU для 3000 кроків."""
    if isinstance(make_layer, str):
        make_layer = layer_factory(make_layer)
    torch.manual_seed(seed)
    xtr, ytr, V, *_ = make_data(20000, seed=1)
    xte, yte, _, *gte = make_data(1000, seed=2)
    model = SynthNet(make_layer, V, d=d, n_layers=n_layers, n_heads=n_heads)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    t0 = time.time()
    for _ in range(steps):
        i = torch.randint(0, len(xtr), (batch,))
        loss = F.cross_entropy(model(xtr[i]), ytr[i])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval()
    with torch.no_grad():
        ok = (model(xte).argmax(-1) == yte).float()
        acc_train = (model(xtr[:1000]).argmax(-1) == ytr[:1000]).float().mean().item()
    out = {"acc": ok.mean().item(), "acc_train": acc_train, "sec": time.time() - t0}
    if gte:
        out["acc_by_group"] = {int(g): ok[gte[0] == g].mean().item() for g in gte[0].unique()}
    return model, out


def check_against_reference(mine, ref, x, *args, tol=1e-5):
    """Звірка вашої реалізації з еталоном: однакові ваги (скопіюйте заздалегідь), той самий вхід x.
    Повертає max |різниця| і падає, якщо вона ≥ tol."""
    with torch.no_grad():
        a, b = mine(x, *args), ref(x, *args)
    a = a[0] if isinstance(a, tuple) else a
    b = b[0] if isinstance(b, tuple) else b
    err = (a - b).abs().max().item()
    print(f"max |різниця| = {err:.2e} ({'OK' if err < tol else 'НЕ ЗБІГАЄТЬСЯ'})")
    assert err < tol, err
    return err



# ================================================================== допоміжне

def _uniform(*shape, h):
    """Ініціалізація як у PyTorch для рекурентних шарів: U(−1/√h, 1/√h)."""
    return nn.Parameter(torch.empty(*shape).uniform_(-1 / math.sqrt(h), 1 / math.sqrt(h)))


def _check_len(T, max_len):
    if max_len is not None and T > max_len:
        raise ValueError(f"довжина T = {T} > max_len = {max_len}: обріжте послідовності (ручка бюджету MAX_TOKENS / SEQ)")


def last_valid(out, lengths):
    """Вихід на останньому реальному токені кожного рядка батча.

    out: (B, T, d), lengths: (B,) — кількість реальних токенів (доповнення праворуч) -> (B, d)."""
    idx = (lengths.to(out.device).long() - 1).clamp(min=0)
    return out[torch.arange(out.shape[0], device=out.device), idx]


class RMSNorm(nn.Module):
    """y = g ⊙ x / sqrt(mean(x²) + eps). Форма (..., d) -> (..., d)."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.g * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def causal_conv(u, w, bias=None):
    """Поканальна каузальна згортка: y_t = Σ_j w[:, j] · u_{t−k+1+j} (лише минуле і поточний токен).

    u: (B, T, D), w: (D, k) — вікно від старого до нового, bias: (D,) або None -> (B, T, D)."""
    k = w.shape[-1]
    win = F.pad(u, (0, 0, k - 1, 0)).unfold(1, k, 1)          # (B, T, D, k)
    y = (win * w).sum(-1)
    return y if bias is None else y + bias


# ================================================================== рекурентні комірки
# Кожна комірка — ОДИН крок. Щоб не множити W x_t на кожному кроці окремо, крок розбито на дві частини:
#   proj_input(x)       — W_• x + b_• для всіх t одразу: (B, T, d) -> (B, T, G*h)   (G — кількість гейтів)
#   recur(wx_t, state)  — решта кроку з передактивацією входу wx_t: (B, G*h)
#   forward(x_t, state) = recur(proj_input(x_t), state) — звичайний виклик «один крок».
# Стан: RNN, GRU — тензор h (B, h); LSTM — пара (h, c).

def _ref_param(ref, base, suffix):
    """Ваги з nn.RNNCell / nn.LSTMCell / nn.GRUCell (weight_ih) або з nn.RNN / nn.LSTM / nn.GRU (weight_ih_l0[_reverse])."""
    for name in (base + suffix, base):
        if hasattr(ref, name):
            return getattr(ref, name)
    raise AttributeError(f"{type(ref).__name__}: немає {base}{suffix}")


class RNNCellScratch(nn.Module):
    """Проста RNN, один крок:  h_t = tanh(W x_t + U h_{t−1} + b).

    Форми: x_t (B, d_in), h (B, d_hidden) -> h_t (B, d_hidden).
    Параметри: W (d_hidden, d_in), U (d_hidden, d_hidden), b (d_hidden). Ручка бюджету: d_hidden."""

    n_gates = 1

    def __init__(self, d_in, d_hidden):
        super().__init__()
        self.d_in, self.d_hidden = d_in, d_hidden
        self.W = _uniform(d_hidden, d_in, h=d_hidden)
        self.U = _uniform(d_hidden, d_hidden, h=d_hidden)
        self.b = nn.Parameter(torch.zeros(d_hidden))

    def init_state(self, B, like):
        return like.new_zeros(B, self.d_hidden)

    def output(self, state):
        return state

    def proj_input(self, x):
        return x @ self.W.T + self.b

    def recur(self, wx_t, h):
        return torch.tanh(wx_t + h @ self.U.T)

    def forward(self, x_t, state=None):
        state = self.init_state(x_t.shape[0], x_t) if state is None else state
        return self.recur(self.proj_input(x_t), state)

    @torch.no_grad()
    def copy_from_torch(self, ref, suffix="_l0"):
        """Скопіювати ваги з nn.RNNCell або nn.RNN (tanh). У PyTorch два зсуви: b = b_ih + b_hh."""
        self.W.copy_(_ref_param(ref, "weight_ih", suffix)); self.U.copy_(_ref_param(ref, "weight_hh", suffix))
        self.b.copy_(_ref_param(ref, "bias_ih", suffix) + _ref_param(ref, "bias_hh", suffix))
        return self


LSTM_GATES = "figo"


class LSTMCellScratch(nn.Module):
    """LSTM, один крок (порядок гейтів у цьому файлі: f, i, g, o):

        f_t = σ(W_f x_t + U_f h_{t−1} + b_f)     скільки старої пам'яті лишити
        i_t = σ(W_i x_t + U_i h_{t−1} + b_i)     скільки нового записати
        g_t = tanh(W_g x_t + U_g h_{t−1} + b_g)  що записати
        o_t = σ(W_o x_t + U_o h_{t−1} + b_o)     скільки показати назовні
        c_t = f_t ⊙ c_{t−1} + i_t ⊙ g_t,   h_t = o_t ⊙ tanh(c_t)

    Форми: x_t (B, d_in), стан (h, c) — по (B, d_hidden) -> (h_t, c_t).
    Параметри: W[•] (d_hidden, d_in), U[•] (d_hidden, d_hidden), b[•] (d_hidden); b_f = 1 на старті.
    Ручка бюджету: d_hidden. Звірка: copy_from_torch(nn.LSTMCell або nn.LSTM) — у PyTorch порядок i, f, g, o."""

    n_gates = 4

    def __init__(self, d_in, d_hidden, forget_bias=1.0):
        super().__init__()
        self.d_in, self.d_hidden = d_in, d_hidden
        self.W = nn.ParameterDict({g: _uniform(d_hidden, d_in, h=d_hidden) for g in LSTM_GATES})
        self.U = nn.ParameterDict({g: _uniform(d_hidden, d_hidden, h=d_hidden) for g in LSTM_GATES})
        self.b = nn.ParameterDict({g: nn.Parameter(torch.zeros(d_hidden)) for g in LSTM_GATES})
        with torch.no_grad():
            self.b["f"].fill_(forget_bias)

    def init_state(self, B, like):
        z = like.new_zeros(B, self.d_hidden)
        return (z, z.clone())

    def output(self, state):
        return state[0]

    def proj_input(self, x):                                                     # (..., d_in) -> (..., 4h)
        return torch.cat([x @ self.W[g].T + self.b[g] for g in LSTM_GATES], dim=-1)

    def recur(self, wx_t, state):
        h, c = state
        U = torch.cat([self.U[g] for g in LSTM_GATES], dim=0)                    # (4h, h)
        f, i, g, o = (wx_t + h @ U.T).chunk(4, dim=-1)
        f, i, g, o = torch.sigmoid(f), torch.sigmoid(i), torch.tanh(g), torch.sigmoid(o)
        c = f * c + i * g                                                        # c_t = f ⊙ c_{t−1} + i ⊙ g
        h = o * torch.tanh(c)                                                    # h_t = o ⊙ tanh(c_t)
        return (h, c)

    def forward(self, x_t, state=None):
        state = self.init_state(x_t.shape[0], x_t) if state is None else state
        return self.recur(self.proj_input(x_t), state)

    @torch.no_grad()
    def copy_from_torch(self, ref, suffix="_l0"):
        """Ваги з nn.LSTMCell або nn.LSTM; suffix="_l0_reverse" — зворотний напрям двонапрямної LSTM."""
        W, U = _ref_param(ref, "weight_ih", suffix).chunk(4), _ref_param(ref, "weight_hh", suffix).chunk(4)
        b = (_ref_param(ref, "bias_ih", suffix) + _ref_param(ref, "bias_hh", suffix)).chunk(4)
        for j, g in enumerate("ifgo"):                                           # порядок PyTorch
            self.W[g].copy_(W[j]); self.U[g].copy_(U[j]); self.b[g].copy_(b[j])
        return self


class GRUCellScratch(nn.Module):
    """GRU, один крок (z — частка НОВОГО, як у лекції):

        z_t = σ(W_z x_t + U_z h_{t−1} + b_z),   r_t = σ(W_r x_t + U_r h_{t−1} + b_r)
        h̃_t = tanh(W_h x_t + b_h + r_t ⊙ (U_h h_{t−1} + c_h))
        h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ h̃_t

    Форми: x_t (B, d_in), h (B, d_hidden) -> h_t (B, d_hidden). Ручка бюджету: d_hidden.
    Звірка з PyTorch: там z_torch — частка СТАРОГО, тому z_наш = 1 − z_torch (ваги z копіюються зі знаком мінус),
    а r множить (U_h h + c_h) — зсув c_h = b_hn стоїть усередині."""

    n_gates = 3

    def __init__(self, d_in, d_hidden):
        super().__init__()
        self.d_in, self.d_hidden = d_in, d_hidden
        self.W = nn.ParameterDict({g: _uniform(d_hidden, d_in, h=d_hidden) for g in "zrh"})
        self.U = nn.ParameterDict({g: _uniform(d_hidden, d_hidden, h=d_hidden) for g in "zrh"})
        self.b = nn.ParameterDict({g: nn.Parameter(torch.zeros(d_hidden)) for g in "zrh"})
        self.c_h = nn.Parameter(torch.zeros(d_hidden))

    def init_state(self, B, like):
        return like.new_zeros(B, self.d_hidden)

    def output(self, state):
        return state

    def proj_input(self, x):                                                     # (..., d_in) -> (..., 3h)
        return torch.cat([x @ self.W[g].T + self.b[g] for g in "zrh"], dim=-1)

    def recur(self, wx_t, h):
        U = torch.cat([self.U[g] for g in "zrh"], dim=0)                         # (3h, h)
        wz, wr, wh = wx_t.chunk(3, dim=-1)
        uz, ur, uh = (h @ U.T).chunk(3, dim=-1)
        z, r = torch.sigmoid(wz + uz), torch.sigmoid(wr + ur)
        h_tilde = torch.tanh(wh + r * (uh + self.c_h))
        return (1 - z) * h + z * h_tilde

    def forward(self, x_t, state=None):
        state = self.init_state(x_t.shape[0], x_t) if state is None else state
        return self.recur(self.proj_input(x_t), state)

    @torch.no_grad()
    def copy_from_torch(self, ref, suffix="_l0"):
        """Ваги з nn.GRUCell або nn.GRU (порядок PyTorch: r, z, n)."""
        Wr, Wz, Wn = _ref_param(ref, "weight_ih", suffix).chunk(3)
        Ur, Uz, Un = _ref_param(ref, "weight_hh", suffix).chunk(3)
        bir, biz, bin_ = _ref_param(ref, "bias_ih", suffix).chunk(3)
        bhr, bhz, bhn = _ref_param(ref, "bias_hh", suffix).chunk(3)
        self.W["z"].copy_(-Wz); self.U["z"].copy_(-Uz); self.b["z"].copy_(-(biz + bhz))   # z_наш = 1 − z_torch
        self.W["r"].copy_(Wr); self.U["r"].copy_(Ur); self.b["r"].copy_(bir + bhr)
        self.W["h"].copy_(Wn); self.U["h"].copy_(Un); self.b["h"].copy_(bin_); self.c_h.copy_(bhn)
        return self


CELLS = {"rnn": RNNCellScratch, "lstm": LSTMCellScratch, "gru": GRUCellScratch}


def _reverse_index(B, T, lengths, device):
    """Індекси, що розвертають кожен рядок у межах його довжини: t -> L−1−t для t < L, решта на місці."""
    t = torch.arange(T, device=device).expand(B, T)
    if lengths is None:
        return T - 1 - t
    L = lengths.to(device).long()[:, None]
    return torch.where(t < L, L - 1 - t, t)


class RecurrentLayer(nn.Module):
    """Прогін рекурентної комірки по T: (B, T, d_in) -> (B, T, d_out).

    cell: "rnn" | "lstm" | "gru". Однонапрямний шар: d_out = d_hidden, вихід на кроці t — h_t (бачить x_1..x_t).
    bidirectional=True (BiRNN / BiLSTM / BiGRU): дві незалежні комірки, → зліва направо і ← справа наліво,
    на кожній позиції склеєні стани [h→_t ; h←_t]: d_out = 2·d_hidden.
    lengths (B,) — кількість реальних токенів при доповненні праворуч: зворотний напрям стартує з
    ОСТАННЬОГО РЕАЛЬНОГО токена, а не з доповнення. Вихід на позиціях доповнення не використовуйте.
    Вектор речення: sentence_vector(out, lengths) — h→ на останньому реальному токені (+ h← на першому).
    Генерація (LM, лише однонапрямно): state = init_state(B, like); y_t, state = step(x_t, state).
    Ручки бюджету: d_hidden, max_len (довша послідовність — помилка, обріжте вхід).
    Звірка з PyTorch: copy_from_torch(nn.RNN / nn.LSTM / nn.GRU з тим самим bidirectional, batch_first=True)."""

    def __init__(self, cell, d_in, d_hidden, bidirectional=False, max_len=None):
        super().__init__()
        Cell = CELLS[cell]
        self.cell_type, self.bidirectional, self.max_len = cell, bidirectional, max_len
        self.d_hidden = d_hidden
        self.d_out = d_hidden * (2 if bidirectional else 1)
        self.fwd = Cell(d_in, d_hidden)
        self.bwd = Cell(d_in, d_hidden) if bidirectional else None

    @staticmethod
    def _run(cell, x):
        wx = cell.proj_input(x)                              # (B, T, G*h): W_• x_t + b_• для всіх t одразу
        state = cell.init_state(x.shape[0], x)
        hs = []
        for t in range(x.shape[1]):                          # явний цикл по часу
            state = cell.recur(wx[:, t], state)
            hs.append(cell.output(state))
        return torch.stack(hs, dim=1), state

    def forward(self, x, lengths=None):
        _check_len(x.shape[1], self.max_len)
        out, _ = self._run(self.fwd, x)
        if not self.bidirectional:
            return out
        idx = _reverse_index(x.shape[0], x.shape[1], lengths, x.device)[..., None]
        x_rev = x.gather(1, idx.expand(-1, -1, x.shape[2]))
        out_rev, _ = self._run(self.bwd, x_rev)
        out_bwd = out_rev.gather(1, idx.expand(-1, -1, out_rev.shape[2]))       # назад у природний порядок
        return torch.cat([out, out_bwd], dim=-1)

    def sentence_vector(self, out, lengths=None):
        """(B, T, d_out) -> (B, d_out): [h→ на останньому реальному токені ; h← на першому]."""
        if lengths is None:
            lengths = torch.full((out.shape[0],), out.shape[1], dtype=torch.long)
        h_fwd = last_valid(out[..., :self.d_hidden], lengths)
        if not self.bidirectional:
            return h_fwd
        return torch.cat([h_fwd, out[:, 0, self.d_hidden:]], dim=-1)

    def init_state(self, B, like):
        return self.fwd.init_state(B, like)

    def step(self, x_t, state):
        """Один крок генерації: x_t (B, d_in) -> (y_t (B, d_hidden), новий стан)."""
        if self.bidirectional:
            raise RuntimeError("двонапрямний шар не генерує: зворотний напрям бачить майбутнє")
        state = self.fwd(x_t, state)
        return self.fwd.output(state), state

    @torch.no_grad()
    def copy_from_torch(self, ref):
        self.fwd.copy_from_torch(ref, "_l0")
        if self.bidirectional:
            self.bwd.copy_from_torch(ref, "_l0_reverse")
        return self


# ================================================================== скан

def sequential_scan(a, b, h0=None):
    """h_t = a_t ⊙ h_{t−1} + b_t, h_0 = 0 (або h0), уздовж осі 1. a, b: (B, T, ...) -> h: (B, T, ...). T кроків."""
    h = torch.zeros_like(b[:, 0]) if h0 is None else h0
    hs = []
    for t in range(a.shape[1]):
        h = a[:, t] * h + b[:, t]
        hs.append(h)
    return torch.stack(hs, dim=1)


def parallel_scan(a, b):
    """Той самий результат, що sequential_scan (з h_0 = 0), за ceil(log2 T) раундів (Hillis–Steele).

    Пара (a_t, b_t) — «інструкція» h -> a_t h + b_t; склейка двох підряд:
    (a1, b1) • (a2, b2) = (a1 a2, a2 b1 + b2); нейтральна пара (1, 0).
    Раунд зі зсувом k: позиція t склеює пару з позиції t−k (ліва) зі своєю (права). a, b: (B, T, ...)."""
    T, k = a.shape[1], 1
    while k < T:
        a_prev = torch.cat([torch.ones_like(a[:, :k]), a[:, :-k]], dim=1)
        b_prev = torch.cat([torch.zeros_like(b[:, :k]), b[:, :-k]], dim=1)
        a, b = a_prev * a, a * b_prev + b                    # праворуч a — ще старе
        k *= 2
    return b                                                 # другий елемент пари «кроки 1..t» = h_t


# ================================================================== SSM-подібні шари
# Усі мають однаковий інтерфейс:  (B, T, d) -> (B, T, d)
#   residual=True:  y = x + mixer(RMSNorm(x))    (як блок у стеку; для одного шару без залишку — residual=False)
#   step(x_t, state) -> (y_t, state)            покрокова генерація зі станом СТАЛОГО розміру
#   init_state(B, like)                         нульовий стан
#   max_len                                      ручка бюджету: довша послідовність — помилка

class _SeqLayer(nn.Module):
    def __init__(self, d, residual, max_len):
        super().__init__()
        self.d, self.residual, self.max_len = d, residual, max_len
        self.norm = RMSNorm(d) if residual else nn.Identity()

    def forward(self, x, **kw):
        _check_len(x.shape[1], self.max_len)
        y = self._mix(self.norm(x), **kw)
        return x + y if self.residual else y

    def step(self, x_t, state):
        y_t, state = self._mix_step(self.norm(x_t), state)
        return (x_t + y_t if self.residual else y_t), state


class S4DLayer(_SeqLayer):
    """S4D-Real: діагональна LTI SSM — кран і запис ОДНАКОВІ для всіх токенів. Поканально, D = d каналів, по N станів:

        A = −exp(A_log) (A_n = −(n+1) на старті),  Δ = exp(log_dt),  a = exp(Δ A),  b = (a − 1)/A · B  (ZOH)
        h_t = a ⊙ h_{t−1} + b x_t,      y_t = Σ_n C_n h_{t,n} + D_skip x_t

    Форми: x (B, T, d) -> (B, T, d); стан h (B, d, N). Канали змішує out_proj (mix=True: y -> Linear(GELU(y))).
    forward(x, mode=...): "recurrent" — цикл (так іде генерація), "scan" — parallel_scan, "conv" — згортка з ядром
    K_j = Σ_n C_n a_n^j b_n через FFT (можлива лише тому, що a, b не залежать від токена). Усі три збігаються.
    Ручки бюджету: d_state (N), max_len."""

    def __init__(self, d, d_state=16, dt_min=1e-3, dt_max=1e-1, mix=True, residual=True, max_len=None):
        super().__init__(d, residual, max_len)
        N = d_state
        self.N = N
        self.A_log = nn.Parameter(torch.log(torch.arange(1, N + 1, dtype=torch.float32)).repeat(d, 1))   # (d, N)
        self.B = nn.Parameter(torch.ones(d, N))
        self.C = nn.Parameter(torch.randn(d, N) / math.sqrt(N))
        self.log_dt = nn.Parameter(torch.empty(d).uniform_(math.log(dt_min), math.log(dt_max)))
        self.D_skip = nn.Parameter(torch.ones(d))
        self.out_proj = nn.Linear(d, d) if mix else None

    def discretize(self):
        """-> (a, b), обидва (d, N): a = e^{ΔA} у (0, 1), b = (e^{ΔA} − 1)/A · B ≈ Δ B."""
        A = -torch.exp(self.A_log)
        dt = torch.exp(self.log_dt)[:, None]
        a = torch.exp(dt * A)
        return a, (a - 1) / A * self.B

    def _out(self, y):
        return self.out_proj(F.gelu(y)) if self.out_proj is not None else y

    def _mix(self, x, mode="scan"):
        a, b = self.discretize()
        if mode == "conv":
            T = x.shape[1]
            powers = a[..., None] ** torch.arange(T, device=x.device, dtype=x.dtype)     # (d, N, T)
            K = torch.einsum("dn,dnt->dt", self.C * b, powers)                            # (d, T)
            xf = torch.fft.rfft(x.transpose(1, 2), n=2 * T)                               # нулі праворуч: без «загортання»
            y = torch.fft.irfft(xf * torch.fft.rfft(K, n=2 * T), n=2 * T)[..., :T].transpose(1, 2)
            return self._out(y + self.D_skip * x)
        a_all = a.expand(x.shape[0], x.shape[1], -1, -1)                                  # (B, T, d, N)
        bx = b * x[..., None]                                                             # (B, T, d, N)
        if mode == "scan":
            h = parallel_scan(a_all, bx)
        elif mode == "recurrent":
            h = sequential_scan(a_all, bx)
        else:
            raise ValueError(mode)
        return self._out((h * self.C).sum(-1) + self.D_skip * x)

    def init_state(self, B, like):
        return like.new_zeros(B, self.d, self.N)

    def _mix_step(self, x_t, h):                                    # x_t (B, d), h (B, d, N)
        a, b = self.discretize()
        h = a * h + b * x_t[..., None]
        return self._out((h * self.C).sum(-1) + self.D_skip * x_t), h


class MambaBlockScratch(_SeqLayer):
    """Mamba-блок (селективна SSM, S6): Δ_t, B_t, C_t рахуються з токена. D = expand·d каналів, по N станів.

        u, z = in_proj(RMSNorm(x))                      дві гілки, кожна (B, T, D)
        u = SiLU(causal_conv(u))                        коротка згортка: d_conv останніх токенів
        Δ_t = softplus(dt_proj(δ_t)),  (δ_t, B_t, C_t) = x_proj(u_t)   — Δ низького рангу R = ceil(d/16)
        a_t = exp(Δ_t A),  b_t = Δ_t B_t u_t,  A = −exp(A_log) < 0
        h_t = a_t ⊙ h_{t−1} + b_t,   y_t = C_t · h_t + D_skip u_t
        out = x + out_proj(y ⊙ SiLU(z))

    Форми: x (B, T, d) -> (B, T, d); стан генерації — (буфер згортки (B, D, d_conv−1), h (B, D, N)), сталого розміру.
    forward(x, parallel=True) — parallel_scan; parallel=False — цикл (sequential_scan); результат той самий.
    Ручки бюджету: d_state (N), expand, d_conv, max_len."""

    def __init__(self, d, d_state=16, expand=2, d_conv=4, dt_min=1e-3, dt_max=1e-1, residual=True, max_len=None):
        super().__init__(d, residual, max_len)
        D, N, R = expand * d, d_state, math.ceil(d / 16)
        self.D, self.N, self.R, self.k = D, N, R, d_conv
        self.in_proj = nn.Linear(d, 2 * D, bias=False)
        self.conv_w = nn.Parameter(torch.empty(D, d_conv).uniform_(-1 / math.sqrt(d_conv), 1 / math.sqrt(d_conv)))
        self.conv_b = nn.Parameter(torch.zeros(D))
        self.x_proj = nn.Linear(D, R + 2 * N, bias=False)
        self.dt_proj = nn.Linear(R, D)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, N + 1, dtype=torch.float32)).repeat(D, 1))
        self.D_skip = nn.Parameter(torch.ones(D))
        self.out_proj = nn.Linear(D, d, bias=False)
        dt0 = torch.exp(torch.rand(D) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        with torch.no_grad():                                          # softplus(b_dt) = dt0 на старті
            self.dt_proj.bias.copy_(dt0 + torch.log(-torch.expm1(-dt0)))

    def ssm_coeffs(self, u):
        """u (B, T, D) після згортки і SiLU -> a, b: (B, T, D, N); C_t: (B, T, N)."""
        delta, Bm, Cm = self.x_proj(u).split([self.R, self.N, self.N], dim=-1)
        dt = F.softplus(self.dt_proj(delta))                             # Δ_t > 0: (B, T, D)
        A = -torch.exp(self.A_log)                                       # (D, N)
        a = torch.exp(dt.unsqueeze(-1) * A)
        b = dt.unsqueeze(-1) * Bm.unsqueeze(-2) * u.unsqueeze(-1)
        return a, b, Cm

    def _mix(self, x, parallel=True):
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(causal_conv(u, self.conv_w, self.conv_b))
        a, b, Cm = self.ssm_coeffs(u)
        h = parallel_scan(a, b) if parallel else sequential_scan(a, b)   # (B, T, D, N)
        y = (h * Cm.unsqueeze(-2)).sum(-1) + self.D_skip * u
        return self.out_proj(y * F.silu(z))

    def init_state(self, B, like):
        return (like.new_zeros(B, self.D, self.k - 1), like.new_zeros(B, self.D, self.N))

    def _mix_step(self, x_t, state):
        buf, h = state
        u, z = self.in_proj(x_t).chunk(2, dim=-1)
        win = torch.cat([buf, u.unsqueeze(-1)], dim=-1)                  # (B, D, k): від старого до нового
        u = F.silu((win * self.conv_w).sum(-1) + self.conv_b)
        a, b, Cm = self.ssm_coeffs(u.unsqueeze(1))
        h = a[:, 0] * h + b[:, 0]
        y = (h * Cm[:, 0].unsqueeze(-2)).sum(-1) + self.D_skip * u
        return self.out_proj(y * F.silu(z)), (win[..., 1:], h)


class _MatrixMemory(_SeqLayer):
    """Спільне для шарів з матричною пам'яттю: проєкції q, k, v на H голів по d_head; вихід o_t = S_t q_t."""

    def __init__(self, d, n_heads, d_head, residual, max_len):
        super().__init__(d, residual, max_len)
        self.H, self.dh = n_heads, d_head
        self.qkv = nn.Linear(d, 3 * n_heads * d_head, bias=False)
        self.o = nn.Linear(n_heads * d_head, d, bias=False)

    def _qkv(self, x):                                                    # (..., d) -> 3 × (..., H, dh)
        return self.qkv(x).view(*x.shape[:-1], 3, self.H, self.dh).unbind(-3)

    def init_state(self, B, like):
        return like.new_zeros(B, self.H, self.dh, self.dh)               # (B, H, d_v, d_k)

    def _mix(self, x):
        S = self.init_state(x.shape[0], x)
        outs = []
        for t in range(x.shape[1]):                                       # той самий крок, що й у генерації
            y_t, S = self._mix_step(x[:, t], S)
            outs.append(y_t)
        return torch.stack(outs, dim=1)

    def _read(self, S, q):
        return self.o(torch.einsum("bhvk,bhk->bhv", S, q).reshape(q.shape[0], -1))


class LinearAttentionLayer(_MatrixMemory):
    """Лінійна увага: матрична пам'ять «ключ → значення», лише дописуємо:

        q_t, k_t = φ(W_q x_t), φ(W_k x_t),  φ(z) = normalize(elu(z) + 1);   v_t = W_v x_t
        S_t = S_{t−1} + v_t k_tᵀ,      o_t = S_t q_t

    Форми: x (B, T, d) -> (B, T, d); стан S (B, H, d_head, d_head) сталого розміру.
    forward_parallel(x) — та сама величина як маскована «увага» без softmax: ((Q Kᵀ) ⊙ M) V.
    Ручки бюджету: n_heads, d_head (стан H·d_head² чисел), max_len."""

    def __init__(self, d, n_heads=2, d_head=16, residual=True, max_len=None):
        super().__init__(d, n_heads, d_head, residual, max_len)

    def _proj(self, x):
        q, k, v = self._qkv(x)
        phi = lambda z: F.normalize(F.elu(z) + 1, dim=-1)                 # додатні, норма 1
        return phi(q), phi(k), v

    def _mix_step(self, x_t, S):
        q, k, v = self._proj(x_t)                                         # (B, H, dh)
        S = S + torch.einsum("bhv,bhk->bhvk", v, k)                       # S_t = S_{t−1} + v kᵀ
        return self._read(S, q), S

    def forward_parallel(self, x):
        _check_len(x.shape[1], self.max_len)
        xn = self.norm(x)
        q, k, v = (z.transpose(1, 2) for z in self._proj(xn))            # (B, H, T, dh)
        A = (q @ k.transpose(-1, -2)).tril()                              # (B, H, T, T), лише i ≤ t
        y = self.o((A @ v).transpose(1, 2).reshape(x.shape[0], x.shape[1], -1))
        return x + y if self.residual else y


class DeltaNetLayer(_MatrixMemory):
    """DeltaNet: спершу прочитати, що лежить за ключем, потім дописати лише помилку (дельта-правило):

        q_t, k_t = normalize(SiLU(W_q x_t)), normalize(SiLU(W_k x_t));  v_t = W_v x_t;  β_t = σ(W_β x_t) — на голову
        S_t = S_{t−1} + β_t (v_t − S_{t−1} k_t) k_tᵀ,      o_t = S_t q_t

    Форми: x (B, T, d) -> (B, T, d); стан S (B, H, d_head, d_head).
    Ручки бюджету: n_heads, d_head, max_len."""

    def __init__(self, d, n_heads=2, d_head=16, residual=True, max_len=None):
        super().__init__(d, n_heads, d_head, residual, max_len)
        self.w_beta = nn.Linear(d, n_heads)

    def _proj(self, x):
        q, k, v = self._qkv(x)
        return F.normalize(F.silu(q), dim=-1), F.normalize(F.silu(k), dim=-1), v

    def _mix_step(self, x_t, S):
        q, k, v = self._proj(x_t)
        beta = torch.sigmoid(self.w_beta(x_t))[..., None]                 # (B, H, 1)
        v_old = torch.einsum("bhvk,bhk->bhv", S, k)                       # 1) що вже лежить за ключем
        S = S + torch.einsum("bhv,bhk->bhvk", beta * (v - v_old), k)      # 2) дописати помилку
        return self._read(S, q), S


class GatedDeltaNetLayer(DeltaNetLayer):
    """Gated DeltaNet: дельта-правило + забування α_t (скаляр на голову):

        α_t = σ(W_α x_t + b_α),  b_α = 3 на старті (σ(3) ≈ 0.95 — спершу пам'ятаємо)
        S_t = α_t S_{t−1} + β_t (v_t − α_t S_{t−1} k_t) k_tᵀ      (= α_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ)
        o_t = S_t q_t

    α = 1 дає DeltaNet; α = 1, без віднімання S k і β = 1 — лінійну увагу.
    Форми: x (B, T, d) -> (B, T, d); стан S (B, H, d_head, d_head). Ручки бюджету: n_heads, d_head, max_len."""

    def __init__(self, d, n_heads=2, d_head=16, residual=True, max_len=None):
        super().__init__(d, n_heads, d_head, residual, max_len)
        self.w_alpha = nn.Linear(d, n_heads)
        with torch.no_grad():
            self.w_alpha.bias.fill_(3.0)

    def _mix_step(self, x_t, S):
        alpha = torch.sigmoid(self.w_alpha(x_t))[..., None, None]         # (B, H, 1, 1)
        return super()._mix_step(x_t, alpha * S)                          # 0) уся пам'ять тьмяніє, далі — дельта


class KDALayer(DeltaNetLayer):
    """KDA (Kimi Delta Attention): Gated DeltaNet, у якому забування — вектор довжини d_k (свій кран на кожен вимір ключа):

        α_t = σ(W_α↑ W_α↓ x_t + b_α) ∈ (0, 1)^{d_head},  низький ранг r;  b_α = 3 на старті (σ(3) ≈ 0.95)
        S_t = S_{t−1} Diag(α_t) + β_t (v_t − S_{t−1} Diag(α_t) k_t) k_tᵀ      (= S_{t−1} Diag(α_t)(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ)
        o_t = S_t q_t

    Стовпець j пам'яті — те, що записано через j-ту координату ключів; він множиться на своє α_{t,j}.
    α_t однакове по всіх j дає Gated DeltaNet. Картка 9 (L4).
    Форми: x (B, T, d) -> (B, T, d); стан S (B, H, d_head, d_head). Ручки бюджету: n_heads, d_head, rank, max_len."""

    def __init__(self, d, n_heads=2, d_head=16, rank=8, residual=True, max_len=None):
        super().__init__(d, n_heads, d_head, residual, max_len)
        self.w_alpha = nn.Sequential(nn.Linear(d, rank, bias=False), nn.Linear(rank, n_heads * d_head))
        with torch.no_grad():
            self.w_alpha[1].bias.fill_(3.0)

    def _mix_step(self, x_t, S):
        alpha = torch.sigmoid(self.w_alpha(x_t)).view(-1, self.H, 1, self.dh)  # (B, H, 1, d_k)
        return super()._mix_step(x_t, S * alpha)                          # 0) кожен стовпець тьмяніє зі своїм α_j, далі — дельта


class Mamba2Layer(_SeqLayer):
    """Mamba-2 (SSD): Mamba, у якій кран — одне число на голову, тож стан голови — матриця (L4, картка 5 і розділ порівняння).

        u, z = in_proj(RMSNorm(x));  u = SiLU(causal_conv(u))           u розбито на H голів по P = d_head каналів
        Δ_t = softplus(W_Δ u_t + b_Δ) — одне на голову;  (B_t, C_t) = W_BC u_t ∈ ℝ^N — спільні для голів
        a_t = exp(Δ_t A_h),  A_h = −exp(A_log_h) < 0                   одне число на голову
        S_t = a_t S_{t−1} + Δ_t u_t B_tᵀ                              S (P × N): запис «значення u_t × ключ B_t»
        y_t = S_t C_t + D_skip u_t;   out = x + out_proj(y ⊙ SiLU(z))

    Те саме, що лінійна увага зі скалярним затуханням: q = C_t, k = B_t, v = u_t.
    forward_parallel(x) — та сама величина як маскована «увага» (SSD): y = (L ⊙ C Bᵀ) (Δ u),  L_ts = a_{s+1}·…·a_t.
    Форми: x (B, T, d) -> (B, T, d); стан генерації — (буфер згортки, S (B, H, P, N)). Ручки: n_heads, d_head, d_state, max_len."""

    def __init__(self, d, n_heads=2, d_head=16, d_state=16, d_conv=4, dt_min=1e-3, dt_max=1e-1, residual=True, max_len=None):
        super().__init__(d, residual, max_len)
        H, P, N = n_heads, d_head, d_state
        self.H, self.P, self.N, self.k = H, P, N, d_conv
        D = H * P
        self.in_proj = nn.Linear(d, 2 * D, bias=False)
        self.conv_w = nn.Parameter(torch.empty(D, d_conv).uniform_(-1 / math.sqrt(d_conv), 1 / math.sqrt(d_conv)))
        self.conv_b = nn.Parameter(torch.zeros(D))
        self.bc_proj = nn.Linear(D, 2 * N, bias=False)
        self.dt_proj = nn.Linear(D, H)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, H + 1, dtype=torch.float32)))
        self.D_skip = nn.Parameter(torch.ones(H))
        self.out_proj = nn.Linear(D, d, bias=False)
        dt0 = torch.exp(torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        with torch.no_grad():                                          # softplus(b_Δ) = dt0 на старті
            self.dt_proj.bias.copy_(dt0 + torch.log(-torch.expm1(-dt0)))

    def _coeffs(self, u):
        """u (..., D) після згортки і SiLU -> Δ (..., H), a (..., H), B_t і C_t (..., N), u по головах (..., H, P)."""
        Bm, Cm = self.bc_proj(u).chunk(2, dim=-1)
        dt = F.softplus(self.dt_proj(u))
        a = torch.exp(dt * -torch.exp(self.A_log))
        return dt, a, Bm, Cm, u.view(*u.shape[:-1], self.H, self.P)

    def _write(self, dt, uh, Bm):
        return (dt[..., None, None] * uh[..., None]) * Bm[..., None, None, :]   # Δ_t u_t B_tᵀ: (B, H, P, N)

    def init_state(self, B, like):
        return (like.new_zeros(B, self.H * self.P, self.k - 1), like.new_zeros(B, self.H, self.P, self.N))

    def _conv_step(self, x_t, buf):
        u, z = self.in_proj(x_t).chunk(2, dim=-1)
        win = torch.cat([buf, u.unsqueeze(-1)], dim=-1)                  # (B, D, k): від старого до нового
        return F.silu((win * self.conv_w).sum(-1) + self.conv_b), z, win[..., 1:]

    def _out(self, S, Cm, uh, z):
        y = torch.einsum("bhpn,bn->bhp", S, Cm) + self.D_skip[:, None] * uh
        return self.out_proj(y.reshape(y.shape[0], -1) * F.silu(z))

    def _mix_step(self, x_t, state):
        buf, S = state
        u, z, buf = self._conv_step(x_t, buf)
        dt, a, Bm, Cm, uh = self._coeffs(u)
        S = a[..., None, None] * S + self._write(dt, uh, Bm)            # 1) уся голова тьмяніє на a_t  2) запис
        return self._out(S, Cm, uh, z), (buf, S)

    def _mix(self, x):
        st = self.init_state(x.shape[0], x)
        outs = []
        for t in range(x.shape[1]):                                       # той самий крок, що й у генерації
            y_t, st = self._mix_step(x[:, t], st)
            outs.append(y_t)
        return torch.stack(outs, dim=1)

    def forward_parallel(self, x):
        """SSD: без циклу по t. L_ts = exp(Σ_{r=s+1..t} log a_r) для s ≤ t, інакше 0."""
        _check_len(x.shape[1], self.max_len)
        xn = self.norm(x)
        u, z = self.in_proj(xn).chunk(2, dim=-1)
        u = F.silu(causal_conv(u, self.conv_w, self.conv_b))
        dt, a, Bm, Cm, uh = self._coeffs(u)                               # dt, a: (B, T, H); uh: (B, T, H, P)
        cum = torch.log(a).cumsum(1)                                      # (B, T, H)
        seg = cum[:, :, None, :] - cum[:, None, :, :]                     # (B, t, s, H) = Σ_{r=s+1..t} log a_r
        T = x.shape[1]
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()[None, :, :, None]
        L = torch.where(mask, torch.exp(seg.masked_fill(~mask, 0.0)), torch.zeros_like(seg))
        G = torch.einsum("btn,bsn->bts", Cm, Bm)[..., None] * L           # (B, t, s, H)
        y = torch.einsum("btsh,bshp->bthp", G, dt[..., None] * uh) + self.D_skip[:, None] * uh
        y = self.out_proj(y.reshape(*y.shape[:2], -1) * F.silu(z))
        return x + y if self.residual else y


class Mamba3Layer(Mamba2Layer):
    """Mamba-3 (спрощена): Mamba-2 + трапецієподібний крок + обертання стану (комплексний стан у дійсному записі).
    Коротку згортку лишаємо, як у Mamba-2: без неї шар не склеює сусідні токени (ключ і значення після нього)
    і на задачі пригадування вчиться значно гірше. В оригінальній Mamba-3 цю роль беруть на себе інші деталі, яких тут немає.

        λ_t = σ(W_λ u_t + b_λ) — одне на голову; b_λ = 3 на старті (λ ≈ 0.95, майже простий крок)
        S_t = a_t R(θ_t) S_{t−1} + λ_t Δ_t u_t B_tᵀ + (1 − λ_t) Δ_t a_t R(θ_t) u_{t−1} B_{t−1}ᵀ
        θ_t = Δ_t ω — кут на кожну пару вимірів стану (ω навчається); R(θ) повертає пари стовпців (2j, 2j+1) на θ_j
        y_t = S_t C_t + D_skip u_t;   out = x + out_proj(y ⊙ SiLU(z))

    λ = 1 і ω = 0 дають Mamba-2 з тими самими вагами. Обертання не змінює норму: множення на e^{iθ} — поворот, |e^{iθ}| = 1.
    Форми: як у Mamba2Layer; d_state має бути парним. Стан генерації — (буфер згортки, S, попередній запис u_{t−1} B_{t−1}ᵀ)."""

    def __init__(self, d, n_heads=2, d_head=16, d_state=16, d_conv=4, dt_min=1e-3, dt_max=1e-1, residual=True, max_len=None):
        assert d_state % 2 == 0, "d_state має бути парним (пари вимірів = комплексні числа)"
        super().__init__(d, n_heads, d_head, d_state, d_conv, dt_min, dt_max, residual, max_len)
        self.lam_proj = nn.Linear(n_heads * d_head, n_heads)
        self.omega = nn.Parameter(torch.randn(n_heads, d_state // 2) * 0.5)
        with torch.no_grad():
            self.lam_proj.bias.fill_(3.0)

    def _rotate(self, S, theta):
        """S (B, H, P, N): пара стовпців (2j, 2j+1) — комплексне число; поворот на theta (B, H, N/2)."""
        re, im = S[..., 0::2], S[..., 1::2]
        c, s = torch.cos(theta)[:, :, None], torch.sin(theta)[:, :, None]
        return torch.stack([re * c - im * s, re * s + im * c], dim=-1).flatten(-2)

    def init_state(self, B, like):
        z = like.new_zeros(B, self.H, self.P, self.N)
        return (like.new_zeros(B, self.H * self.P, self.k - 1), z, z.clone())

    def _mix_step(self, x_t, state):
        buf, S, prev = state
        u, z, buf = self._conv_step(x_t, buf)
        dt, a, Bm, Cm, uh = self._coeffs(u)
        lam = torch.sigmoid(self.lam_proj(u))[..., None, None]           # (B, H, 1, 1)
        theta = dt[..., None] * self.omega                                # (B, H, N/2)
        cur = uh[..., None] * Bm[:, None, None, :]                        # u_t B_tᵀ: (B, H, P, N)
        S = self._rotate(a[..., None, None] * S + (1 - lam) * dt[..., None, None] * a[..., None, None] * prev, theta)
        S = S + lam * dt[..., None, None] * cur                           # трапеція: поточний запис з вагою λ, попередній — 1 − λ
        return self._out(S, Cm, uh, z), (buf, S, cur)

    def forward_parallel(self, x):
        raise NotImplementedError("для Mamba-3 у файлі лише рекурентна форма")

# ================================================================== smoke-тест (випадкові тензори, без навчання)

if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, d, h = 2, 5, 4, 3
    dt = torch.float64
    x = torch.randn(B, T, d, dtype=dt)
    lengths = torch.tensor([5, 3])
    ok = lambda a, b, tol=1e-10: (a - b).abs().max().item() < tol

    def line(name, err):
        print(f"{name:52s} max |різниця| = {err:.1e}")
        assert err < 1e-10, name

    # 1) LSTMCellScratch = nn.LSTMCell при однакових вагах (по кроках, з ненульовим стартовим станом)
    ref = nn.LSTMCell(d, h).double()
    ours = LSTMCellScratch(d, h).double().copy_from_torch(ref)
    hc_ref = (torch.randn(B, h, dtype=dt), torch.randn(B, h, dtype=dt)); hc_our = hc_ref
    err = 0.0
    with torch.no_grad():
        for t in range(T):
            hc_ref = ref(x[:, t], hc_ref); hc_our = ours(x[:, t], hc_our)
            err = max(err, (hc_ref[0] - hc_our[0]).abs().max().item(), (hc_ref[1] - hc_our[1]).abs().max().item())
    line("LSTMCellScratch vs nn.LSTMCell (h і c, 5 кроків)", err)

    # 2) RNN / GRU клітинки vs nn.RNNCell / nn.GRUCell
    for name, Ours, Ref in [("RNNCellScratch vs nn.RNNCell", RNNCellScratch, nn.RNNCell),
                            ("GRUCellScratch vs nn.GRUCell", GRUCellScratch, nn.GRUCell)]:
        ref = Ref(d, h).double(); ours = Ours(d, h).double().copy_from_torch(ref)
        h0 = torch.randn(B, h, dtype=dt)
        with torch.no_grad():
            line(name, (ref(x[:, 0], h0) - ours(x[:, 0], h0)).abs().max().item())

    # 3) RecurrentLayer vs nn.RNN / nn.LSTM / nn.GRU, одно- і двонапрямні
    for cell, Ref in [("rnn", nn.RNN), ("lstm", nn.LSTM), ("gru", nn.GRU)]:
        for bi in (False, True):
            ref = Ref(d, h, batch_first=True, bidirectional=bi).double()
            ours = RecurrentLayer(cell, d, h, bidirectional=bi).double().copy_from_torch(ref)
            with torch.no_grad():
                out = ours(x)
                assert out.shape == (B, T, h * (2 if bi else 1))
                line(f"RecurrentLayer({cell}, bidirectional={bi}) vs nn.{Ref.__name__}", (out - ref(x)[0]).abs().max().item())

    # 4) BiLSTM з lengths: рядок довжини 3 з доповненням = той самий рядок без доповнення
    bil = RecurrentLayer("lstm", d, h, bidirectional=True, max_len=T).double()
    with torch.no_grad():
        full = bil(x, lengths)
        short = bil(x[1:2, :3])
        line("BiLSTM з lengths: доповнений рядок = обрізаний", (full[1:2, :3] - short).abs().max().item())
        sv = bil.sentence_vector(full, lengths)
        assert sv.shape == (B, 2 * h) and ok(sv[1, :h], short[0, 2, :h]) and ok(sv[1, h:], short[0, 0, h:])
        try:
            bil(torch.randn(1, T + 1, d, dtype=dt)); raise AssertionError("max_len не спрацював")
        except ValueError:
            pass

    # 5) скан: паралельний = послідовний
    a_r = torch.rand(B, T, d, 3, dtype=dt) * 0.5 + 0.5; b_r = torch.randn(B, T, d, 3, dtype=dt)
    line("parallel_scan vs sequential_scan", (parallel_scan(a_r, b_r) - sequential_scan(a_r, b_r)).abs().max().item())

    # 6) SSM-подібні: форма (B, T, d), forward = покрокова генерація step(), альтернативні режими forward
    def step_all(layer, x):
        st = layer.init_state(x.shape[0], x); ys = []
        for t in range(x.shape[1]):
            y_t, st = layer.step(x[:, t], st); ys.append(y_t)
        return torch.stack(ys, dim=1)

    lm_layers = {
        "RecurrentLayer(lstm)": RecurrentLayer("lstm", d, h),
        "S4DLayer": S4DLayer(d, d_state=3, max_len=T),
        "MambaBlockScratch": MambaBlockScratch(d, d_state=3, max_len=T),
        "LinearAttentionLayer": LinearAttentionLayer(d, n_heads=2, d_head=3, max_len=T),
        "DeltaNetLayer": DeltaNetLayer(d, n_heads=2, d_head=3, max_len=T),
        "GatedDeltaNetLayer": GatedDeltaNetLayer(d, n_heads=2, d_head=3, max_len=T),
        "KDALayer": KDALayer(d, n_heads=2, d_head=3, rank=2, max_len=T),
        "Mamba2Layer": Mamba2Layer(d, n_heads=2, d_head=3, d_state=4, max_len=T),
        "Mamba3Layer": Mamba3Layer(d, n_heads=2, d_head=3, d_state=4, max_len=T),
    }
    with torch.no_grad():
        for name, layer in lm_layers.items():
            layer = layer.double()
            y = layer(x)
            assert y.shape == (B, T, getattr(layer, "d_out", d)), (name, y.shape)
            line(f"{name}: forward vs step() по токенах", (y - step_all(layer, x)).abs().max().item())
        s4d = lm_layers["S4DLayer"]
        y_rec = s4d(x, mode="recurrent")
        line("S4DLayer: scan vs recurrent", (s4d(x, mode="scan") - y_rec).abs().max().item())
        line("S4DLayer: conv (FFT) vs recurrent", (s4d(x, mode="conv") - y_rec).abs().max().item())
        mb = lm_layers["MambaBlockScratch"]
        line("MambaBlockScratch: parallel_scan vs цикл", (mb(x, parallel=True) - mb(x, parallel=False)).abs().max().item())
        la = lm_layers["LinearAttentionLayer"]
        line("LinearAttentionLayer: рекурентно vs паралельна форма", (la(x) - la.forward_parallel(x)).abs().max().item())
        # GDN з α = 1 (великий зсув) = DeltaNet з тими самими вагами
        dn, gdn = DeltaNetLayer(d, 2, 3).double(), GatedDeltaNetLayer(d, 2, 3).double()
        gdn.load_state_dict({**dn.state_dict(), "w_alpha.weight": torch.zeros(2, d, dtype=dt),
                             "w_alpha.bias": torch.full((2,), 60.0, dtype=dt)})
        line("GatedDeltaNetLayer(α = 1) vs DeltaNetLayer", (gdn(x) - dn(x)).abs().max().item())
        # KDA з однаковим α по всіх вимірах ключа = GDN з тим самим α
        kda = KDALayer(d, 2, 3, rank=2).double()
        w_up = torch.zeros(6, 2, dtype=dt); w_up[:3] = gdn_w = torch.randn(1, 2, dtype=dt); w_up[3:] = gdn_w2 = torch.randn(1, 2, dtype=dt)
        w_down = torch.randn(2, d, dtype=dt)
        gdn.load_state_dict({**dn.state_dict(), "w_alpha.weight": torch.cat([gdn_w, gdn_w2]) @ w_down,
                             "w_alpha.bias": torch.tensor([0.5, -0.3], dtype=dt)})
        kda.load_state_dict({**dn.state_dict(), "w_alpha.0.weight": w_down, "w_alpha.1.weight": w_up,
                             "w_alpha.1.bias": torch.tensor([0.5] * 3 + [-0.3] * 3, dtype=dt)})
        line("KDALayer(однакове α по вимірах) vs GatedDeltaNetLayer", (kda(x) - gdn(x)).abs().max().item())
        # Mamba-2: рекурентна форма = SSD (маскована «увага» L ⊙ C Bᵀ)
        m2 = lm_layers["Mamba2Layer"]
        line("Mamba2Layer: рекурентно vs SSD (паралельна форма)", (m2(x) - m2.forward_parallel(x)).abs().max().item())
        # Mamba-3 з λ = 1 і ω = 0 = Mamba-2 з тими самими вагами
        m2b, m3 = Mamba2Layer(d, 2, 3, 4).double(), Mamba3Layer(d, 2, 3, 4).double()
        with torch.no_grad():
            for name in ("in_proj", "bc_proj", "dt_proj", "out_proj", "norm"):
                getattr(m3, name).load_state_dict(getattr(m2b, name).state_dict())
            for name in ("A_log", "D_skip", "conv_w", "conv_b"):
                getattr(m3, name).copy_(getattr(m2b, name))
            m3.omega.zero_(); m3.lam_proj.weight.zero_(); m3.lam_proj.bias.fill_(60.0)
        line("Mamba3Layer(λ = 1, ω = 0) vs Mamba2Layer", (m3(x) - m2b(x)).abs().max().item())
        # каузальність: зміна останнього токена не впливає на попередні позиції
        x2 = x.clone(); x2[:, -1] += 1.0
        for name, layer in lm_layers.items():
            assert ok(layer(x)[:, :-1], layer(x2)[:, :-1]), f"{name}: не каузальний"
        print("каузальність: зміна останнього токена не змінює виходи на позиціях 1..T−1 — OK")
    print("smoke-тест hw_block2.py пройдено")
