"""predict.py — T1, класифікація. Не навчає, лише завантажує ваги з цієї теки."""
import json
import pickle
from functools import cache
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

import hw_block2 as hw

LEVELS = ["A", "R", "S1", "S2"]         # TO-DO: лише ті етапи, які ви здаєте
HERE = Path(__file__).resolve().parent
meta = json.loads((HERE / "meta.json").read_text(encoding="utf-8"))
labels, cfg, choice = meta["labels"], meta["config"], meta["choice"]
itos = json.loads((HERE / "vocab.json").read_text(encoding="utf-8"))
stoi = {w: i for i, w in enumerate(itos)}
with (HERE / "tfidf.pkl").open("rb") as f:
    tfidf = pickle.load(f)


class SeqModel(nn.Module):
    def __init__(self, level):
        super().__init__()
        self.emb = nn.Embedding(len(itos), cfg["EMB_DIM"], padding_idx=0)
        self.layer = hw.make_seq_layer(
            choice[level], d=cfg["EMB_DIM"], max_len=cfg["MAX_LEN"], hidden=cfg["HIDDEN"],
            d_state=cfg["D_STATE"], d_head=cfg["D_HEAD"], bidirectional=level == "R" and choice["BI"]
        )
        self.head = nn.Linear(getattr(self.layer, "d_out", cfg["EMB_DIM"]), len(labels))

    def forward(self, ids):
        mask = ids != 0
        lengths = mask.sum(1)
        x = self.emb(ids)
        h = self.layer(x, lengths) if isinstance(self.layer, hw.RecurrentLayer) else self.layer(x)
        return self.head((h * mask.unsqueeze(-1)).sum(1) / lengths.unsqueeze(1))


@cache
def load_model(level):
    if level not in LEVELS:
        raise ValueError(f"Невідомий етап {level}")
    model = nn.Linear(len(tfidf.vocabulary_), len(labels)) if level == "A" else SeqModel(level)
    weights = torch.load(HERE / f"model_{level.lower()}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.eval()


@torch.inference_mode()
def predict(texts, level="A"):
    """texts: list[str] -> list[str] (мітки як у meta.json["labels"])."""
    # TO-DO: завантажити (один раз, кешувати) модель етапу level з HERE і повернути мітки
    model = load_model(level)
    result = []
    for start in range(0, len(texts), cfg["BATCH"]):
        batch = texts[start:start + cfg["BATCH"]]
        if level == "A":
            x = torch.from_numpy(tfidf.transform(batch).toarray())
        else:
            seqs = [[stoi.get(w, 1) for w in hw.tokenize(t)[:cfg["MAX_LEN"]]] or [1] for t in batch]
            x = pad_sequence([torch.tensor(s) for s in seqs], batch_first=True)
        result.extend(labels[i] for i in model(x).argmax(1).tolist())
    return result
