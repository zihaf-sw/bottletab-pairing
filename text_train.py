"""술 소개 글(텍스트) → 단맛·산미·바디 3단계 예측 — 사전학습 한국어 언어모델 파인튜닝.

데이터 : 술담화 상품 상세 페이지(external/sooldamhwa/raw, 2026-12-04 수집)의
         소개 문구 + 맛 메모 + 안주 메모 + 본문 (사람이 쓴 실제 글)
정답   : 같은 페이지에 술담화가 매긴 단맛·산미·바디 점수(1~5) → 낮음(≤2)/보통(3)/높음(≥4)
비교   : ① 가장 많은 단계로 찍기 ② TF-IDF 글자조각 + 로지스틱 회귀
         ③ KLUE-RoBERTa 고정(문장 벡터만 뽑아 로지스틱 회귀) ④ KLUE-RoBERTa 파인튜닝
분할   : 같은 술(이름 같은 묶음 상품)은 한쪽에만 — 5겹 GroupKFold,
         학습 묶음 안에서 15%를 검증용으로 떼어 가장 좋은 회차를 고름

python3 text_train.py           # 전부
python3 text_train.py long      # 2차: 15회차, 학습률 5e-5
python3 text_train.py ft128     # 파인튜닝, 글 길이 128토큰 (비교 실험)
"""
import glob, html, json, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

HERE = Path(__file__).resolve().parent
OUT = HERE / "models"
MODEL = "klue/roberta-base"
TARGETS = [("sd_sweet", "단맛"), ("sd_acidity", "산미"), ("sd_body", "바디")]
LEVELS = ["낮음", "보통", "높음"]
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
T0 = time.time()


def log(*a):
    print(*a, f"{time.time() - T0:.0f}s", flush=True)


def clean(h):
    t = html.unescape(re.sub(r"<[^>]+>", " ", h or ""))
    return re.sub(r"\s+", " ", t).strip()


def load():
    rows = []
    for f in sorted(glob.glob(str(HERE / "external/sooldamhwa/raw/*.html"))):
        h = open(f, encoding="utf-8").read()
        m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', h, re.S)
        p = json.loads(m.group(1))["props"]["pageProps"]["product"]
        parts = [p.get("subText"), p.get("tasteNote"), p.get("anjuNote"), p.get("damhwaNote"), clean(p.get("content"))]
        rows.append(dict(sd_id=p["id"], text=" ".join(clean(x) for x in parts if x)))
    s = pd.read_csv(HERE / "external/sooldamhwa/sooldamhwa_products.csv")
    d = pd.DataFrame(rows).merge(s[["sd_id", "real_name", "category"] + [t for t, _ in TARGETS]], on="sd_id")
    for t, _ in TARGETS:
        v = d[t]
        d[t] = np.where(v.isna(), -1, np.where(v <= 2, 0, np.where(v == 3, 1, 2))).astype(int)
    d = d[(d.text.str.len() >= 20) & (d[[t for t, _ in TARGETS]] >= 0).any(axis=1)].reset_index(drop=True)
    d["group"] = d.real_name.fillna(d.sd_id.astype(str))
    return d


def f1s(y, p):
    out = {}
    for j, (t, ko) in enumerate(TARGETS):
        m = y[:, j] >= 0
        out[ko] = round(float(f1_score(y[m, j], p[m, j], average="macro", labels=[0, 1, 2])), 4)
    out["평균"] = round(float(np.mean([out[ko] for _, ko in TARGETS])), 4)
    return out


def per_target_lr(Xtr, ytr, Xte, C=1.0):
    pred = np.zeros((Xte.shape[0], len(TARGETS)), int)
    for j in range(len(TARGETS)):
        m = ytr[:, j] >= 0
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr[m], ytr[m, j])
        pred[:, j] = clf.predict(Xte)
    return pred


# ---------- ④ 파인튜닝 ----------
class Net(torch.nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.drop = torch.nn.Dropout(0.1)
        self.heads = torch.nn.ModuleList([torch.nn.Linear(enc.config.hidden_size, 3) for _ in TARGETS])

    def forward(self, ids, att):
        h = self.enc(input_ids=ids, attention_mask=att).last_hidden_state[:, 0]
        h = self.drop(h)
        return [hd(h) for hd in self.heads]


def class_w(y):
    w = []
    for j in range(len(TARGETS)):
        c = np.bincount(y[y[:, j] >= 0, j], minlength=3).astype(float) + 1
        w.append(torch.tensor((c.sum() / c) ** 0.5 / ((c.sum() / c) ** 0.5).mean(), dtype=torch.float32, device=DEV))
    return w


def predict(net, enc_in):
    net.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(enc_in["input_ids"]), 32):
            out = net(enc_in["input_ids"][i:i + 32].to(DEV), enc_in["attention_mask"][i:i + 32].to(DEV))
            P.append(np.stack([torch.softmax(o, -1).cpu().numpy() for o in out], 1))
    return np.concatenate(P)  # (n, targets, 3)


def finetune(tok, texts, y, tr, va, te, max_len, epochs=8, lr=3e-5, bs=16, seed=0, curve=None):
    from transformers import AutoModel, get_linear_schedule_with_warmup
    torch.manual_seed(seed); np.random.seed(seed)
    enc = tok(list(texts), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    take = lambda idx: {k: v[idx] for k, v in enc.items()}
    net = Net(AutoModel.from_pretrained(MODEL)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * int(np.ceil(len(tr) / bs))
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    W = class_w(y[tr]); yt = torch.tensor(y, device=DEV)
    best, best_state = -1, None
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(tr); tot = 0; nb = 0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            out = net(enc["input_ids"][b].to(DEV), enc["attention_mask"][b].to(DEV))
            loss = 0
            for j, o in enumerate(out):
                m = yt[b, j] >= 0
                if m.any():
                    loss = loss + torch.nn.functional.cross_entropy(o[m], yt[b, j][m], weight=W[j])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            tot += float(loss); nb += 1
        pv = predict(net, take(va)).argmax(-1)
        f = f1s(y[va], pv)["평균"]
        if curve is not None:
            curve.append(dict(epoch=ep + 1, train_loss=round(tot / nb, 4), val_f1=f))
        log(f"  epoch {ep + 1} loss {tot / nb:.4f} val F1 {f:.4f}")
        if f > best:
            best = f; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    P = predict(net, take(te))
    del net; torch.mps.empty_cache() if DEV == "mps" else None
    return P


def main(mode):
    from transformers import AutoModel, AutoTokenizer
    d = load()
    y = d[[t for t, _ in TARGETS]].to_numpy()
    log("데이터", len(d), "개 상품 ·", {ko: int((y[:, j] >= 0).sum()) for j, (_, ko) in enumerate(TARGETS)},
        "· 글 길이 중앙값", int(d.text.str.len().median()), "자")
    tok = AutoTokenizer.from_pretrained(MODEL)
    folds = list(GroupKFold(5).split(d, groups=d.group))
    res_path = OUT / "text_metrics.json"
    R = json.loads(res_path.read_text()) if res_path.exists() else {}
    R["data"] = dict(n_products=len(d), labeled={ko: int((y[:, j] >= 0).sum()) for j, (_, ko) in enumerate(TARGETS)},
                     class_counts={ko: np.bincount(y[y[:, j] >= 0, j], minlength=3).tolist() for j, (_, ko) in enumerate(TARGETS)},
                     median_chars=int(d.text.str.len().median()),
                     median_tokens=int(np.median([len(tok(t)["input_ids"]) for t in d.text])),
                     model=MODEL, source="술담화 상품 상세 페이지 (2026-12-04 수집)")

    if mode == "all":
        # ① 찍기 ② TF-IDF ③ 고정 임베딩
        oof = {k: np.zeros_like(y) for k in ["찍기", "TF-IDF + 로지스틱", "RoBERTa 고정 + 로지스틱"]}
        enc = AutoModel.from_pretrained(MODEL).to(DEV).eval()
        E = []
        with torch.no_grad():
            for i in range(0, len(d), 32):
                b = tok(list(d.text[i:i + 32]), truncation=True, max_length=256, padding=True, return_tensors="pt").to(DEV)
                h = enc(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1)
                E.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
        E = np.concatenate(E); del enc
        log("문장 벡터", E.shape)
        for tr, te in folds:
            for j in range(len(TARGETS)):
                m = y[tr, j] >= 0
                oof["찍기"][te, j] = np.bincount(y[tr][m, j]).argmax()
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
            Xtr = vec.fit_transform(d.text.iloc[tr]); Xte = vec.transform(d.text.iloc[te])
            oof["TF-IDF + 로지스틱"][te] = per_target_lr(Xtr, y[tr], Xte, C=4.0)
            oof["RoBERTa 고정 + 로지스틱"][te] = per_target_lr(E[tr], y[tr], E[te], C=0.5)
        R["compare"] = {k: f1s(y, v) for k, v in oof.items()}
        log(R["compare"])

    max_len = 128 if mode == "ft128" else 256
    epochs, lr = (15, 5e-5) if mode == "long" else (8, 3e-5)
    name = {"all": "RoBERTa 파인튜닝 1차 (8회, 학습률 3e-5)", "long": "RoBERTa 파인튜닝 2차 (15회, 학습률 5e-5)",
            "ft128": "RoBERTa 파인튜닝 (128토큰)"}[mode]
    P = np.zeros((len(d), len(TARGETS), 3)); curve = []
    for k, (tr, te) in enumerate(folds):
        log(f"[{name}] fold {k + 1}")
        itr, iva = next(GroupShuffleSplit(1, test_size=0.15, random_state=k).split(tr, groups=d.group.iloc[tr]))
        P[te] = finetune(tok, d.text, y, tr[itr], tr[iva], te, max_len, epochs=epochs, lr=lr, curve=curve if k == 0 else None)
    pred = P.argmax(-1)
    R.setdefault("compare", {})[name] = f1s(y, pred)
    log(name, R["compare"][name])
    if mode in ("all", "long"):
        R.setdefault("curves", {})[name] = curve
        R.setdefault("confusion", {})[name] = {ko: confusion_matrix(y[y[:, j] >= 0, j], pred[y[:, j] >= 0, j], labels=[0, 1, 2]).tolist()
                          for j, (_, ko) in enumerate(TARGETS)}
        o = d[["sd_id", "real_name", "category", "text"]].copy()
        for j, (t, ko) in enumerate(TARGETS):
            o[f"{ko}_정답"] = y[:, j]; o[f"{ko}_예측"] = pred[:, j]; o[f"{ko}_확신"] = P[:, j].max(-1).round(3)
        o["text"] = o.text.str.slice(0, 400)
        o.to_csv(OUT / f"text_oof_{mode}.csv", index=False)
    res_path.write_text(json.dumps(R, ensure_ascii=False, indent=1))
    log("저장", res_path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
