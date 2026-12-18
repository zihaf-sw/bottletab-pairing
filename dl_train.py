#!/usr/bin/env python3
"""③ 품질 상태 예측: 기준 모델(GBDT) vs 딥러닝(GRU 시계열 모델)

  python3 dl_prepare.py              # 먼저 한 번 (dl_cache/v3.npz)
  python3 dl_train.py gbdt           # 기준 모델: 요약 숫자 + 트리 부스팅
  python3 dl_train.py gbdt_fair      # 같은 부스팅에 GRU와 똑같은 클래스 가중치를 준 공정 비교
  python3 dl_train.py gru            # 딥러닝: 병별 최근 120일 시계열 GRU + 고정 정보
결과: models/dl_metrics.json (모델별), models/dl_gru.pt
평가: 매장 단위로 나눈 test 매장(학습 때 본 적 없는 매장)에서 macro-F1, 상태별 recall(놓치지 않은 비율), 품질 MAE
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "dl_cache", "v3.npz")
MET = os.path.join(ROOT, "models", "dl_metrics.json")
NAMES = ["정상", "주의", "위험"]
SEED = 7


def load():
    z = np.load(CACHE, allow_pickle=True)
    return {k: z[k] for k in z.files}


def report(name, y, pred, q=None, qhat=None, sold=None, extra=None):
    r = dict(model=name, n=int(len(y)), macro_f1=round(float(f1_score(y, pred, average="macro")), 4),
             accuracy=round(float((y == pred).mean()), 4),
             recall={NAMES[i]: round(float(v), 4) for i, v in enumerate(recall_score(y, pred, average=None, labels=[0, 1, 2]))},
             confusion=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist())
    if q is not None:
        r["quality_mae"] = round(float(np.abs(q - qhat).mean()), 4)
    if sold is not None:
        r["macro_f1_sold"] = round(float(f1_score(y[sold], pred[sold], average="macro")), 4)
        r["macro_f1_instock"] = round(float(f1_score(y[~sold], pred[~sold], average="macro")), 4)
    r.update(extra or {})
    print(json.dumps(r, ensure_ascii=False, indent=1))
    allm = json.load(open(MET)) if os.path.exists(MET) else {}
    allm[name] = r
    json.dump(allm, open(MET, "w"), ensure_ascii=False, indent=2)
    return r


def tab_features(z):
    """GBDT용: 고정 정보 + 마지막 날 값 + 120일 평균/최고 + 주종"""
    X, lens = z["X"].astype(np.float32), z["lens"]
    n = len(lens)
    mask = (np.arange(X.shape[1])[None] < lens[:, None])[..., None]
    last = X[np.arange(n), lens - 1]
    mean = (X * mask).sum(1) / lens[:, None]
    mx = np.where(mask, X, -1e9).max(1)
    return np.hstack([z["S"], last, mean, mx, z["C"][:, None], z["R"][np.arange(n), lens - 1][:, None]]), X.shape[2]


def run_gbdt(z, name="gbdt_baseline", same_weight=False):
    """scikit-learn HistGradientBoosting. same_weight=True 면 GRU와 같은 가중치(빈도의 -0.5승), 아니면 balanced(빈도의 -1승)"""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    F, _ = tab_features(z)
    sp, y = z["split"], z["y"].astype(int)
    tr, te = sp == "train", sp == "test"
    cat_cols = [F.shape[1] - 2, F.shape[1] - 1]
    weight = "balanced"
    if same_weight:
        cnt = np.bincount(y[tr], minlength=3)
        w = (cnt.sum() / cnt) ** 0.5
        weight = dict(enumerate(w / w.mean()))
    t0 = time.time()
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, class_weight=weight,
                                         categorical_features=cat_cols, random_state=SEED, early_stopping=True,
                                         validation_fraction=0.1)
    clf.fit(F[tr], y[tr])
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, categorical_features=cat_cols,
                                        random_state=SEED)
    reg.fit(F[tr], z["q"][tr])
    report(name, y[te], clf.predict(F[te]), z["q"][te], reg.predict(F[te]), z["sold"][te],
           dict(train_seconds=round(time.time() - t0, 1), features=int(F.shape[1]), trees=int(clf.n_iter_),
                class_weight="sqrt (GRU와 같음)" if same_weight else "balanced"))


def make_net(nC, nR, nP, F, S_DIM):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(s, h=96):
            super().__init__()
            s.ec, s.er, s.ep = nn.Embedding(nC, 8), nn.Embedding(nR, 4), nn.Embedding(nP, 4)
            s.inp = nn.Sequential(nn.Linear(F + 8 + 8, 64), nn.GELU())
            s.gru = nn.GRU(64, h, num_layers=2, batch_first=True, dropout=0.1)
            s.att = nn.Linear(h, 1)
            s.st = nn.Sequential(nn.Linear(S_DIM + 8, 64), nn.GELU())
            s.body = nn.Sequential(nn.Linear(2 * h + 64, 128), nn.GELU(), nn.Dropout(0.1))
            s.cls, s.reg = nn.Linear(128, 3), nn.Linear(128, 1)

        def forward(s, x, r, p, c, st, lens):
            B, T, _ = x.shape
            ce = s.ec(c)
            h = s.inp(torch.cat([x, s.er(r), s.ep(p), ce[:, None].expand(B, T, 8)], -1))
            o, _ = s.gru(h)                                           # 오른쪽 채움이라 앞쪽 출력은 채움값 영향 없음
            m = torch.arange(T, device=x.device)[None] < lens[:, None]
            a = s.att(o).squeeze(-1).masked_fill(~m, -1e4).softmax(-1)  # 어느 날이 중요했는지 (주의 집중)
            pooled = (a[..., None] * o).sum(1)
            last = o[torch.arange(B, device=x.device), lens - 1]
            f = s.body(torch.cat([last, pooled, s.st(torch.cat([st, ce], -1))], -1))
            return s.cls(f), torch.sigmoid(s.reg(f)).squeeze(-1), a

    return Net


def run_gru(z, epochs=14, name="gru_sequence", use_weight=True, lr=2e-3, save=True):
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    nC, nR, nP = int(z["C"].max()) + 1, int(z["R"].max()) + 1, int(z["P"].max()) + 1
    F, S_DIM = z["X"].shape[2], z["S"].shape[1]

    Net = make_net(nC, nR, nP, F, S_DIM)

    sp = z["split"]
    idx = {k: np.flatnonzero(sp == k) for k in ("train", "val", "test")}
    T = {k: torch.from_numpy(v) for k, v in dict(x=z["X"], r=z["R"].astype(np.int64), p=z["P"].astype(np.int64),
                                                c=z["C"].astype(np.int64), st=z["S"], lens=z["lens"].astype(np.int64),
                                                y=z["y"].astype(np.int64), q=z["q"]).items()}

    def batch(ii):
        ii = torch.from_numpy(ii)
        return (T["x"][ii].float().to(dev), T["r"][ii].to(dev), T["p"][ii].to(dev), T["c"][ii].to(dev),
                T["st"][ii].to(dev), T["lens"][ii].to(dev)), T["y"][ii].to(dev), T["q"][ii].to(dev)

    net = Net().to(dev)
    cnt = np.bincount(z["y"][idx["train"]], minlength=3)
    w = torch.tensor((cnt.sum() / cnt) ** 0.5, dtype=torch.float32, device=dev); w = w / w.mean()
    ce = nn.CrossEntropyLoss(weight=w if use_weight else None)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    BS = 512
    steps = epochs * int(np.ceil(len(idx["train"]) / BS))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)

    def predict(ii):
        net.eval(); P, Q = [], []
        with torch.no_grad():
            for k in range(0, len(ii), 2048):
                xb, _, _ = batch(ii[k:k + 2048])
                lo, qh, _ = net(*xb)
                P.append(lo.softmax(-1).cpu().numpy()); Q.append(qh.cpu().numpy())
        return np.concatenate(P), np.concatenate(Q)

    best, best_state, log = -1, None, []
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(idx["train"])
        tl = 0
        for k in range(0, len(perm), BS):
            xb, yb, qb = batch(perm[k:k + BS])
            lo, qh, _ = net(*xb)
            loss = ce(lo, yb) + 5 * ((qh - qb) ** 2).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            tl += loss.item() * len(yb)
        pv, _ = predict(idx["val"])
        f1 = f1_score(z["y"][idx["val"]], pv.argmax(1), average="macro")
        log.append(dict(epoch=ep + 1, train_loss=round(tl / len(perm), 4), val_macro_f1=round(float(f1), 4)))
        print(log[-1], f"{time.time() - t0:.0f}s", flush=True)
        if f1 > best:
            best, best_state = f1, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    if save:
        torch.save(best_state, os.path.join(ROOT, "models", "dl_gru.pt"))
    pt, qt = predict(idx["test"])
    te = idx["test"]
    report(name, z["y"][te], pt.argmax(1), z["q"][te], qt, z["sold"][te],
           dict(train_seconds=round(time.time() - t0, 1), device=dev, epochs=epochs, best_val_macro_f1=round(float(best), 4),
                use_class_weight=use_weight, lr=lr,
                params=int(sum(p.numel() for p in net.parameters())), log=log))
    if save:
        np.save(os.path.join(ROOT, "dl_cache", "gru_test_proba.npy"), pt)


def run_predict(z):
    """학습된 GRU로 모든 병 예측 -> dl_cache/pred_all.csv (직원 화면용)"""
    import pandas as pd
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    nC, nR, nP = int(z["C"].max()) + 1, int(z["R"].max()) + 1, int(z["P"].max()) + 1
    net = make_net(nC, nR, nP, z["X"].shape[2], z["S"].shape[1])().to(dev)
    net.load_state_dict(torch.load(os.path.join(ROOT, "models", "dl_gru.pt")))
    net.eval()
    P, Q, A = [], [], []
    with torch.no_grad():
        for k in range(0, len(z["y"]), 2048):
            sl = slice(k, k + 2048)
            xb = (torch.from_numpy(z["X"][sl]).float().to(dev), torch.from_numpy(z["R"][sl].astype(np.int64)).to(dev),
                  torch.from_numpy(z["P"][sl].astype(np.int64)).to(dev), torch.from_numpy(z["C"][sl].astype(np.int64)).to(dev),
                  torch.from_numpy(z["S"][sl]).to(dev), torch.from_numpy(z["lens"][sl].astype(np.int64)).to(dev))
            lo, qh, a = net(*xb)
            P.append(lo.softmax(-1).cpu().numpy()); Q.append(qh.cpu().numpy())
            lens = z["lens"][sl]
            A.append(np.array([int(lens[i] - 1 - a[i, :lens[i]].argmax().item()) for i in range(len(lens))]))  # 가장 주목한 날 (오늘로부터 며칠 전)
    P, Q, A = np.concatenate(P), np.concatenate(Q), np.concatenate(A)
    out = pd.DataFrame(dict(bottle_id=z["ids"], split=z["split"], pred_state=np.array(NAMES)[P.argmax(1)],
                            p_normal=P[:, 0].round(4), p_caution=P[:, 1].round(4), p_danger=P[:, 2].round(4),
                            pred_quality=Q.round(4), focus_days_ago=A))
    out.to_csv(os.path.join(ROOT, "dl_cache", "pred_all.csv"), index=False)
    print(out.pred_state.value_counts().to_dict())


def run_exp(z):
    """비교 실험 (기본 모델·결과는 안 덮어씀): 클래스 가중치 없음 / 학습률 높임"""
    run_gru(z, name="exp_no_class_weight", use_weight=False, save=False)
    run_gru(z, name="exp_lr_5e-3", lr=5e-3, save=False)


if __name__ == "__main__":
    z = load()
    {"gbdt": run_gbdt, "gbdt_fair": lambda d: run_gbdt(d, "exp_gbdt_same_weight", True), "gru": run_gru, "predict": run_predict, "exp": run_exp}[sys.argv[1]](z)
