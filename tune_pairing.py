#!/usr/bin/env python3
"""전통주·맥주 모델 하이퍼파라미터 탐색 (와인은 이미 0.96이고 행이 많아 제외).

train()과 같은 방식: 술 단위 GroupKFold(5), 주종x음식 빈도 특징은 안쪽 fold로(자기 라벨 안 봄).
후보 조합마다 교차검증 AUC를 재고, 기본값보다 좋은 것만 models/tuned_params.json 에 저장.
주의: 같은 fold로 고르고 같은 fold로 보고하면 조금 낙관적임 -> 결과에 '탐색 AUC'로 따로 표기.
"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import pairing_recommender as pr

BASE = dict(categorical_features="from_dtype", max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=pr.SEED)
GRID = [
    {},
    dict(max_leaf_nodes=15),
    dict(max_leaf_nodes=7, max_iter=600),
    dict(min_samples_leaf=50),
    dict(min_samples_leaf=100, max_leaf_nodes=15),
    dict(learning_rate=0.03, max_iter=800),
    dict(l2_regularization=5.0),
    dict(max_depth=4, max_iter=600),
    dict(max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=5.0),
    dict(max_features=0.5),
    dict(max_features=0.5, max_leaf_nodes=15, min_samples_leaf=50),
]


def main():
    X = pr.load_training()
    cats = {"liquor_type": sorted(X.liquor_type.unique()), "f_main": sorted(set(X.f_main.unique()) | {"채소"})}
    pr._TE = None
    Xm, y, g = pr.to_model_frame(X, cats), X.label.values, X.liquor_id.values
    lt, fc = X.liquor_type.astype(str).values, X.food_category.values
    j = list(Xm.columns).index("te_type_food")
    is_w = (X.source == "X-Wines").values
    is_b = X.source.isin(["beerdic 맥주", "craftbeer 스타일"]).values
    parts = {"trad": ~is_w & ~is_b, "beer": is_b}
    only = sys.argv[1:] or list(parts)

    def te_inner(rows):
        out = np.zeros(len(rows))
        for a, b in GroupKFold(5).split(rows, groups=g[rows]):
            out[b] = pr.te_apply(lt[rows[b]], fc[rows[b]], pr.te_fit(lt[rows[a]], fc[rows[a]], y[rows[a]]))
        return out

    out_path = os.path.join(pr.MODELS, "tuned_params.json")
    best_all = json.load(open(out_path)) if os.path.exists(out_path) else {}
    log = {}
    for key in only:
        idx = np.where(parts[key])[0]
        folds = []  # fold별 특징 행렬은 한 번만 만들어 재사용
        for tr, te in GroupKFold(5).split(idx, y[idx], g[idx]):
            A = Xm.iloc[idx].copy()
            A.iloc[tr, j] = te_inner(idx[tr])
            A.iloc[te, j] = pr.te_apply(lt[idx[te]], fc[idx[te]], pr.te_fit(lt[idx[tr]], fc[idx[tr]], y[idx[tr]]))
            folds.append((tr, te, A))
        res = []
        for extra in GRID:
            o = np.zeros(len(idx))
            for tr, te, A in folds:
                m = HistGradientBoostingClassifier(**{**BASE, **extra}).fit(A.iloc[tr], y[idx[tr]])
                o[te] = m.predict_proba(A.iloc[te])[:, 1]
            auc = roc_auc_score(y[idx], o)
            res.append((auc, extra))
            print(key, round(auc, 4), extra, flush=True)
        base = res[0][0]
        auc, extra = max(res, key=lambda r: r[0])
        log[key] = dict(base_auc=round(base, 4), best_auc=round(auc, 4), best=extra,
                        all=[dict(auc=round(a, 4), params=e) for a, e in res])
        if auc > base:
            best_all[key] = extra
        elif key in best_all:
            del best_all[key]
    json.dump(best_all, open(out_path, "w"), ensure_ascii=False, indent=2)
    json.dump(log, open(os.path.join(pr.MODELS, "tuning_log.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps({k: {kk: v[kk] for kk in ("base_auc", "best_auc", "best")} for k, v in log.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
