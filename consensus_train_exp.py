#!/usr/bin/env python3
"""전통주: 합의 라벨을 학습에도 쓰면 좋아지는지 (전통주 모델만 교차검증).
A 지금 방식 / B 애매한 행(한 출처만 적은 음식) 학습에서 제외 / C 애매한 행 가중치 0.3 / D 합의 정답(2곳 이상) 가중치 2배
평가: 합의 라벨 AUC(207종, 교차검증으로 그 술은 학습에 안 씀) + 기존 AUC(전통주 전체)
"""
import json, os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import pairing_recommender as pr

X = pr.load_training()
is_w = (X.source == "X-Wines").values
is_b = X.source.isin(["beerdic 맥주", "craftbeer 스타일"]).values
X = X[~is_w & ~is_b].reset_index(drop=True)
c = pd.read_csv(os.path.join(pr.DP, "traditional_consensus_pairs.csv"))
X = X.merge(c[["liquor_id", "food_category", "label", "n_mention"]].rename(columns={"label": "cons"}), on=["liquor_id", "food_category"], how="left")
cats = {"liquor_type": sorted(X.liquor_type.unique()), "f_main": sorted(set(X.f_main.unique()) | {"채소"})}
pr._TE = None
Xm, y, g = pr.to_model_frame(X, cats), X.label.values, X.liquor_id.values
lt, fc = X.liquor_type.astype(str).values, X.food_category.values
j = list(Xm.columns).index("te_type_food")
params = {**dict(categorical_features="from_dtype", max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=pr.SEED),
          **json.load(open(os.path.join(pr.MODELS, "tuned_params.json"))).get("trad", {})}
amb = (X.n_mention == 1).values  # 합의 대상 술에서 한 곳만 적은 음식
strong = (X.n_mention >= 2).values
W = {"A 지금 방식": np.ones(len(X)), "B 애매한 행 제외": np.where(amb, 0.0, 1.0),
     "C 애매한 행 가중치 0.3": np.where(amb, 0.3, 1.0), "D 합의 정답 2배 + 애매 0.3": np.where(strong, 2.0, np.where(amb, 0.3, 1.0))}
folds = []
for tr, te in GroupKFold(5).split(X, y, g):
    inner = np.zeros(len(tr))
    for a, b in GroupKFold(5).split(tr, groups=g[tr]):
        inner[b] = pr.te_apply(lt[tr[b]], fc[tr[b]], pr.te_fit(lt[tr[a]], fc[tr[a]], y[tr[a]]))
    A = Xm.copy(); A.iloc[tr, j] = inner; A.iloc[te, j] = pr.te_apply(lt[te], fc[te], pr.te_fit(lt[tr], fc[tr], y[tr]))
    folds.append((tr, te, A))
k = X.cons.notna().values
res = {}
for name, w in W.items():
    o = np.zeros(len(X))
    for tr, te, A in folds:
        keep = tr[w[tr] > 0]
        o[te] = HistGradientBoostingClassifier(**params).fit(A.iloc[keep], y[keep], sample_weight=w[keep]).predict_proba(A.iloc[te])[:, 1]
    res[name] = dict(consensus_auc=round(roc_auc_score(X.cons[k], o[k]), 4), trad_auc_old_labels=round(roc_auc_score(y, o), 4))
    print(name, res[name], flush=True)
json.dump(res, open(os.path.join(pr.MODELS, "consensus_train_exp.json"), "w"), ensure_ascii=False, indent=2)
