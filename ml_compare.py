#!/usr/bin/env python3
"""④ 발표용 비교 실험: 모델 3종 비교 + 변수 중요도 -> models/model_compare.json

비교 (모두 술 단위 GroupKFold 5겹, 처음 보는 술로 채점, 출처(와인/전통주/맥주)별로 따로 학습):
  1) 규칙 기준선: 학습 fold에서 '이 주종은 이 음식분류와 얼마나 자주 같이 적히나' 비율을 그대로 점수로
  2) 로지스틱 회귀: 같은 변수 (빈칸 = 중앙값 + 빈칸 표시 변수, 범주 = 원-핫, 표준화)
  3) HistGradientBoosting: 같은 변수 (빈칸·범주 그대로)
  공정하게 하려고 세 모델 모두 '주종x음식 빈도 특징(te_type_food)'은 빼고 비교 (본 모델 점수와 조금 다름).
  와인은 행이 252만이라 술 2만 종(약 50만 행)만 무작위로 뽑아 비교.
변수 중요도: HistGradientBoosting 한 fold의 처음 보는 술에서 변수 하나씩 섞었을 때 AUC가 얼마나 떨어지나 (permutation)
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import pairing_recommender as pr

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "models", "model_compare.json")
SEED = 7
KO = {"liquor_type": "주종", "f_main": "메뉴 주재료", "acidity": "산미", "carbonation": "탄산", "sweetness": "단맛", "body": "바디",
      "tannin": "타닌(쓴맛)", "abv": "도수", "aromatic": "향"}


def main():
    t0 = time.time()
    X = pr.load_training()
    cols = [c for c in pr.FEATS if c != "te_type_food"]
    cats = {"liquor_type": sorted(X.liquor_type.unique()), "f_main": sorted(set(X.f_main.unique()) | {"채소"})}
    Xm = pr.to_model_frame(X.assign(te_type_food=np.nan), cats)[cols]
    y, g = X.label.values, X.liquor_id.values
    lt = X.liquor_type.astype(str).values
    fk = pr.food_key(lt, X.food_category.values)
    src = X.source.values
    parts = {"와인": src == "X-Wines", "맥주": np.isin(src, ["beerdic 맥주", "craftbeer 스타일"])}
    parts["전통주"] = ~parts["와인"] & ~parts["맥주"]
    rng = np.random.default_rng(SEED)
    wl = np.unique(g[parts["와인"]])
    keep = set(rng.choice(wl, 20000, replace=False))
    parts["와인"] = parts["와인"] & np.isin(g, list(keep))
    print({k: int(v.sum()) for k, v in parts.items()}, flush=True)

    num = [c for c in cols if c not in ("liquor_type", "f_main")]
    lr = make_pipeline(ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["liquor_type", "f_main"])]),
        LogisticRegression(max_iter=300, C=1.0))
    hgb = lambda: HistGradientBoostingClassifier(categorical_features="from_dtype", max_iter=400, learning_rate=0.05,  # noqa: E731
                                                 max_leaf_nodes=31, l2_regularization=1.0, random_state=SEED)
    res, imp = {}, {}
    for name, msk in parts.items():
        idx = np.where(msk)[0]
        o = {k: np.zeros(len(idx)) for k in ("규칙 기준선", "로지스틱 회귀", "HistGradientBoosting")}
        for f, (tr, te) in enumerate(GroupKFold(5).split(idx, y[idx], g[idx])):
            a, b = idx[tr], idx[te]
            rate = pd.DataFrame({"k": list(zip(lt[a], fk[a])), "y": y[a]}).groupby("k").y.mean()
            o["규칙 기준선"][te] = pd.Series(list(zip(lt[b], fk[b]))).map(rate).fillna(y[a].mean()).values
            Xa, Xb = Xm.iloc[a].copy(), Xm.iloc[b].copy()
            for c in ("liquor_type", "f_main"):
                Xa[c], Xb[c] = Xa[c].astype(str), Xb[c].astype(str)
            o["로지스틱 회귀"][te] = lr.fit(Xa, y[a]).predict_proba(Xb)[:, 1]
            m = hgb().fit(Xm.iloc[a], y[a])
            p = m.predict_proba(Xm.iloc[b])[:, 1]
            o["HistGradientBoosting"][te] = p
            if f == 0 and name in ("와인", "전통주"):   # 변수 중요도: 처음 보는 술 fold에서 한 변수씩 섞기
                base = roc_auc_score(y[b], p)
                drops = {}
                for c in cols:
                    Xs = Xm.iloc[b].copy()
                    Xs[c] = Xs[c].sample(frac=1, random_state=SEED).values
                    drops[c] = round(base - roc_auc_score(y[b], m.predict_proba(Xs)[:, 1]), 4)
                imp[name] = dict(sorted(drops.items(), key=lambda kv: -kv[1]))
            print(name, "fold", f + 1, round(time.time() - t0), "s", flush=True)
        res[name] = {k: round(float(roc_auc_score(y[idx], v)), 4) for k, v in o.items()}
        res[name]["n_rows"] = int(len(idx))
        print(name, res[name], flush=True)
    json.dump(dict(auc=res, importance=imp, names_ko=KO, note=__doc__), open(OUT, "w"), ensure_ascii=False, indent=1)
    print("저장", OUT, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
