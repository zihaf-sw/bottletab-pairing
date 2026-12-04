#!/usr/bin/env python3
"""beerdic 맥주 라벨 기준 비교 (맥주 모델만 교차검증, 와인·전통주는 안 건드림).

기준마다 beer_food_pairs 를 메모리에서 바꿔 맥주 부분만 GroupKFold(5)로 학습·예측하고,
- AUC (기준마다 정답 개수가 달라 서로 직접 비교는 조심)
- 메뉴 Hit@3 와 무작위 기대값의 차이 (기준이 달라도 비교 가능한 '무작위 대비 얼마나 나은가')
를 출력. 결과 models/beer_label_compare.json
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import pairing_recommender as pr
from eval_extra import dish_hit3

FOOD = {"food_치킨": "Poultry", "food_피자": "Tomato Dishes", "food_치즈": "Hard Cheese", "food_샐러드": "Vegetarian",
        "food_오징어_쥐포": "Snack", "food_감자튀김": "Snack", "food_스테이크": "Beef", "food_소세지": "Cured Meat"}


def shares():
    b = pd.read_csv(os.path.join(pr.DP, "beer_liquors.csv"))
    cnt = b[list(FOOD)].fillna(0)
    cnt.columns = [FOOD[c] for c in cnt.columns]
    cnt = cnt.T.groupby(level=0).sum().T
    cnt.index = b.liquor_id
    cnt = cnt[cnt.sum(axis=1) >= 10]
    return cnt, cnt.div(cnt.sum(axis=1), axis=0)


def rules(cnt, sh):
    avg = sh.mean()
    return {
        "top2 (지금)": sh.rank(axis=1, ascending=False, method="first").le(2),
        "비율 25% 이상": sh.ge(0.25),
        "비율 20% 이상": sh.ge(0.20),
        "비율 15% 이상": sh.ge(0.15),
        "top1 + 비율 20% 이상": sh.rank(axis=1, ascending=False, method="first").le(1) | sh.ge(0.20),
        "평균 맥주보다 1.2배 이상 (예전 방식 계열)": sh.ge(1.2 * avg),
        "맥주 안 비율 상위 + 평균 대비 1배 이상": sh.rank(axis=1, ascending=False, method="first").le(3) & sh.ge(avg),
    }


def main():
    cnt, sh = shares()
    bl = pd.read_csv(os.path.join(pr.DP, "beer_liquors.csv"))
    F = pr.food_frame_all()
    params = {**dict(categorical_features="from_dtype", max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                     l2_regularization=1.0, random_state=pr.SEED),
              **json.load(open(os.path.join(pr.MODELS, "tuned_params.json"))).get("beer", {})}
    # craftbeer 행(그대로) 준비
    sl = pd.read_csv(os.path.join(pr.DP, "beer_style_liquors.csv"))
    sp = pd.read_csv(os.path.join(pr.DP, "beer_style_food_pairs.csv"))
    S = sp.merge(sl[["liquor_id", "liquor_type"] + pr.LIQ_AX], on="liquor_id").assign(source="craftbeer 스타일")
    out = {}
    for name, lab in rules(cnt, sh).items():
        pairs = lab.astype(int).reset_index().melt(id_vars="liquor_id", var_name="food_category", value_name="label")
        B = pairs.merge(bl[["liquor_id", "liquor_type"] + pr.LIQ_AX], on="liquor_id").assign(source="beerdic 맥주")
        A = pd.concat([B, S], ignore_index=True)
        A["n_foods_listed"] = A.groupby("liquor_id").label.transform("sum")
        A["food_category"] = A.food_category.map(pr.FOOD_GROUP)
        lab2 = A.groupby(["liquor_id", "food_category"]).label.max().reset_index()
        attrs = A.drop(columns=["food_category", "label"]).drop_duplicates("liquor_id")
        X = pr.add_features(lab2.merge(attrs, on="liquor_id").merge(
            F[["food_category", "f_main"] + [f"f_{a}" for a in pr.FOOD_AX]], on="food_category"))
        cats = {"liquor_type": sorted(X.liquor_type.unique()), "f_main": sorted(set(X.f_main.unique()) | {"채소"})}
        pr._TE = None
        Xm, y, g = pr.to_model_frame(X, cats), X.label.values, X.liquor_id.values
        lt, fc = X.liquor_type.astype(str).values, X.food_category.values
        j = list(Xm.columns).index("te_type_food")
        oof = np.zeros(len(X))
        for tr, te in GroupKFold(5).split(X, y, g):
            inner = np.zeros(len(tr))
            for a, b in GroupKFold(5).split(tr, groups=g[tr]):
                inner[b] = pr.te_apply(lt[tr[b]], fc[tr[b]], pr.te_fit(lt[tr[a]], fc[tr[a]], y[tr[a]]))
            A2 = Xm.copy()
            A2.iloc[tr, j] = inner
            A2.iloc[te, j] = pr.te_apply(lt[te], fc[te], pr.te_fit(lt[tr], fc[tr], y[tr]))
            m = HistGradientBoostingClassifier(**params).fit(A2.iloc[tr], y[tr])
            oof[te] = m.predict_proba(A2.iloc[te])[:, 1]
        o = X[["liquor_id", "source", "liquor_type", "food_category", "label"]].assign(oof=oof)
        bd = o[o.source == "beerdic 맥주"]
        h, r, n = dish_hit3(bd)["beerdic 맥주"]
        # 같은 음식 묶음 안에서 맥주끼리 순위 AUC 평균 (메뉴별 추천이 실제로 하는 일)
        P = bd.pivot_table(index="liquor_id", columns="food_category", values="oof")
        L = bd.pivot_table(index="liquor_id", columns="food_category", values="label")
        between = [roc_auc_score(L[c], P[c]) for c in L.columns if 0 < L[c].sum() < len(L)]
        out[name] = dict(pos_rate=round(float(bd.label.mean()), 3), auc=round(roc_auc_score(bd.label, bd.oof), 4),
                         between_beer_auc=round(float(np.mean(between)), 4), hit3=round(h, 4), hit3_random=round(r, 4),
                         hit3_minus_random=round(h - r, 4), n_dish=n,
                         craftbeer_auc=round(roc_auc_score(o[o.source != "beerdic 맥주"].label, o[o.source != "beerdic 맥주"].oof), 4))
        print(name, out[name], flush=True)
    json.dump(out, open(os.path.join(pr.MODELS, "beer_label_compare.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
