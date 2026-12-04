#!/usr/bin/env python3
"""혼합 추천 실험: 모델 점수 + '그 술에 실제로 적힌 페어링' 가산점.

공정한 평가를 위해 근거와 정답을 서로 다른 출처로 나눔:
- 전통주: 근거 = KATI+술담화 에 적힌 음식, 정답 = 키햐 페어링 태그 (근거와 독립)
- 메뉴 60개마다 키햐 태그가 있는 술들 중 Top3에 메뉴 대표 음식분류가 키햐 정답인 술이 있는가 (Hit@3)
모델 점수는 교차검증 예측(oof) -> 그 술의 라벨을 안 본 모델.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_consensus_labels as bc

t = pd.read_csv(os.path.join(bc.DP, "traditional_liquors.csv"))
kh = bc.kihya_pairs(t)
o = pd.read_csv("models/oof.csv")
o = o[o.source.isin(["KATI 전통주정보", "술담화"]) & o.liquor_id.isin(kh)]
P = o.pivot_table(index="liquor_id", columns="food_category", values="oof")
E = o.pivot_table(index="liquor_id", columns="food_category", values="label")  # KATI+술담화 근거
T = pd.DataFrame({c: [int(c in kh[l]) for l in P.index] for c in P.columns}, index=P.index)  # 키햐 정답
dm = pd.read_csv(os.path.join(bc.DP, "dish_category_map_real.csv"))
print("술", len(P))
for beta in [0, 0.1, 0.2, 0.3, 0.5, 1.0, None]:
    hits, rand = [], []
    for dish, dd in dm.groupby("dish_name"):
        dd = dd[dd.food_category.isin(P.columns)]
        if dd.empty: continue
        w = dd.set_index("food_category").weight
        model = (P[w.index] * w).sum(1) / w.sum()
        ev = (E[w.index] * w).sum(1) / w.sum()
        score = ev if beta is None else model + beta * ev
        main = w.idxmax(); good = set(T.index[T[main] == 1])
        if not good or len(good) == len(T): continue
        top = set(score.sort_values(ascending=False).head(3).index)
        hits.append(len(top & good) > 0)
        n, k = len(T), len(good); rand.append(1 - np.prod([(n - k - i) / (n - i) for i in range(3)]))
    name = "기록만(모델 없음)" if beta is None else ("모델만" if beta == 0 else f"모델 + 기록 x{beta}")
    print(f"{name:16s} Hit@3 {np.mean(hits):.3f}  무작위 {np.mean(rand):.3f}  메뉴 {len(hits)}")

# 기록만 방식은 동점이 많아 순서가 우연에 좌우됨 -> 동점을 무작위로 200번 섞어 평균
rng = np.random.default_rng(0)
for name, fn in {"기록만(동점 무작위)": lambda m, e: e + 1e-6 * rng.random(len(e)),
                 "기록 우선 + 동점은 모델": lambda m, e: e + 1e-3 * m}.items():
    res = []
    for rep in range(200 if "무작위" in name else 1):
        hits = []
        for dish, dd in dm.groupby("dish_name"):
            dd = dd[dd.food_category.isin(P.columns)]
            if dd.empty: continue
            w = dd.set_index("food_category").weight
            model = (P[w.index] * w).sum(1) / w.sum(); ev = (E[w.index] * w).sum(1) / w.sum()
            main = w.idxmax(); good = set(T.index[T[main] == 1])
            if not good or len(good) == len(T): continue
            s = pd.Series(fn(model.values, ev.values), index=model.index)
            hits.append(len(set(s.sort_values(ascending=False).head(3).index) & good) > 0)
        res.append(np.mean(hits))
    print(f"{name} Hit@3 {np.mean(res):.3f}")
