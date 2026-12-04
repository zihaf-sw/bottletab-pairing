#!/usr/bin/env python3
"""추가 평가 3종 (train() 이 저장한 교차검증 예측 models/oof.csv 사용, 새 학습 없음).

1) 술별 AUC 평균: 술 하나 안에서 '적힌 음식'을 '안 적힌 음식'보다 위에 두는지 (정답·오답이 둘 다 있는 술만)
2) 합의 라벨 AUC (전통주). consensus_* = KATI·술담화 2곳, consensus4_* = 키햐·데일리샷 페어링까지 4곳(2곳 이상 적음=1, 0곳=0, 1곳=제외): KATI 설명과 술담화 안주 목록이 둘 다 있는 술에서
   두 출처 모두 적은 음식 = 1, 둘 다 안 적은 음식 = 0, 한쪽만 적은 음식 = 애매해서 평가에서 뺌
3) 메뉴 단위 Hit@3: 메뉴 60개마다, 출처별 술들을 '메뉴 점수'(메뉴 음식분류 가중합)로 줄 세워 Top3 안에
   그 메뉴의 대표 음식분류(가중치 최대)를 적어 둔 술이 있는지. 무작위 3개를 뽑았을 때 기대값과 비교.
   점수는 교차검증 예측이라 그 술의 라벨을 보지 않은 모델이 낸 값.
craftbeer 스타일은 단순 기준(주종x음식 평균)이 모델보다 높아 그 값을 최종 예측으로 씀(RULE_SOURCES).
출력 models/metrics_extra.json
"""
import ast
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
DP = os.path.join(ROOT, "data_pairing")
MODELS = os.path.join(ROOT, "models")
D1 = os.path.join(ROOT, "data_v1")


def food_kw():
    """build_traditional_pairing.py 의 FOOD_KW 정규식(같은 규칙)을 실행 없이 읽어 옴."""
    src = open(os.path.join(ROOT, "build_traditional_pairing.py"), encoding="utf-8").read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "FOOD_KW":
            import re
            return {k: re.compile(v) for k, v in ast.literal_eval(node.value).items()}


def per_liquor_auc(o):
    out = {}
    for src, g in o.groupby("source"):
        a = [roc_auc_score(x.label, x.oof) for _, x in g.groupby("liquor_id") if 0 < x.label.sum() < len(x)]
        out[src] = (float(np.mean(a)), len(a))
    return out


def consensus_auc(o):
    t = pd.read_csv(os.path.join(DP, "traditional_liquors.csv"))
    t = t[t.pairing_text.astype(str).str.contains(r"\[술담화 안주\]") & t.liquor_id.str.startswith("K")]
    rx = food_kw()
    rows = []
    for r in t.itertuples():
        kati, sd = str(r.pairing_text).split("[술담화 안주]", 1)
        fk = {k for k, p in rx.items() if p.search(kati)}
        fs = {k for k, p in rx.items() if p.search(sd)}
        if fk and fs:
            rows.append((r.liquor_id, fk, fs))
    oo = o[o.liquor_id.isin([r[0] for r in rows])].set_index(["liquor_id", "food_category"]).oof
    y, p, agree_k, agree_s = [], [], [], []
    for lid, fk, fs in rows:
        s = oo.loc[lid]
        for c, v in s.items():
            a, b = c in fk, c in fs
            agree_k.append(int(a)); agree_s.append(int(b))
            if a == b:
                y.append(int(a)); p.append(v)
    full = o[o.liquor_id.isin([r[0] for r in rows])]
    return dict(n_liquors=len(rows), n_pairs=len(y), n_pos=int(sum(y)),
                auc_consensus=float(roc_auc_score(y, p)),
                auc_union_same_liquors=float(roc_auc_score(full.label, full.oof)),
                kati_vs_sd_label_agreement_auc=float(roc_auc_score(agree_k, agree_s)))


def dish_hit3(o):
    dm = pd.read_csv(os.path.join(DP, "dish_category_map_real.csv"))
    import pairing_recommender as pr
    out = {}
    for src, g in o.groupby("source"):
        grouped = bool(pr.is_grouped_type(g.liquor_type.values[:1])[0])
        d = dm.copy()
        if grouped:  # 맥주는 음식 묶음 단위로 학습·평가
            d["food_category"] = d.food_category.map(pr.FOOD_GROUP)
            d = d.dropna().groupby(["dish_name", "food_category"]).weight.sum().reset_index()
        P = g.pivot_table(index="liquor_id", columns="food_category", values="oof")
        L = g.pivot_table(index="liquor_id", columns="food_category", values="label")
        hits, rand = [], []
        for dish, dd in d.groupby("dish_name"):
            dd = dd[dd.food_category.isin(P.columns)]
            if dd.empty:
                continue
            w = dd.set_index("food_category").weight
            score = (P[w.index] * w).sum(axis=1) / w.sum()
            main = w.idxmax()
            good = set(L.index[L[main] == 1])
            if not good or len(good) == len(L):
                continue
            top = set(score.sort_values(ascending=False).head(3).index)
            hits.append(len(top & good) > 0)
            n, k = len(L), len(good)
            rand.append(1 - np.prod([(n - k - i) / (n - i) for i in range(3)]))
        out[src] = (float(np.mean(hits)), float(np.mean(rand)), len(hits))
    return out


# 출처별 최종 선택: 같은 교차검증에서 단순 기준(주종x음식 평균)이 모델보다 높은 출처는 기준 모델을 씀
RULE_SOURCES = ["craftbeer 스타일"]  # 모델 0.854 < 주종x음식 평균 0.888


def type_food_oof(g):
    """주종x음식 평균 어울림 비율 (술 단위 GroupKFold, 테스트 술의 라벨은 안 봄). 없는 조합은 음식 평균."""
    from sklearn.model_selection import GroupKFold
    g = g.reset_index(drop=True)
    out = np.zeros(len(g))
    for tr, te in GroupKFold(5).split(g, groups=g.liquor_id):
        a, b = g.iloc[tr], g.iloc[te]
        fp = b.food_category.map(a.groupby("food_category").label.mean()).fillna(a.label.mean())
        tp = pd.Series(list(zip(b.liquor_type, b.food_category))).map(a.groupby(["liquor_type", "food_category"]).label.mean())
        out[te] = tp.fillna(pd.Series(fp.values)).values
    return out


def main():
    o = pd.read_csv(os.path.join(MODELS, "oof.csv"))
    m = {}
    for src in RULE_SOURCES:  # 최종 예측 교체 (이하 모든 지표에 반영)
        k = o.source == src
        model_auc = roc_auc_score(o.label[k], o.oof[k])
        o.loc[k, "oof"] = type_food_oof(o[k])
        m[f"final_model_{src}"] = "주종x음식 평균(규칙)"
        m[f"auc_model_{src}"] = round(float(model_auc), 4)
        m[f"auc_final_{src}"] = round(float(roc_auc_score(o.label[k], o.oof[k])), 4)
    for src, (v, n) in per_liquor_auc(o).items():
        m[f"per_liquor_auc_{src}"] = round(v, 4)
        m[f"per_liquor_n_{src}"] = n
    c = consensus_auc(o)
    cp = os.path.join(DP, "traditional_consensus_pairs.csv")  # build_consensus_labels.py: KATI·술담화·키햐·데일리샷 4곳 합의
    if os.path.exists(cp):
        cc = pd.read_csv(cp).merge(o[["liquor_id", "food_category", "oof"]], on=["liquor_id", "food_category"]).dropna(subset=["label"])
        m["consensus4_n_liquors"] = int(cc.liquor_id.nunique())
        m["consensus4_n_pos"] = int(cc.label.sum())
        m["consensus4_auc"] = round(float(roc_auc_score(cc.label, cc.oof)), 4)
        c3 = cc[cc.n_sources >= 3]
        m["consensus4_3src_n_liquors"] = int(c3.liquor_id.nunique())
        m["consensus4_3src_auc"] = round(float(roc_auc_score(c3.label, c3.oof)), 4)
    m.update({f"consensus_{k}": (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()})
    for src, (h, r, n) in dish_hit3(o).items():
        m[f"dish_hit@3_{src}"] = round(h, 4)
        m[f"dish_hit@3_random_{src}"] = round(r, 4)
        m[f"dish_n_{src}"] = n
    json.dump(m, open(os.path.join(MODELS, "metrics_extra.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(m, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
