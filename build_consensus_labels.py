#!/usr/bin/env python3
"""전통주 '여러 출처 합의' 라벨 만들기.

출처 4곳 (모두 같은 FOOD_KW 정규식으로 음식분류 27개에 매핑):
  KATI   : 전통주정보 설명문(특징) — 술담화 안주 붙이기 전 부분
  술담화 : 상품의 '어울리는 안주' 목록
  키햐   : 상품 해시태그 중 '#OOO페어링' (external/kihya/kihya_048.csv). ※ 키햐 'AI pick' 문구와 함께 붙는 태그라 쇼핑몰이 자동 생성했을 수 있음
  데일리샷: 상품 정보의 pairing_foods 칸 (external/dailyshot/raw_reviews 캐시, 가격 매칭과 같은 엄격한 기준으로 붙인 상품만)

라벨 (출처 2곳 이상 있는 술만):
  출처 2곳 이상이 적은 음식 = 1, 아무 출처도 안 적은 음식 = 0, 한 곳만 적은 음식 = 애매(학습·평가에서 제외)
출력 data_pairing/traditional_consensus_pairs.csv (liquor_id, food_category, n_sources, n_mention, label)
     models/consensus_label_report.json (출처 쌍별 일치도 등)
"""
import json
import os
import re
import sys
from itertools import combinations

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from eval_extra import food_kw  # noqa: E402
from fetch_dailyshot_reviews import find_item, next_data  # noqa: E402
from sooldamhwa_merge import match_kihya, norm  # noqa: E402

DP = os.path.join(ROOT, "data_pairing")
EXT = os.path.join(ROOT, "external")
RX = food_kw()
CATS = sorted(RX)


def cats_of(text):
    return {c for c, p in RX.items() if p.search(str(text))}


def kihya_pairs(t):
    k = pd.read_csv(os.path.join(EXT, "kihya", "kihya_048.csv"), dtype=str).fillna("")
    k["pair"] = k.hashtags.map(lambda h: " ".join(re.findall(r"#(\S+?)페어링", h)))
    k["cats"] = k.pair.map(cats_of)
    k = k[(k.cats.str.len() > 0) & ~k.name.str.contains("세트")].reset_index(drop=True)
    from_name = pd.to_numeric(k.name.str.extract(r"(\d+(?:\.\d+)?)\s?(?:도|%)", expand=False), errors="coerce")
    from_field = pd.to_numeric(k.abv.str.extract(r"(\d+(?:\.\d+)?)\s?%", expand=False), errors="coerce")
    k["abv"] = from_name.fillna(from_field).where(lambda x: x <= 70)
    k["key"] = k.name.map(norm)
    return {t.at[i, "liquor_id"]: k.at[j, "cats"] for i, j in match_kihya(t, k).items()}


def dailyshot_pairs(t):
    d = pd.read_csv(os.path.join(EXT, "dailyshot", "dailyshot_reviews.csv"))
    d["ds_abv_n"] = pd.to_numeric(d.ds_abv.astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")
    dup = d.ds_item_id.duplicated(keep=False)
    abv = t.set_index("liquor_id").abv
    out = {}
    for r, isdup in zip(d.itertuples(), dup):
        a = abv.get(r.liquor_id)
        if pd.isna(r.ds_kind) or pd.isna(r.ds_abv_n) or (pd.notna(a) and abs(a - r.ds_abv_n) > 2):
            continue
        if isdup and norm(r.ds_name) != norm(r.product_name):
            continue
        p = os.path.join(EXT, "dailyshot", "raw_reviews", f"item_{r.ds_item_id}_reviews.html")
        if not os.path.exists(p):
            continue
        it = find_item(next_data(open(p, encoding="utf-8").read())) or {}
        c = cats_of(it.get("pairing_foods") or "")
        if c:
            out[r.liquor_id] = c
    return out


def main():
    t = pd.read_csv(os.path.join(DP, "traditional_liquors.csv"))
    src = {"KATI": {}, "술담화": {}}
    for r in t.itertuples():
        text = str(r.pairing_text) if isinstance(r.pairing_text, str) else ""
        if "[술담화 안주]" in text:
            kati, sd = text.split("[술담화 안주]", 1)
        else:
            kati, sd = text, ""
        if r.liquor_id.startswith("S"):
            kati, sd = "", text.replace("[술담화 안주]", "")
        if cats_of(kati):
            src["KATI"][r.liquor_id] = cats_of(kati)
        if cats_of(sd):
            src["술담화"][r.liquor_id] = cats_of(sd)
    src["키햐"] = kihya_pairs(t)
    src["데일리샷"] = dailyshot_pairs(t)

    rep = {"liquors_per_source": {s: len(v) for s, v in src.items()}, "pairwise": {}}
    for a, b in combinations(src, 2):  # 두 출처가 같이 있는 술에서 음식별 일치
        both = set(src[a]) & set(src[b])
        if len(both) < 10:
            rep["pairwise"][f"{a}-{b}"] = dict(n=len(both))
            continue
        ya = [int(c in src[a][l]) for l in both for c in CATS]
        yb = [int(c in src[b][l]) for l in both for c in CATS]
        jac = np.mean([len(src[a][l] & src[b][l]) / len(src[a][l] | src[b][l]) for l in both])
        nolap = np.mean([len(src[a][l] & src[b][l]) == 0 for l in both])
        from sklearn.metrics import cohen_kappa_score
        rep["pairwise"][f"{a}-{b}"] = dict(n=len(both), kappa=round(cohen_kappa_score(ya, yb), 3),
                                           jaccard=round(float(jac), 3), no_overlap=round(float(nolap), 3))
    rows = []
    for lid in t.liquor_id:
        have = [s for s in src if lid in src[s]]
        if len(have) < 2:
            continue
        for c in CATS:
            m = sum(c in src[s][lid] for s in have)
            rows.append(dict(liquor_id=lid, food_category=c, n_sources=len(have), n_mention=m,
                             label=1 if m >= 2 else (0 if m == 0 else np.nan)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DP, "traditional_consensus_pairs.csv"), index=False, encoding="utf-8-sig")
    rep["consensus"] = dict(n_liquors=int(out.liquor_id.nunique()), n_pairs=int(out.label.notna().sum()),
                            n_pos=int((out.label == 1).sum()), n_ambiguous=int(out.label.isna().sum()),
                            n_liquors_with_pos=int(out[out.label == 1].liquor_id.nunique()),
                            sources_per_liquor=out.drop_duplicates("liquor_id").n_sources.value_counts().to_dict())
    json.dump(rep, open(os.path.join(ROOT, "models", "consensus_label_report.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
