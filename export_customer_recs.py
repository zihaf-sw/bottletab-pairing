#!/usr/bin/env python3
"""손님 화면(A안)용 추천 미리 계산 -> web/recs.json

대상: 넣은 술 전체 (시뮬레이션 재고·품질과 무관)
  와인 X-Wines 100,646종 · 전통주/막걸리 1,420종 · 맥주 beerdic 129종  (craftbeer는 '스타일'이라 상품이 아니어서 제외)
가격: data_pairing/catalog_real.csv 의 실제 판매가(출처·URL). 없으면 null -> 화면에 '금액 미정'
점수: pairing_recommender.recommend 와 같은 방식
  final = 0.5 x 메뉴 맛 궁합 백분위 + 0.5 x 메뉴 음식분류 궁합 백분위 (+ 화면에서 단맛 취향 보정 5 x sp x (단맛-3))
메뉴마다, 그룹(와인/전통주/막걸리/맥주)마다 점수 상위 30종 + 가격 있는 술 상위 30종을 이유 문장과 함께 저장.
화면은 주종·단맛·예산을 고르면 이 후보 안에서 다시 정렬해 Top3 를 보여 줌.
"""
import json
import os
import re

import numpy as np
import pandas as pd

import pairing_recommender as pr

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "web")
N = 30
TYPE_KO = {"와인-Red": "레드 와인", "와인-White": "화이트 와인", "와인-Rosé": "로제 와인", "와인-Sparkling": "스파클링 와인",
           "와인-Dessert": "디저트 와인", "와인-Dessert/Port": "디저트·포트 와인"}


def full_pool():
    cat = pd.read_csv(os.path.join(pr.DP, "catalog_real.csv")).set_index("liquor_id")
    t = pd.read_csv(os.path.join(pr.DP, "traditional_liquors.csv"))
    T = pd.DataFrame(dict(liquor_id=t.liquor_id, name=t.product_name, source=t.source,
                          group=np.where(t.liquor_type.str.contains("막걸리"), "막걸리", "전통주"), liquor_type=t.liquor_type,
                          abv=t.abv, volume_ml=t.volume_ml, sweetness=t.kw_sweetness, acidity=t.kw_acidity, body=t.kw_body,
                          carbonation=t.kw_carbonation, tannin=t.tannin, aromatic=t.kw_aromatic, evidence=t.pairing_text.fillna(""),
                          listed_foods=t.foods.fillna(""), maker=t.brewery.fillna("")))
    b = pd.read_csv(os.path.join(pr.DP, "beer_liquors.csv")).drop_duplicates("liquor_id")
    B = pd.DataFrame(dict(liquor_id=b.liquor_id, name=b.name, source="beerdic 맥주", group="맥주", liquor_type=b.liquor_type,
                          abv=b.abv, volume_ml=b.k_kihya_volume_ml, sweetness=b.sweetness, acidity=b.acidity, body=b.body,
                          carbonation=b.carbonation, tannin=b.tannin, aromatic=b.aromatic, evidence="", listed_foods="", maker=""))
    x = pd.read_csv(os.path.join(pr.DP, "xwines_wines.csv"))
    W = pd.DataFrame(dict(liquor_id="W" + x.WineID.astype(str), name=x.WineryName + " " + x.WineName, source="X-Wines", group="와인",
                          liquor_type="와인-" + x.Type, abv=x.ABV, volume_ml=np.nan, sweetness=x.derived_sweetness, acidity=x.acidity,
                          body=x.body, carbonation=x.derived_carbonation, tannin=x.derived_tannin, aromatic=x.derived_aromatic,
                          evidence="", listed_foods=x.harmonize_foods.fillna(""), maker=x.WineryName,
                          country=x.Country, grapes=x.grapes, rating=x.rating_mean))
    P = pd.concat([T, B, W], ignore_index=True).drop_duplicates("liquor_id")
    P["product_id"] = P.liquor_id
    for c in ["price", "price_source", "price_url"]:
        P[c] = P.liquor_id.map(cat[c])
    P["volume_ml"] = P.liquor_id.map(cat.volume_ml).fillna(P.volume_ml)   # 가격은 쇼핑몰 판매 용량 기준
    shop_name = P.liquor_id.map(cat.name)
    P["name"] = np.where(P.group.eq("와인") & shop_name.notna(), shop_name, P.name)  # 판매 중인 와인은 한국어 상품명
    img = pd.read_csv(os.path.join(pr.DP, "catalog_images.csv")).set_index("liquor_id").image_url
    P["image_url"] = P.liquor_id.map(img)                                  # build_images.py (쇼핑몰 상품 사진)
    P["name"] = P.name.map(clean_name)
    P["price_bottle"], P["price_glass"] = P.price, np.nan
    return P


def clean_name(n):
    """상품명 뒤의 [6병/12병], 12병 같은 묶음 표기 제거"""
    n = re.sub(r"\s*\[[^\]]*\]\s*", " ", str(n))
    n = re.sub(r"\s*\(?\d+\s*(병|캔|입|팩)\)?\s*$", "", n)
    return re.sub(r"\s+", " ", n).strip()


def taste_tags(r):
    tags = []
    for a in ("sweetness", "acidity", "body", "carbonation"):
        v = r.get(a)
        if pd.isna(v):
            continue
        hi, lo = pr.TASTE_ADJ[a]
        if a == "carbonation" and v <= 1.5:
            tags.append("탄산 없음")
        elif v >= 3.6:
            tags.append(hi)
        elif v <= 2.4:
            tags.append(lo)
    return tags[:3]


def score_dish(model, cats, P, d, dmap, F, name):
    """메뉴 하나에 대해 술 목록 P 전체의 페어링 점수(base, 0~100 백분위 평균) 계산. 손님 화면·직원 화면 공용"""
    dsel = d[d.dish_name == name]
    sc = pr.score_all(model, cats, P, dsel)
    cm = dmap[dmap.dish_name == name].merge(F, on="food_category")
    fc = cm[["food_category", "weight", "f_main"] + [f"f_{a}" for a in pr.FOOD_AX]]
    kc = pr.cross(fc, P)
    kc["p"] = model.predict_proba(pr.to_model_frame(kc, cats))[:, 1] * kc.weight
    sc["category_score"] = sc.product_id.map(kc.groupby("product_id").p.sum())
    rp = pr.score_all(model, cats, pr.REF, dsel)
    kr = pr.cross(fc, pr.REF)
    kr["p"] = model.predict_proba(pr.to_model_frame(kr, cats))[:, 1] * kr.weight
    rc = kr.groupby(["source", "liquor_id"]).p.sum().reset_index()
    for src, idx in sc.groupby("source").groups.items():
        sc.loc[idx, "pair_pct"] = pr._pct(sc.loc[idx, "pair_score"], rp[rp.source == src].pair_score)
        sc.loc[idx, "category_pct"] = pr._pct(sc.loc[idx, "category_score"], rc[rc.source == src].p)
    sc["base"] = 0.5 * sc.pair_pct + 0.5 * sc.category_pct
    return sc, cm


def main():
    model, cats = pr.load_model()
    P = full_pool()
    d = pr.dish_frame()
    dishes = pd.read_csv(os.path.join(pr.D1, "dishes.csv"))
    dmap = pd.read_csv(os.path.join(pr.DP, "dish_category_map_real.csv"))
    fk = pd.read_csv(os.path.join(pr.DP, "food_categories.csv")).set_index("food_category").name_kr
    F = pr.food_cat_frame()
    med = P.groupby("liquor_type")[["acidity", "carbonation", "sweetness", "body", "tannin", "abv"]].median()
    out = {"meta": dict(n_liquors=int(len(P)), by_group=P.group.value_counts().to_dict(),
                        n_priced=int(P.price.notna().sum()), source="BottleTab 페어링 모델 (교차검증 AUC 와인 0.964 / 전통주 0.792 / 맥주 0.823)"),
           "dishes": [], "recs": {}}
    for _, dr in d.iterrows():
        name = dr.dish_name
        sc, cm = score_dish(model, cats, P, d, dmap, F, name)
        keep = []
        for g, gg in sc.groupby("group"):
            keep += list(gg.nlargest(N, "base").index) + list(gg[gg.price.notna()].nlargest(N, "base").index)
        picks = sc.loc[sorted(set(keep))]
        dish_cats = set(cm.food_category)
        items = []
        for _, r in picks.iterrows():
            why, _ = pr.explain(model, cats, r.to_dict(), med.loc[r.liquor_type].to_dict())
            listed = set(str(r.listed_foods).replace(";", ",").split(",")) & dish_cats if r.listed_foods else set()
            if listed:
                src = {"X-Wines": "X-Wines 페어링 목록", "beerdic 맥주": "맥주 블로그"}.get(r.source, "양조장·판매처 설명")
                why += f" ({src}에도 {', '.join(fk.get(c, c) for c in sorted(listed))} 안주로 나와요)"
            num = lambda v, k=1: None if pd.isna(v) else round(float(v), k)  # noqa: E731
            items.append(dict(id=r.liquor_id, name=r["name"], group=r.group,
                              type=TYPE_KO.get(r.liquor_type, str(r.liquor_type).replace("맥주-", "") if r.group == "맥주" else r.liquor_type),
                              abv=num(r.abv), ml=None if pd.isna(r.volume_ml) else int(r.volume_ml),
                              price=None if pd.isna(r.price) else int(r.price), price_source=None if pd.isna(r.price_source) else r.price_source,
                              price_url=None if pd.isna(r.price_url) else r.price_url,
                              img=None if pd.isna(r.image_url) else r.image_url,
                              sweet=num(r.sweetness, 2), base=round(float(r.base), 2), tags=taste_tags(r), why=why,
                              maker=None if pd.isna(r.maker) or not r.maker else str(r.maker),
                              country=None if "country" not in r or pd.isna(r.get("country")) else r.country))
        out["recs"][name] = items
        row = dishes[dishes.dish_name == name].iloc[0]
        out["dishes"].append(dict(name=name, cuisine=row.cuisine, main=row.main_ingredient,
                                  cats=[fk.get(c, c) for c in cm.sort_values("weight", ascending=False).food_category]))
        print(name, len(items), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "recs.json"), "w"), ensure_ascii=False, separators=(",", ":"))
    print("메뉴", len(out["dishes"]), "| 술 전체", out["meta"]["n_liquors"], out["meta"]["by_group"], "| 가격 있음", out["meta"]["n_priced"])


if __name__ == "__main__":
    main()
