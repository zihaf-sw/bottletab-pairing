#!/usr/bin/env python3
"""직원 화면용 데이터 -> web/staff.json
③ 품질 예측(GRU) + ④ 페어링 추천을 합쳐서 "이 메뉴 주문엔 ○○ 냉장고 ○○ 칸의 ○○번 병을 가져가세요"를 만든다.

1) 매장 상품 연결: data_v3 매장 상품(가상 이름, 22종류)마다 같은 종류의 '실제 판매 중인 술'(catalog_real, 가격·사진 있음)을 하나씩 겹치지 않게 연결
   생/프리미엄/살균 막걸리 -> 막걸리, 약주·청주 -> 약주·청주, 증류식소주 -> 증류주(20도 이상), 과실주·한국와인 -> 과실주·한국와인,
   레드/화이트/스파클링/로제/디저트/주정강화 와인 -> 같은 종류 와인, 라거 병맥주 -> 라거·필스너, 수제맥주 -> 에일·밀맥주 등
   사케·생사케·위스키·진·리큐르·희석식소주·내추럴와인은 페어링 데이터가 없어 추천 대상에서 빠짐 (재고 위치는 그대로 보여 줌)
2) 페어링 점수: export_customer_recs.score_dish (손님 화면과 같은 점수)
3) 병 상태: dl_train.py predict 결과(dl_cache/pred_all.csv). 학습에 안 쓴 test 매장만 내보냄 (예측이 정직하도록)
"""
import json
import os

import numpy as np
import pandas as pd

import export_customer_recs as ec
import pairing_recommender as pr

ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "data_v3")
TODAY = pd.Timestamp("2026-11-28 23:00")
POS_KO = {"back": "안쪽", "middle": "가운데", "front": "앞쪽", "door": "문칸", "lower": "아래 칸", "upper": "위 칸",
          "floor": "바닥", "rack": "선반", "top": "맨 위"}
MAP = {  # data_v3 종류 -> (실제 술 그룹, liquor_type 조건)
    "생막걸리": ("막걸리", None), "프리미엄 생막걸리": ("막걸리", None), "살균막걸리": ("막걸리", None),
    "약주·청주": ("전통주", ["약주·청주"]), "증류식소주": ("전통주", ["증류주"]), "과실주·한국와인": ("전통주", ["과실주·한국와인"]),
    "레드와인": ("와인", ["와인-Red"]), "화이트와인": ("와인", ["와인-White"]), "스파클링·샴페인": ("와인", ["와인-Sparkling"]),
    "로제와인": ("와인", ["와인-Rosé"]), "디저트와인": ("와인", ["와인-Dessert/Port"]), "주정강화와인": ("와인", ["와인-Dessert/Port"]),
    "라거 병맥주": ("맥주", ["맥주-라거", "맥주-필스너", "맥주-페일라거"]),
    "수제맥주": ("맥주", ["맥주-에일", "맥주-밀맥주", "맥주-바이젠", "맥주-둔켈/흑맥주", "맥주-퀼시", "맥주-라들러", "맥주-기타"]),
}


def link_products(P, prods):
    rng = np.random.default_rng(20261128)
    used, link = set(), {}
    for _, p in prods.sort_values("product_id").iterrows():
        if p.category not in MAP:
            continue
        g, types = MAP[p.category]
        c = P[(P.group == g) & (P.price.notna())]
        if types:
            c = c[c.liquor_type.isin(types)]
        if p.category == "증류식소주":
            c = c[c.abv >= 20]
        free = c[~c.liquor_id.isin(used)]
        c = free if len(free) else c
        if len(c):
            lid = str(c.liquor_id.iloc[int(rng.integers(len(c)))])
            used.add(lid); link[p.product_id] = lid
    return link


def main():
    prods = pd.read_csv(os.path.join(D, "products.csv"))
    P = ec.full_pool()
    link = link_products(P, prods)
    real = P[P.liquor_id.isin(set(link.values()))].copy()
    print("상품", len(prods), "| 실제 술 연결", len(link), "| 서로 다른 실제 술", real.liquor_id.nunique(), flush=True)

    # 페어링 점수 (메뉴 x 연결된 실제 술)
    model, cats = pr.load_model()
    d = pr.dish_frame()
    dishes = pd.read_csv(os.path.join(pr.D1, "dishes.csv"))
    dmap = pd.read_csv(os.path.join(pr.DP, "dish_category_map_real.csv"))
    F = pr.food_cat_frame()
    med = P.groupby("liquor_type")[["acidity", "carbonation", "sweetness", "body", "tannin", "abv"]].median()
    pair, dish_list = {}, []
    cache = os.path.join(ROOT, "dl_cache", "staff_pair.json")   # 페어링 계산은 오래 걸려서(약 7분) 연결이 같으면 재사용
    if os.path.exists(cache):
        c = json.load(open(cache))
        if c.get("link") == link:
            pair, dish_list = c["pair"], c["dishes"]
    for name in ([] if pair else d.dish_name):
        sc, cm = ec.score_dish(model, cats, real, d, dmap, F, name)
        pair[name] = {}
        for _, r in sc.iterrows():
            why, _ = pr.explain(model, cats, r.to_dict(), med.loc[r.liquor_type].to_dict())
            pair[name][r.liquor_id] = [round(float(r.base), 1), why]
        row = dishes[dishes.dish_name == name].iloc[0]
        dish_list.append(dict(name=name, cuisine=row.cuisine))
        print(name, flush=True)
    json.dump(dict(link=link, pair=pair, dishes=dish_list), open(cache, "w"), ensure_ascii=False)

    # 매장·병 (test 매장, 지금 재고)
    st = pd.read_csv(os.path.join(D, "stores.csv"))
    st = st[st.split == "test"]
    zones = pd.read_csv(os.path.join(D, "storage_zones.csv")).set_index("zone_id")
    b = pd.read_csv(os.path.join(D, "bottles.csv"), parse_dates=["arrival_ts", "opened_ts"])
    b = b[(b.status == "재고") & b.store_id.isin(st.store_id)]
    pred = pd.read_csv(os.path.join(ROOT, "dl_cache", "pred_all.csv")).set_index("bottle_id").drop(columns="split")
    truth = pd.read_csv(os.path.join(D, "truth_bottles.csv")).set_index("bottle_id").true_state_now
    b = b.join(pred, on="bottle_id")
    pmeta = prods.set_index("product_id")
    rmeta = real.set_index("liquor_id")
    out_st = []
    for _, s in st.sort_values("store_id").iterrows():
        bs = b[b.store_id == s.store_id]
        items = []
        for pid, g in bs.groupby("product_id"):
            lid = link.get(pid)
            r = rmeta.loc[lid] if lid else None
            bottles = []
            for _, x in g.sort_values("arrival_ts").iterrows():
                z = zones.loc[x.current_zone]
                bottles.append(dict(id=x.bottle_id, zone=x.current_zone, zone_name=z.zone_name, pos=POS_KO.get(x.current_position, x.current_position),
                                    box=x.box_id.split("_")[-1], slot=int(x.box_slot), days_in=int((TODAY - x.arrival_ts).days),
                                    opened=bool(pd.notna(x.opened_ts)), state=x.pred_state, q=round(float(x.pred_quality), 3),
                                    p_bad=round(float(x.p_caution + x.p_danger), 3), focus=int(x.focus_days_ago),
                                    truth=truth.get(x.bottle_id)))
            items.append(dict(pid=pid, category=pmeta.loc[pid, "category"], shop_name=pmeta.loc[pid, "product_name"],
                              real_id=lid, name=None if r is None else r["name"], group=None if r is None else r.group,
                              type=None if r is None else str(r.liquor_type).replace("와인-", "").replace("맥주-", ""),
                              price=None if r is None or pd.isna(r.price) else int(r.price),
                              img=None if r is None or pd.isna(r.image_url) else r.image_url, bottles=bottles))
        zl = [dict(id=zid, name=z.zone_name, role=z.role) for zid, z in zones[zones.store_id == s.store_id].iterrows()]
        out_st.append(dict(id=s.store_id, type=s.store_type, region=s.region, zones=zl, items=items))
        print(s.store_id, s.store_type, "상품", len(items), "병", len(bs), flush=True)
    # 손님 화면 '매장 모드'용 술 정보 (손님 화면 recs.json 과 같은 모양)
    num = lambda v, k=1: None if pd.isna(v) else round(float(v), k)  # noqa: E731
    info = {}
    for lid, r in rmeta.iterrows():
        info[lid] = dict(id=lid, name=ec.clean_name(r["name"]), group=r.group,
                         type=ec.TYPE_KO.get(r.liquor_type, str(r.liquor_type).replace("맥주-", "") if r.group == "맥주" else r.liquor_type),
                         abv=num(r.abv), ml=None if pd.isna(r.volume_ml) else int(r.volume_ml),
                         price=None if pd.isna(r.price) else int(r.price), price_source=None if pd.isna(r.price_source) else r.price_source,
                         price_url=None if pd.isna(r.price_url) else r.price_url, img=None if pd.isna(r.image_url) else r.image_url,
                         sweet=num(r.sweetness, 2), tags=ec.taste_tags(r),
                         maker=None if pd.isna(r.maker) or not r.maker else str(r.maker),
                         country=None if "country" not in r or pd.isna(r.get("country")) else r.country)
    out = dict(today=str(TODAY.date()), stores=out_st, dishes=dish_list, pair=pair, info=info,
               meta=dict(model="GRU 시계열 품질 예측 + HistGradientBoosting 페어링", note="test 매장(학습에 안 쓴 매장)만"))
    json.dump(out, open(os.path.join(ROOT, "web", "staff.json"), "w"), ensure_ascii=False, separators=(",", ":"))
    print("저장 web/staff.json", round(os.path.getsize(os.path.join(ROOT, "web", "staff.json")) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
