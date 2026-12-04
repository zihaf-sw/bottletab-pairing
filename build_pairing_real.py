#!/usr/bin/env python3
"""④ 음식 페어링: X-Wines Slim(실제 와인 1,007종)을 BottleTAB 데이터에 연결.

입력
  external/xwines_slim/XWines_Slim_1K_wines.csv, XWines_Slim_150K_ratings.csv  (CC0, 인용 필수)
  data/dishes.csv, data/products.csv  (generate_data.py 결과)
출력  data_pairing/
  xwines_wines.csv          와인 1,007종 + 파싱/파생 맛 피처
  food_categories.csv       X-Wines 음식 분류(정리본) + 맛 프로파일(직접 정의)
  wine_food_pairs.csv       와인 x 음식분류 학습 데이터 (label = X-Wines Harmonize 포함 여부, 실제 데이터)
  dish_category_map.csv     우리 메뉴 60개 -> X-Wines 음식 분류 연결표
  store_wines.csv           매장 와인 슬롯(P35~P53, P58~P60) <- 실제 X-Wines 와인
  dish_store_wine_eval.csv  메뉴 x 매장 와인 약한 정답(연결표 기반) -> 전이 성능 평가용
"""
import ast
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
XW = os.path.join(ROOT, "external", "xwines_slim")
OUT = os.path.join(ROOT, "data_pairing")
os.makedirs(OUT, exist_ok=True)

# 와인 정보: 전체판(100,646종)이 있으면 사용, 없으면 Slim(1,007종). 평점은 Slim 15만 건만 사용 (전체 2,100만 건은 받지 않음)
FULL = os.path.join(ROOT, "external", "xwines_full", "XWines_Full_100K_wines.csv")
wines = pd.read_csv(FULL if os.path.exists(FULL) else os.path.join(XW, "XWines_Slim_1K_wines.csv"))
print("와인:", len(wines), "종", "(Full)" if os.path.exists(FULL) else "(Slim)")
ratings = pd.read_csv(os.path.join(XW, "XWines_Slim_150K_ratings.csv"), low_memory=False)
dishes = pd.read_csv(os.path.join(ROOT, "data", "dishes.csv"))
products = pd.read_csv(os.path.join(ROOT, "data", "products.csv"))

# ----------------------------------------------------------------------------
# 1. 음식 분류 정리 (X-Wines 46개 -> 22개) + 맛 프로파일
# ----------------------------------------------------------------------------
SYN = {"Chicken": "Poultry", "Duck": "Game Meat", "Ham": "Cured Meat", "Cold Cuts": "Cured Meat",
       "Seafood": "Shellfish", "Fish": "Lean Fish", "Codfish": "Lean Fish", "Risotto": "Pasta",
       "Pizza": "Tomato Dishes", "Salad": "Vegetarian", "Aperitif": "Appetizer", "French Fries": "Snack",
       "Cheese": "Hard Cheese", "Cream": "Soft Cheese", "Cake": "Sweet Dessert", "Dessert": "Sweet Dessert",
       "Soufflé": "Sweet Dessert", "Chocolate": "Sweet Dessert", "Fruit": "Fruit Dessert",
       "Barbecue": "Grilled/BBQ", "Grilled": "Grilled/BBQ", "Light Stews": None}

# 맛 프로파일 (0~1, dishes.csv 와 같은 축). 일반적인 요리 특성 기준으로 정한 값.
#           name_kr, main, salty sweet sour spicy umami fatty intensity fishy
CAT = {
    "Beef":             ("소고기", "소", .5, .1, 0, .1, .8, .7, .9, 0),
    "Lamb":             ("양고기", "양", .5, 0, 0, .2, .7, .8, .9, 0),
    "Veal":             ("송아지고기", "소", .4, 0, 0, 0, .6, .5, .6, 0),
    "Game Meat":        ("야생육·오리", "오리", .5, .1, 0, .1, .8, .6, .9, 0),
    "Pork":             ("돼지고기", "돼지", .5, .2, 0, .1, .6, .8, .6, 0),
    "Poultry":          ("가금류(닭)", "닭", .4, .1, 0, .1, .5, .5, .5, 0),
    "Cured Meat":       ("햄·샤퀴테리", "돼지", .8, .1, 0, 0, .7, .6, .6, 0),
    "Shellfish":        ("조개·갑각류", "해산물", .5, .1, .1, 0, .7, .3, .4, .5),
    "Rich Fish":        ("기름진 생선", "해산물", .4, .1, 0, 0, .6, .7, .6, .5),
    "Lean Fish":        ("담백한 생선", "해산물", .4, 0, .1, 0, .5, .2, .3, .5),
    "Spicy Food":       ("매운 음식", "혼합", .6, .3, 0, .9, .6, .5, .8, 0),
    "Pasta":            ("파스타·리소토", "곡물", .5, .1, .1, 0, .7, .6, .6, 0),
    "Tomato Dishes":    ("토마토 요리·피자", "곡물", .5, .2, .6, 0, .6, .5, .6, 0),
    "Mushrooms":        ("버섯 요리", "채소", .4, 0, 0, 0, .9, .3, .5, 0),
    "Vegetarian":       ("채소 요리·샐러드", "채소", .3, .1, .3, 0, .3, .2, .3, 0),
    "Appetizer":        ("가벼운 전채", "혼합", .5, .1, .1, 0, .4, .4, .3, .1),
    "Snack":            ("스낵·튀김", "혼합", .6, .1, 0, 0, .4, .8, .4, 0),
    "Hard Cheese":      ("하드 치즈", "유제품", .7, .1, .1, 0, .8, .8, .7, 0),
    "Maturated Cheese": ("숙성 치즈", "유제품", .7, .1, .1, 0, .9, .8, .8, 0),
    "Soft Cheese":      ("소프트 치즈", "유제품", .4, .2, .1, 0, .5, .8, .4, 0),
    "Goat Cheese":      ("염소 치즈", "유제품", .5, .1, .4, 0, .5, .6, .5, 0),
    "Blue Cheese":      ("블루 치즈", "유제품", .9, .1, .1, 0, .9, .8, .9, 0),
    "Sweet Dessert":    ("단 디저트", "디저트", .1, .9, 0, 0, .1, .6, .6, 0),
    "Fruit Dessert":    ("과일 디저트", "디저트", .1, .7, .4, 0, .1, .2, .3, 0),
    "Grilled/BBQ":      ("숯불·바비큐", "혼합", .6, .3, 0, .1, .7, .7, .8, 0),
    # 아래 2개는 X-Wines에 없는 분류 -> 전통주 라벨로만 학습 (와인 쪽에는 행을 만들지 않음)
    "Jeon/Buchim":      ("전·부침", "혼합", .5, .1, 0, .1, .5, .8, .5, .1),
    "Korean Meal":      ("한식 일반", "혼합", .6, .2, .2, .3, .6, .4, .6, .1),
}
NOT_IN_XWINES = {"Jeon/Buchim", "Korean Meal"}
food_cats = pd.DataFrame([dict(food_category=k, name_kr=v[0], main_ingredient=v[1], salty=v[2], sweet=v[3], sour=v[4],
                               spicy=v[5], umami=v[6], fatty=v[7], intensity=v[8], fishy=v[9]) for k, v in CAT.items()])


def norm_foods(s):
    out = []
    for f in ast.literal_eval(s):
        f = SYN.get(f, f)
        if f and f in CAT and f not in out:
            out.append(f)
    return out


wines["foods"] = wines.Harmonize.apply(norm_foods)
wines["grapes"] = wines.Grapes.apply(ast.literal_eval)

# ----------------------------------------------------------------------------
# 2. 와인 맛 피처: X-Wines 원본(바디·산도·도수·종류) + 품종 기반 파생(타닌·당도·향)
# ----------------------------------------------------------------------------
BODY = {"Very light-bodied": 1, "Light-bodied": 2, "Medium-bodied": 3, "Full-bodied": 4, "Very full-bodied": 5}
ACID = {"Low": 2, "Medium": 3, "High": 4.5}
# 품종별 일반적 특성 (타닌 1~5, 향의 화려함 1~5, 잔당 경향 0~2). 일반 와인 교재 수준의 지식으로 정한 근사값.
GRAPE = {
    "Cabernet Sauvignon": (5, 3, 0), "Merlot": (3, 3, 0), "Pinot Noir": (2, 4, 0), "Spätburgunder": (2, 4, 0),
    "Syrah/Shiraz": (4, 4, 0), "Cabernet Franc": (3, 3, 0), "Malbec": (4, 4, 0), "Touriga Nacional": (5, 4, 0),
    "Touriga Franca": (4, 3, 0), "Tinta Roriz": (4, 3, 0), "Tempranillo": (4, 3, 0), "Petit Verdot": (5, 3, 0),
    "Grenache": (2, 4, 0), "Garnacha": (2, 4, 0), "Nebbiolo": (5, 4, 0), "Sangiovese": (4, 3, 0),
    "Carmenère": (3, 3, 0), "Tinta Barroca": (3, 3, 0), "Tinto Cão": (4, 3, 0), "Barbera": (2, 3, 0),
    "Cinsault": (2, 3, 0), "Gamay": (2, 4, 0), "Zinfandel": (3, 4, 0), "Primitivo": (3, 4, 0),
    "Mourvèdre": (4, 3, 0), "Monastrell": (4, 3, 0), "Tannat": (5, 3, 0), "Aglianico": (5, 3, 0),
    "Montepulciano": (3, 3, 0), "Corvina": (2, 3, 0), "Rondinella": (2, 3, 0), "Dolcetto": (3, 3, 0),
    "Pinotage": (3, 3, 0), "Carignan": (3, 3, 0), "Alicante Bouschet": (4, 3, 0), "Baga": (5, 3, 0),
    "Chardonnay": (1, 3, 0), "Sauvignon Blanc": (1, 5, 0), "Riesling": (1, 5, 1), "Viognier": (1, 5, 0),
    "Sémillon": (1, 3, 0), "Chenin Blanc": (1, 4, 1), "Pinot Gris": (1, 3, 0), "Pinot Grigio": (1, 3, 0),
    "Gewürztraminer": (1, 5, 1), "Muscat/Moscato": (1, 5, 2), "Muscat Blanc à Petits Grains": (1, 5, 2),
    "Albariño": (1, 4, 0), "Grüner Veltliner": (1, 4, 0), "Glera": (1, 4, 1), "Pinot Meunier": (1, 3, 0),
    "Torrontés": (1, 5, 0), "Alvarinho": (1, 4, 0), "Loureiro": (1, 4, 0), "Arinto": (1, 3, 0),
}
TYPE_DEFAULT = {"Red": (3, 3, 0), "White": (1, 3, 0), "Rosé": (1.5, 4, 0), "Sparkling": (1, 3, 0),
                "Dessert": (1, 4, 2), "Dessert/Port": (3, 4, 2)}


def derive(r):
    known = [GRAPE[g] for g in r.grapes if g in GRAPE]
    base = TYPE_DEFAULT[r.Type]
    if known:
        tan, aro, sw = (np.mean([k[i] for k in known]) for i in range(3))
    else:
        tan, aro, sw = base
    if r.Type in ("White", "Sparkling"):
        tan = 1.0
    if r.Type == "Rosé":
        tan = min(tan, 2.0)
    sweet = 1 + sw
    if r.Type in ("Dessert", "Dessert/Port"):
        sweet = 5
    elif r.ABV < 9:
        sweet = max(sweet, 4)          # 모스카토 다스티처럼 저도수 = 잔당 많음
    carb = 5 if r.Type == "Sparkling" else (3 if r.ABV < 9 and r.Type == "White" else 1)
    return pd.Series(dict(body=BODY[r.Body], acidity=ACID[r.Acidity], derived_tannin=round(tan, 2),
                          derived_aromatic=round(aro, 2), derived_sweetness=round(min(sweet, 5), 2),
                          derived_carbonation=carb, grape_known=bool(known)))


wf = pd.concat([wines, wines.apply(derive, axis=1)], axis=1)
rs = ratings.groupby("WineID").Rating.agg(rating_mean="mean", rating_count="size").round(3)
wf = wf.merge(rs, left_on="WineID", right_index=True, how="left")
wf["foods"] = wf.foods.apply(lambda x: ";".join(x))
wf["grapes"] = wf.grapes.apply(lambda x: ";".join(x))
wf["n_grapes"] = wf.grapes.str.count(";") + 1
keep = ["WineID", "WineName", "Type", "Elaborate", "grapes", "n_grapes", "ABV", "Body", "Acidity", "body", "acidity",
        "derived_tannin", "derived_sweetness", "derived_carbonation", "derived_aromatic", "grape_known",
        "Country", "RegionName", "WineryName", "rating_mean", "rating_count", "foods", "Harmonize"]
wf = wf[keep].rename(columns={"Harmonize": "harmonize_raw", "foods": "harmonize_foods"})

# ----------------------------------------------------------------------------
# 3. 학습 데이터: 와인 x 음식분류 (실제 라벨)
# ----------------------------------------------------------------------------
rows = []
for _, w in wf.iterrows():
    fs = set(w.harmonize_foods.split(";")) if w.harmonize_foods else set()
    for c in CAT:
        if c not in NOT_IN_XWINES:
            rows.append((w.WineID, c, int(c in fs), len(fs)))
pairs = pd.DataFrame(rows, columns=["WineID", "food_category", "label_harmonize", "n_foods_listed"])

# ----------------------------------------------------------------------------
# 4. 메뉴 60개 -> 음식 분류 연결 (가중치 합 1)
# ----------------------------------------------------------------------------
DMAP = {
    "해물파전": {"Jeon/Buchim": .5, "Shellfish": .3, "Korean Meal": .2},
    "김치전": {"Jeon/Buchim": .6, "Spicy Food": .2, "Korean Meal": .2},
    "감자전": {"Jeon/Buchim": .7, "Vegetarian": .1, "Korean Meal": .2},
    "육전": {"Jeon/Buchim": .6, "Beef": .3, "Korean Meal": .1},
    "굴전": {"Jeon/Buchim": .6, "Shellfish": .4},
    "모둠전": {"Jeon/Buchim": .7, "Korean Meal": .3},
    "녹두빈대떡": {"Jeon/Buchim": .7, "Pork": .3},
    "두부김치": {"Pork": .5, "Spicy Food": .3, "Vegetarian": .2},
    "보쌈": {"Pork": 1.0},
    "족발": {"Pork": .8, "Cured Meat": .2},
    "제육볶음": {"Pork": .5, "Spicy Food": .5},
    "닭볶음탕": {"Poultry": .5, "Spicy Food": .5},
    "골뱅이무침": {"Shellfish": .5, "Spicy Food": .5},
    "오징어볶음": {"Shellfish": .5, "Spicy Food": .5},
    "도토리묵무침": {"Vegetarian": 1.0},
    "어묵탕": {"Lean Fish": .6, "Appetizer": .4},
    "홍합탕": {"Shellfish": 1.0},
    "계란말이": {"Appetizer": .6, "Vegetarian": .4},
    "닭강정": {"Poultry": .5, "Snack": .3, "Spicy Food": .2},
    "후라이드치킨": {"Poultry": .6, "Snack": .4},
    "양념치킨": {"Poultry": .5, "Snack": .2, "Spicy Food": .3},
    "떡볶이": {"Spicy Food": .7, "Snack": .3},
    "순대": {"Pork": .7, "Snack": .3},
    "육회": {"Beef": 1.0},
    "모둠회": {"Lean Fish": .6, "Rich Fish": .4},
    "장어구이": {"Rich Fish": .7, "Grilled/BBQ": .3},
    "불고기": {"Beef": .7, "Grilled/BBQ": .3},
    "소갈비찜": {"Beef": 1.0},
    "삼겹살구이": {"Pork": .6, "Grilled/BBQ": .4},
    "곱창구이": {"Grilled/BBQ": .5, "Beef": .5},
    "매운닭발": {"Spicy Food": .7, "Poultry": .3},
    "해물탕": {"Shellfish": .6, "Spicy Food": .4},
    "버섯전골": {"Mushrooms": .7, "Vegetarian": .3},
    "나물 모둠": {"Vegetarian": 1.0},
    "잡채": {"Vegetarian": .5, "Beef": .3, "Pasta": .2},
    "약과": {"Sweet Dessert": 1.0},
    "곶감치즈말이": {"Fruit Dessert": .6, "Soft Cheese": .4},
    "치즈 플래터": {"Hard Cheese": .4, "Maturated Cheese": .4, "Blue Cheese": .2},
    "브리치즈와 꿀": {"Soft Cheese": .8, "Fruit Dessert": .2},
    "하몽과 멜론": {"Cured Meat": .8, "Fruit Dessert": .2},
    "트러플 감자튀김": {"Snack": .7, "Mushrooms": .3},
    "채끝 스테이크": {"Beef": .7, "Grilled/BBQ": .3},
    "연어 카르파초": {"Rich Fish": .7, "Appetizer": .3},
    "생굴": {"Shellfish": 1.0},
    "감바스 알 아히요": {"Shellfish": .8, "Appetizer": .2},
    "까르보나라": {"Pasta": .8, "Cured Meat": .2},
    "토마토 파스타": {"Pasta": .5, "Tomato Dishes": .5},
    "마르게리타 피자": {"Tomato Dishes": .7, "Soft Cheese": .3},
    "시저 샐러드": {"Vegetarian": .7, "Appetizer": .3},
    "리코타 샐러드": {"Vegetarian": .6, "Soft Cheese": .4},
    "다크초콜릿": {"Sweet Dessert": 1.0},
    "티라미수": {"Sweet Dessert": 1.0},
    "마라샹궈": {"Spicy Food": .8, "Beef": .2},
    "오리 훈제구이": {"Game Meat": .7, "Grilled/BBQ": .3},
    "양갈비구이": {"Lamb": .8, "Grilled/BBQ": .2},
    "가리비 버터구이": {"Shellfish": 1.0},
    "감자 뇨끼 크림": {"Pasta": 1.0},
    "새우튀김": {"Shellfish": .6, "Snack": .4},
    "김치찌개": {"Pork": .5, "Spicy Food": .5},
    "파김치 수육": {"Pork": .7, "Spicy Food": .3},
}
assert set(DMAP) == set(dishes.dish_name), set(dishes.dish_name) ^ set(DMAP)
# 한식 메뉴에는 '한식 일반' 20%를 섞음 (전통주 설명에 '한식과 잘 어울린다'가 많아서)
for _d in dishes[dishes.cuisine == "한식"].dish_name:
    if "Korean Meal" not in DMAP[_d] and "Jeon/Buchim" not in DMAP[_d]:
        DMAP[_d] = {k: round(v * 0.8, 3) for k, v in DMAP[_d].items()} | {"Korean Meal": 0.2}
dmap = pd.DataFrame([dict(dish_id=dishes.set_index("dish_name").loc[d, "dish_id"], dish_name=d, food_category=c, weight=w)
                     for d, m in DMAP.items() for c, w in m.items()])
assert np.allclose(dmap.groupby("dish_id").weight.sum(), 1)

# ----------------------------------------------------------------------------
# 5. 매장 와인 슬롯 <- 실제 와인 (평점 많은 순, 품종 겹치지 않게)
# ----------------------------------------------------------------------------
SLOT = {"레드와인": "Red", "화이트와인": "White", "스파클링와인": "Sparkling", "로제와인": "Rosé"}
used, store = set(), []
for cat, typ in SLOT.items():
    slots = products[products.category == cat].product_id.tolist()
    cand = wf[(wf.Type == typ) & (wf.harmonize_foods != "")].sort_values("rating_count", ascending=False)
    seen_grape = set()
    for _, w in cand.iterrows():
        if len(store) and sum(s["category"] == cat for s in store) == len(slots):
            break
        g = w.grapes.split(";")[0]
        if g in seen_grape or w.WineID in used:
            continue
        seen_grape.add(g)
        used.add(w.WineID)
        pid = slots[sum(s["category"] == cat for s in store)]
        store.append(dict(product_id=pid, category=cat, WineID=w.WineID, WineName=w.WineName, WineryName=w.WineryName,
                          Country=w.Country, grapes=w.grapes, ABV=w.ABV, body=w.body, acidity=w.acidity,
                          derived_tannin=w.derived_tannin, derived_sweetness=w.derived_sweetness,
                          derived_carbonation=w.derived_carbonation, rating_mean=w.rating_mean,
                          rating_count=w.rating_count, harmonize_foods=w.harmonize_foods))
store = pd.DataFrame(store)
natural = products[products.category == "내추럴와인"].product_id.tolist()

# 메뉴 x 매장 와인 약한 정답: 메뉴의 음식분류 가중치 중 와인 Harmonize 에 포함된 비율
ev = []
for _, d in dishes.iterrows():
    m = DMAP[d.dish_name]
    for _, s in store.iterrows():
        fs = set(s.harmonize_foods.split(";"))
        ev.append(dict(dish_id=d.dish_id, dish_name=d.dish_name, product_id=s.product_id, WineID=s.WineID,
                       weak_match_score=round(sum(w for c, w in m.items() if c in fs), 3)))
ev = pd.DataFrame(ev)


def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8-sig")
    print(f"{name:28s} {len(df):>7,d} rows")


save(wf, "xwines_wines.csv")
save(food_cats, "food_categories.csv")
save(pairs, "wine_food_pairs.csv")
save(dmap, "dish_category_map.csv")
save(store, "store_wines.csv")
save(ev, "dish_store_wine_eval.csv")
print("positive rate:", round(pairs.label_harmonize.mean(), 3), "| grape lookup coverage:", round(wf.grape_known.mean(), 3),
      "| natural-wine slots without X-Wines match:", natural)
