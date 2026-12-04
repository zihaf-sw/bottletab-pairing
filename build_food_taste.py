#!/usr/bin/env python3
"""메뉴 60개의 맛 성분을 식약처 식품영양성분 통합DB(실측 영양값)로 채움.

입력  ../assignment3/foods_3sources.csv.gz (식약처 통합DB: 음식·가공식품·원재료성 식품, 100g 기준)
출력  data_pairing/dish_taste_real.csv   메뉴별 매칭된 DB 항목, 평균 영양값(100g당), 맛 축 0~1
규칙  메뉴 이름 -> DB 검색어(아래 QUERY, 대표 이름이 다르면 바꿔 적음) -> 그 이름으로 시작하는 항목들의 중앙값
      맛 축: fatty=지방(g), salty=나트륨(mg), sweet=당류(g), umami=단백질(g, 감칠맛 대용)
      -> DB '음식' 전체 분포에서의 백분위(0~1). 매운맛·신맛은 영양DB에 없어 다른 출처로 채움(spicy/sour는 빈칸).
"""
import os
import re
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "..", "assignment3", "foods_3sources.csv.gz")
OUT = os.path.join(ROOT, "data_pairing", "dish_taste_real.csv")
NUT = {"fatty": "지방(g)", "salty": "나트륨(mg)", "sweet": "당류(g)", "umami": "단백질(g)"}

# 메뉴 -> (데이터구분, 검색어 정규식). 검색어는 공백 제거한 식품명의 시작 부분과 맞춤
QUERY = {
    "해물파전": ("음식", r"해물파전$|해물파전_(?!간편)"), "김치전": ("음식", r"김치전$|김치전_"), "감자전": ("음식", r"감자전"),
    "육전": ("음식", r"완자전_소고기"), "굴전": ("음식", r"굴전"),
    "모둠전": ("음식", r"모둠전|모듬전|동태전|호박전|동그랑땡"), "녹두빈대떡": ("음식", r"녹두빈대떡|빈대떡"),
    "두부김치": ("음식", r"두부김치"), "보쌈": ("음식", r"제육\(돼지고기수육\)"), "족발": ("음식", r"족발"),
    "제육볶음": ("음식", r"제육볶음"), "닭볶음탕": ("음식", r"닭볶음탕$|닭볶음탕_(?!간편)"), "골뱅이무침": ("음식", r"골뱅이무침"),
    "오징어볶음": ("음식", r"오징어볶음"), "도토리묵무침": ("음식", r"도토리묵무침"), "어묵탕": ("음식", r"어묵탕|어묵국"),
    "홍합탕": ("음식", r"홍합탕|홍합국"), "계란말이": ("음식", r"달걀말이"), "닭강정": ("음식", r"닭강정"),
    "후라이드치킨": ("음식", r"닭튀김_.*(후라이드|프라이드)"), "양념치킨": ("음식", r"닭튀김_.*양념"), "떡볶이": ("음식", r"떡볶이$|떡볶이_"),
    "순대": ("음식", r"순대$|순대_"), "육회": ("음식", r"육회$|육회_"), "모둠회": ("음식", r"(생선회|광어회|넙치회|모둠회|모듬회)($|_)"),
    "장어구이": ("음식", r"장어구이"), "불고기": ("음식", r"불고기$|불고기_|소불고기|쇠고기불고기"), "소갈비찜": ("음식", r"소갈비찜$|소갈비찜_|갈비찜"),
    "삼겹살구이": ("음식", r"삼겹살구이"), "곱창구이": ("음식", r"곱창구이|소곱창구이"), "매운닭발": ("음식", r"닭발"),
    "해물탕": ("음식", r"해물탕$|해물탕_(?!간편)"), "버섯전골": ("음식", r"버섯전골$|버섯전골_(?!간편)"),
    "나물 모둠": ("음식", r"시금치나물|고사리나물|콩나물무침|도라지나물|숙주나물"), "잡채": ("음식", r"잡채$|잡채_"),
    "약과": ("음식", r"약과$|약과_"), "곶감치즈말이": ("원재료성 식품", r"감_곶감|곶감"),
    "치즈 플래터": ("가공식품", r".*(체다|고다|까망베르|카망베르|브리치즈|에멘탈|그뤼에르|만체고)(?!.*(파우더|소스|쿠키|맛))", "유가공품류"),
    "브리치즈와 꿀": ("가공식품", r".*(브리치즈|까망베르|카망베르)(?!.*(쿠키|소스|맛))", "유가공품류"), "하몽과 멜론": ("가공식품", r".*(하몽|프로슈토)", "식육가공품 및 포장육"),
    "트러플 감자튀김": ("음식", r"감자튀김"), "채끝 스테이크": ("음식", r"스테이크_소"), "연어 카르파초": ("원재료성 식품", r"연어류_.*생것"),
    "생굴": ("원재료성 식품", r"굴류_굴_육_생것"), "감바스 알 아히요": ("음식", r"감바스"), "까르보나라": ("음식", r"스파게티_.*까르보|까르보나라$|파스타_.*까르보"),
    "토마토 파스타": ("음식", r"스파게티_.*토마토|파스타_.*토마토"), "마르게리타 피자": ("음식", r"피자_.*마르게리타"),
    "시저 샐러드": ("음식", r"샐러드_.*시저"), "리코타 샐러드": ("음식", r"샐러드_.*리코타"), "다크초콜릿": ("가공식품", r".*다크초콜", "코코아가공품류 또는 초콜릿류"),
    "티라미수": ("가공식품", r"티라미수(케이크|$)", None), "마라샹궈": ("가공식품", r"마라샹궈(?!.*(소스|장|분말|면|양념))", "즉석식품류"), "오리 훈제구이": ("음식", r"훈제오리|오리훈제|오리구이"),
    "양갈비구이": ("원재료성 식품", r"양고기"), "가리비 버터구이": ("원재료성 식품", r"가리비류_.*(생것|삶은것)"), "감자 뇨끼 크림": ("가공식품", r"뇨끼|뇽끼"),
    "새우튀김": ("음식", r"새우튀김$|새우튀김_"), "김치찌개": ("음식", r"김치찌개"), "파김치 수육": ("음식", r"제육\(돼지고기수육\)|파김치$"),
}

d = pd.read_csv(SRC, low_memory=False)
d["k"] = d["식품명"].astype(str).str.replace(" ", "", regex=False)
for c in NUT.values():
    d[c] = pd.to_numeric(d[c], errors="coerce")
dish = pd.read_csv(os.path.join(ROOT, "data", "dishes.csv"))
ref = d[d["데이터구분명"] == "음식"]  # 백분위 기준: 식약처 '음식' 전체
rows = []
for name in dish.dish_name:
    kind, rx, *cat = QUERY[name]
    pool = d[d["데이터구분명"] == kind]
    if cat and cat[0]:
        pool = pool[pool["식품대분류명"] == cat[0]]
    m = pool[pool.k.str.match(rx.replace(" ", ""))]
    row = dict(dish_name=name, db_type=kind, db_query=rx, n_matched=len(m),
               db_items=";".join(m["식품명"].drop_duplicates().head(6)))
    for ax, col in NUT.items():
        v = m[col].median()  # DB에 값이 없으면(NaN) 빈칸 그대로 둠
        row[f"{col}_100g"] = v
        row[ax] = float((ref[col].dropna() <= v).mean()) if pd.notna(v) else np.nan
    rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(OUT, index=False, encoding="utf-8-sig")
print(out[["dish_name", "n_matched", "fatty", "salty", "sweet", "umami", "db_items"]].round(2).to_string(max_colwidth=50))
print("매칭 안 된 메뉴:", out[out.n_matched == 0].dish_name.tolist())


# ---------------------------------------------------------------------------
# 2) 매운맛·신맛: 만개의레시피 상위 5개 레시피 재료 중 해당 재료가 든 비율 (fetch_recipes.py 결과)
# ---------------------------------------------------------------------------
ss_path = os.path.join(ROOT, "external", "10000recipe", "dish_spicy_sour.csv")
if os.path.exists(ss_path):
    ss = pd.read_csv(ss_path)
    out = out.drop(columns=[c for c in ("spicy", "sour", "n_recipes") if c in out]).merge(
        ss[["dish_name", "n_recipes", "spicy", "sour"]], on="dish_name", how="left")
    out.to_csv(OUT, index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 3) 음식 분류 27개: 그 분류에 속하는 메뉴들의 실제 값 평균. 메뉴에 없는 분류는 DB에서 직접 (단일 재료라 매운·신 재료 없음 = 0)
# ---------------------------------------------------------------------------
CAT_DISHES = {
    "Beef": ["불고기", "소갈비찜", "육회", "채끝 스테이크", "육전"], "Lamb": ["양갈비구이"], "Game Meat": ["오리 훈제구이"],
    "Pork": ["보쌈", "족발", "제육볶음", "삼겹살구이", "순대", "파김치 수육"],
    "Poultry": ["후라이드치킨", "양념치킨", "닭강정", "닭볶음탕"], "Cured Meat": ["하몽과 멜론"],
    "Shellfish": ["생굴", "홍합탕", "가리비 버터구이", "감바스 알 아히요", "골뱅이무침", "오징어볶음", "해물탕"],
    "Rich Fish": ["장어구이", "연어 카르파초"], "Lean Fish": ["모둠회"],
    "Spicy Food": ["떡볶이", "매운닭발", "마라샹궈", "닭볶음탕", "제육볶음", "김치찌개"],
    "Pasta": ["까르보나라", "토마토 파스타", "감자 뇨끼 크림"], "Tomato Dishes": ["토마토 파스타", "마르게리타 피자"],
    "Mushrooms": ["버섯전골"], "Vegetarian": ["나물 모둠", "도토리묵무침", "시저 샐러드", "리코타 샐러드", "잡채"],
    "Appetizer": ["연어 카르파초", "하몽과 멜론", "리코타 샐러드"], "Snack": ["트러플 감자튀김", "새우튀김", "후라이드치킨"],
    "Hard Cheese": ["치즈 플래터"], "Maturated Cheese": ["치즈 플래터"], "Soft Cheese": ["브리치즈와 꿀"],
    "Sweet Dessert": ["약과", "다크초콜릿", "티라미수"], "Fruit Dessert": ["곶감치즈말이"],
    "Grilled/BBQ": ["삼겹살구이", "장어구이", "곱창구이", "양갈비구이"],
    "Jeon/Buchim": ["해물파전", "김치전", "감자전", "육전", "굴전", "모둠전", "녹두빈대떡"],
    "Korean Meal": ["김치찌개", "잡채", "나물 모둠", "불고기", "두부김치"],
}
CAT_DB = {"Blue Cheese": ("가공식품", r".*(고르곤졸라|블루치즈)(?!.*(크림치즈|요거트|소스|맛))", "유가공품류"),
          "Goat Cheese": ("가공식품", r".*(쉐브르|셰브르|염소치즈|고트치즈)", "유가공품류"),
          "Veal": ("가공식품", r".*송아지", "식육가공품 및 포장육")}
AX = ["fatty", "salty", "sweet", "umami", "spicy", "sour"]
cat_rows = []
dt = out.set_index("dish_name")
cats = pd.read_csv(os.path.join(ROOT, "data_pairing", "food_categories.csv"))
for c in cats.food_category:
    if c in CAT_DISHES:
        sub = dt.loc[CAT_DISHES[c]]
        r = {a: sub[a].mean() for a in AX if a in sub}
        r.update(food_category=c, basis="메뉴 평균: " + ", ".join(CAT_DISHES[c]))
    else:
        kind, rx, cat = CAT_DB[c]
        pool = d[(d["데이터구분명"] == kind) & (d["식품대분류명"] == cat)]
        m = pool[pool.k.str.match(rx)]
        r = {ax: float((ref[col].dropna() <= m[col].median()).mean()) if pd.notna(m[col].median()) else np.nan for ax, col in NUT.items()}
        r.update(spicy=0.0, sour=0.0, food_category=c,
                 basis=f"식약처DB {len(m)}건: " + ";".join(m["식품명"].drop_duplicates().head(3)) + " (단일 재료: 매운·신 재료 없음)")
    cat_rows.append(r)
ct = pd.DataFrame(cat_rows)[["food_category"] + AX + ["basis"]]
ct.to_csv(os.path.join(ROOT, "data_pairing", "food_category_taste_real.csv"), index=False, encoding="utf-8-sig")
print(ct.round(2).to_string(max_colwidth=60))

# ---------------------------------------------------------------------------
# 4) 메뉴 -> 음식 분류 연결: 위 CAT_DISHES 소속 관계(재료·조리법 이름 기준) 그대로, 같은 가중치
#    (예전 dish_category_map.csv 는 사람이 가중치를 정한 표라 대신 씀)
# ---------------------------------------------------------------------------
EXTRA = {"어묵탕": ["Korean Meal"], "계란말이": ["Korean Meal"]}
mem = {}
for c, ds in CAT_DISHES.items():
    for x in ds:
        mem.setdefault(x, []).append(c)
for x, cs in EXTRA.items():
    mem.setdefault(x, []).extend(cs)
dmap = pd.DataFrame([dict(dish_id=dish.set_index("dish_name").loc[x, "dish_id"], dish_name=x, food_category=c, weight=1 / len(cs))
                     for x, cs in mem.items() for c in cs])
assert set(dmap.dish_name) == set(dish.dish_name), set(dish.dish_name) - set(dmap.dish_name)
dmap.to_csv(os.path.join(ROOT, "data_pairing", "dish_category_map_real.csv"), index=False, encoding="utf-8-sig")
print("메뉴-분류 연결:", len(dmap), "줄")
