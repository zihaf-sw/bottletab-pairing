#!/usr/bin/env python3
"""④ 전통주 페어링: 한국농수산식품유통공사 전통주정보(공공데이터포털 15048755) -> X-Wines와 같은 음식 분류로 정리.

입력  /Users/.../Downloads/한국농수산식품유통공사_전통주정보_20260731.csv (cp949) -> external/kati/ 에 복사해 둠
출력  data_pairing/
  traditional_liquors.csv        전통주 1,251종 + 주종 정리 + 소개문에서 뽑은 맛 키워드 + 추출한 음식 분류
  traditional_food_pairs.csv     전통주 x 음식분류 (label = '특징' 문장에 그 음식이 언급됐는지, 실제 데이터)
  liquor_food_pairs_all.csv      와인(X-Wines) + 전통주를 한 표로 합친 학습 데이터
"""
import os
import re
import shutil

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = "/Users/soyeon/Downloads/한국농수산식품유통공사_전통주정보_20260731.csv"
KATI = os.path.join(ROOT, "external", "kati")
OUT = os.path.join(ROOT, "data_pairing")
os.makedirs(KATI, exist_ok=True)
local = os.path.join(KATI, os.path.basename(SRC))
if os.path.exists(SRC) and not os.path.exists(local):
    shutil.copy(SRC, local)
d = pd.read_csv(local, encoding="cp949")
d.insert(0, "liquor_id", [f"K{i + 1:04d}" for i in range(len(d))])

# ---- 주종 정리
TYPE = {"탁주(고도)": "막걸리·탁주(고도)", "탁주(저도)": "막걸리·탁주(저도)", "약주": "약주·청주", "증류주": "증류주",
        "과실주": "과실주·한국와인", "리큐르": "리큐르"}
d["liquor_type"] = d["성분1"].map(TYPE).fillna("기타")

# ---- 음식 키워드 -> 음식 분류 (X-Wines 정리본 25개와 동일)
FOOD_KW = {
    "Beef": r"소고기|쇠고기|한우|불고기|갈비찜|소갈비|육회|스테이크|떡갈비|너비아니|등심|차돌|어복쟁반|육전|장조림|육류",
    "Pork": r"돼지|수육|보쌈|삼겹|족발|제육|목살|돈가스|돈까스|순대|편육|감자탕|육류",
    "Poultry": r"닭|치킨|백숙|삼계탕|가금",
    "Game Meat": r"오리|꿩|훈제",
    "Lamb": r"양고기|양갈비",
    "Cured Meat": r"햄|하몽|살라미|소시지|소세지|육포|샤퀴테리",
    "Shellfish": r"해산물|조개|굴|새우|꽃게|대게|랍스터|홍합|전복|문어|오징어|낙지|골뱅이|해물|관자|가리비|멍게|해삼",
    "Rich Fish": r"장어|연어|고등어|참치|방어|갈치|삼치",
    "Lean Fish": r"생선|광어|우럭|도미|대구|홍어|민물고기|세비체|초밥|스시|(?<![가-힣])회(?![가-힣])|생선회|숭어|조기|굴비",
    "Spicy Food": r"매운|매콤|얼큰|떡볶이|닭발|김치찌개|마라|낙지볶음|매운탕|고추장|짬뽕|부대찌개|닭볶음탕",
    "Pasta": r"파스타|리조또|리소토",
    "Tomato Dishes": r"토마토|피자",
    "Mushrooms": r"버섯|송이",
    "Vegetarian": r"나물|채소|야채|샐러드|두부|도토리|묵무침|비빔밥|산채|냉채|겉절이|김치(?!찌개|전)",
    "Appetizer": r"카나페|까나페|전채|핑거푸드|구절판|견과|에피타이저|애피타이저",
    "Snack": r"튀김|과자|스낵|감자칩|나쵸|팝콘|크래커",
    "Jeon/Buchim": r"파전|김치전|육전|해물전|녹두전|빈대떡|부침|모둠전|동그랑땡|굴전|전류|전 종류|전종류|전 요리|감자전|호박전|전과",
    "Korean Meal": r"한식|명절|제사|차례|한정식|집밥|반찬|백반",
    "Hard Cheese": r"치즈(?!케이크)",
    "Soft Cheese": r"브리|까망베르|카망베르|크림치즈|리코타",
    "Blue Cheese": r"블루치즈|고르곤졸라",
    "Sweet Dessert": r"디저트|케이크|케잌|초콜릿|초콜렛|아이스크림|한과|약과|쿠키|떡(?!볶이|갈비)|양갱|정과",
    "Fruit Dessert": r"과일|딸기|수박|멜론|생과일",
    "Grilled/BBQ": r"구이|바비큐|바베큐|숯불|그릴",
}
FOOD_RE = {k: re.compile(v) for k, v in FOOD_KW.items()}


def foods_in(text):
    if not isinstance(text, str):
        return []
    return [k for k, rx in FOOD_RE.items() if rx.search(text)]


d["pairing_text"] = d["특징"].fillna("")
d["foods"] = d.pairing_text.apply(foods_in)
d["korean_food_general"] = d.pairing_text.str.contains("한식|명절|제사|차례|한정식").astype(int)
d["has_pairing_info"] = (d.foods.str.len() > 0).astype(int)

# ---- 제품소개·특징 문장에서 '맛을 뜻하는 표현'만 뽑아 맛 축(1~5)에 매핑 (언급 없으면 NaN = 모름)
# 축마다 규칙을 [부정 -> 강함 -> 단순 언급] 순서로 찾고, 찾은 부분은 지워서 중복으로 잡히지 않게 함.
# 한 술에 여러 표현이 있으면 평균. 뽑힌 표현 원문은 taste_words 열에 그대로 남김.
TASTE_RULES = {
    "sweetness": [(1.5, r"단맛(?:이|은|을|도)?\s?(?:거의\s?)?(?:적|없|덜|배제|절제|약하)|달지\s?않|드라이"),
                  (4.0, r"새콤달콤|달콤|달달|단맛(?:이|은)?\s?(?:강|풍부|진하|깊|좋|많|가득|도는|일품)|꿀맛|감미로운\s?맛"),
                  (3.0, r"단맛|감미(?!료)")],
    "acidity": [(1.5, r"(?:산미|신맛)(?:이|은|는|가)?\s?(?:거의\s?)?(?:적|없|약하|낮|덜)|시지\s?않"),
                (4.0, r"새콤|시큼|상큼|산미(?:가|이)?\s?(?:강|풍부|좋|살아|도드라|뚜렷|돋보)|신맛(?:이)?\s?(?:강|풍부)"),
                (3.0, r"산미|신맛|산도")],
    "body": [(4.0, r"가볍지\s?않|묵직|무게감|진한\s?맛|맛이\s?진하|깊은\s?맛|걸쭉|되직|풀바디|중후|농후|바디감(?:이)?\s?(?:좋|풍부|강|있|묵직)"),
             (2.0, r"가볍|가벼운|라이트|묽"),
             (3.0, r"바디감|미디엄")],
    "carbonation": [(1.0, r"탄산(?:이|은|감이|감은)?\s?(?:거의\s?)?(?:없|적|약하)|무탄산"),
                    (4.5, r"탄산(?:이|감이|감)?\s?(?:강|풍부|가득|많|살아)|스파클링|발포|샴페인|기포"),
                    (3.5, r"탄산")],
    "aromatic": [(2.5, r"향이\s?(?:약|은은|적)|은은한\s?향"),
                 (4.0, r"향긋|향이\s?(?:풍부|진하|좋|강|가득|그윽)|풍부한\s?향|진한\s?향|그윽한\s?향|과일향|과실향|꽃향|아로마|부케")],
}
OTHER_TASTE = r"담백|쓴맛|씁쓸|쌉싸름|감칠맛|구수|고소|떫은맛|깔끔|청량|부드러운\s?맛|목넘김"
TASTE_RE = {a: [(v, re.compile(rx)) for v, rx in rules] for a, rules in TASTE_RULES.items()}
OTHER_RE = re.compile(OTHER_TASTE)


def extract_taste(text):
    out, words = {}, []
    text = re.sub(r"(?:매우|아주|정말|무척|꽤|굉장히|상당히)\s?", "", text)  # '탄산이 매우 풍부' -> '탄산이 풍부'
    for a, rules in TASTE_RE.items():
        t, vals = text, []
        for v, rx in rules:
            for m in rx.finditer(t):
                vals.append(v); words.append(f"{a}:{m.group(0)}")
            t = rx.sub(lambda m: " " * len(m.group(0)), t)
        out[a] = float(np.mean(vals)) if vals else np.nan
    out["taste_words"] = ";".join(words)
    out["taste_words_other"] = ";".join(dict.fromkeys(m.group(0) for m in OTHER_RE.finditer(text)))
    return out


txt = (d["제품소개"].fillna("") + " " + d["특징"].fillna(""))
tx = pd.DataFrame([extract_taste(x) for x in txt])
for a in TASTE_RULES:
    d[f"kw_{a}"] = tx[a].values
d["taste_words"] = tx.taste_words.values
d["taste_words_other"] = tx.taste_words_other.values
d["abv"] = np.where(d["알콜도수1"] < 1, d["알콜도수1"] * 100, d["알콜도수1"])  # 0.2 처럼 비율로 적힌 값 보정

trad = d[["liquor_id", "제품명", "liquor_type", "성분1", "성분2", "abv", "용량1", "kw_sweetness", "kw_acidity",
          "kw_carbonation", "kw_body", "kw_aromatic", "taste_words", "taste_words_other", "has_pairing_info", "korean_food_general", "foods",
          "pairing_text", "제품소개", "양조장", "수상내역"]].copy()
trad["foods"] = trad.foods.apply(lambda x: ";".join(x))
trad = trad.rename(columns={"제품명": "product_name", "성분1": "src_type1", "성분2": "src_type2", "용량1": "volume_ml",
                            "제품소개": "description", "양조장": "brewery", "수상내역": "awards"})

# ---- 술담화(sooldamhwa.com) 상품의 맛 수치·어울리는 안주 붙이기 (fetch_sooldamhwa.py 결과가 있을 때)
# 같은 술이면 맛 축은 술담화 수치를 우선 쓰고(쇼핑몰이 직접 매긴 값), 없을 때만 KATI 문장 추출값. 음식은 두 출처 합집합.
# KATI에 없는 술담화 상품은 새 전통주로 추가(liquor_id S<번호>). 타닌은 술담화 값이 있을 때만, 없으면 NaN.
from sooldamhwa_merge import AX, load_sd, match, sd_type  # noqa: E402

trad["source"] = "KATI 전통주정보"
trad["tannin"] = np.nan
trad["bitter"] = np.nan
trad["sd_id"] = np.nan
for a in ["sweetness", "acidity", "body", "carbonation"]:
    trad[f"txt_{a}"] = trad[f"kw_{a}"]
trad["taste_source"] = np.where(trad[[f"kw_{a}" for a in ["sweetness", "acidity", "body", "carbonation"]]].notna().any(axis=1),
                                "KATI 문장", "")
sd = load_sd()
if sd is not None:
    m = match(trad, sd)
    for i, j in m.items():
        trad.loc[i, "sd_id"] = sd.at[j, "sd_id"]
        got = False
        for a in AX:
            v = sd.at[j, a]
            if pd.notna(v):
                trad.loc[i, "tannin" if a == "tannin" else f"kw_{a}"] = v
                got = True
        trad.loc[i, "bitter"] = sd.at[j, "bitter"]
        if got:
            trad.loc[i, "taste_source"] = "술담화 수치" + ("+KATI 문장(향)" if pd.notna(trad.at[i, "kw_aromatic"]) else "")
        extra = foods_in(sd.at[j, "foods"])
        if extra:
            fs = list(dict.fromkeys([f for f in trad.at[i, "foods"].split(";") if f] + extra))
            trad.loc[i, "foods"] = ";".join(fs)
            trad.loc[i, "pairing_text"] = (trad.at[i, "pairing_text"] + " [술담화 안주] " + sd.at[j, "foods"]).strip()
            trad.loc[i, "has_pairing_info"] = 1
    new = sd[~sd.index.isin(list(m.values()))].copy()
    new["food_list"] = new.foods.apply(foods_in)
    new = new[new.food_list.str.len() > 0]
    add_rows = pd.DataFrame({
        "liquor_id": "S" + new.sd_id.astype(int).astype(str).str.zfill(4), "product_name": new.name,
        "liquor_type": new.apply(sd_type, axis=1), "src_type1": new.category, "src_type2": np.nan, "abv": new.abv,
        "volume_ml": pd.to_numeric(new.volumes.astype(str).str.extract(r"(\d+)\s*ml", expand=False), errors="coerce"),
        "kw_sweetness": new.sweetness, "kw_acidity": new.acidity, "kw_carbonation": new.carbonation, "kw_body": new.body,
        "kw_aromatic": np.nan, "taste_words": new.taste_note.fillna(""), "taste_words_other": "",
        "has_pairing_info": 1, "korean_food_general": 0, "foods": new.food_list.apply(";".join),
        "pairing_text": "[술담화 안주] " + new.foods, "description": new.taste_note, "brewery": new.maker, "awards": np.nan,
        "source": "술담화", "tannin": new.tannin, "bitter": new.bitter, "sd_id": new.sd_id, "taste_source": "술담화 수치",
        "price_sd": new.price})
    trad = pd.concat([trad, add_rows], ignore_index=True)
    print(f"술담화 상품 {len(sd)}개 중 KATI와 매칭 {len(m)}개, 새로 추가 {len(add_rows)}개(안주 정보 있는 것)")

# ---- 키햐 우리술 시음노트(향·맛·여운 문장)로 빈 맛 축만 채움: 같은 TASTE_RULES 규칙, 이미 값이 있으면 그대로 둠
from sooldamhwa_merge import load_kihya, match_kihya  # noqa: E402

kh = load_kihya()
trad["kihya_note"] = ""
if kh is not None:
    km = match_kihya(trad, kh)
    filled = {a: 0 for a in TASTE_RULES}
    for i, j in km.items():
        ex = extract_taste(kh.at[j, "note"])
        trad.loc[i, "kihya_note"] = kh.at[j, "note"]
        for a in TASTE_RULES:
            if pd.isna(trad.at[i, f"kw_{a}"]) and pd.notna(ex[a]):
                trad.loc[i, f"kw_{a}"] = ex[a]
                filled[a] += 1
        if ex["taste_words"]:
            trad.loc[i, "taste_words"] = ";".join(x for x in [trad.at[i, "taste_words"], "키햐:" + ex["taste_words"]] if x)
            trad.loc[i, "taste_source"] = ((trad.at[i, "taste_source"] + "+") if trad.at[i, "taste_source"] else "") + "키햐 시음노트"
    print(f"키햐 우리술 시음노트 {len(kh)}개 중 매칭 {len(km)}개 | 새로 채운 칸: {filled}")

# ---- 데일리샷 사용자 리뷰·시음노트 (fetch_dailyshot_reviews.py): 리뷰 한 개씩 같은 TASTE_RULES로 점수화 -> 평균.
# 빈 맛 축만 채움(술담화 수치·KATI 문장·키햐 노트가 우선). 리뷰 원문은 data에 남기지 않고 몇 개 리뷰에서 나왔는지만 기록.
DS_CSV = os.path.join(ROOT, "external", "dailyshot", "dailyshot_reviews.csv")
if os.path.exists(DS_CSV):
    ds = pd.read_csv(DS_CSV).fillna("")
    filled = {a: 0 for a in TASTE_RULES}
    pos = trad.reset_index().set_index("liquor_id")["index"]
    for _, r in ds.iterrows():
        if r.liquor_id not in pos:
            continue
        i = pos[r.liquor_id]
        texts = [x for x in str(r.reviews).split(" ||| ") if x.strip()] + ([r.tasting] if r.tasting else [])
        ex = pd.DataFrame([extract_taste(x) for x in texts]) if texts else pd.DataFrame()
        for a in TASTE_RULES:
            if pd.isna(trad.at[i, f"kw_{a}"]) and len(ex) and ex[a].notna().any():
                trad.loc[i, f"kw_{a}"] = float(ex[a].mean())
                trad.loc[i, f"ds_n_{a}"] = int(ex[a].notna().sum())
                filled[a] += 1
        if len(ex) and ex[list(TASTE_RULES)].notna().any().any():
            trad.loc[i, "taste_source"] = ((trad.at[i, "taste_source"] + "+") if trad.at[i, "taste_source"] else "") + "데일리샷 리뷰"
    print(f"데일리샷 상품 {len(ds)}개(리뷰 {int(pd.to_numeric(ds.n_reviews).sum())}개) | 새로 채운 칸: {filled}")

cats = pd.read_csv(os.path.join(OUT, "food_categories.csv")).food_category.tolist()
rows = []
for _, r in trad[trad.has_pairing_info == 1].iterrows():
    fs = set(r.foods.split(";"))
    for c in cats:
        rows.append((r.liquor_id, c, int(c in fs), len(fs)))
tpairs = pd.DataFrame(rows, columns=["liquor_id", "food_category", "label_mentioned", "n_foods_listed"])

# ---- 와인 + 전통주 통합 학습표 (공통 피처, 없는 값은 NaN)
w = pd.read_csv(os.path.join(OUT, "xwines_wines.csv"))
wp = pd.read_csv(os.path.join(OUT, "wine_food_pairs.csv"))
W = wp.merge(w, on="WineID")
W_all = pd.DataFrame({
    "liquor_id": "W" + W.WineID.astype(str), "source": "X-Wines", "liquor_type": "와인-" + W.Type,
    "abv": W.ABV, "sweetness": W.derived_sweetness, "acidity": W.acidity, "body": W.body,
    "carbonation": W.derived_carbonation, "tannin": W.derived_tannin, "aromatic": W.derived_aromatic,
    "food_category": W.food_category, "label": W.label_harmonize, "n_foods_listed": W.n_foods_listed})
T = tpairs.merge(trad, on="liquor_id")
T_all = pd.DataFrame({
    "liquor_id": T.liquor_id, "source": T.source, "liquor_type": T.liquor_type, "abv": T.abv,
    "sweetness": T.kw_sweetness, "acidity": T.kw_acidity, "body": T.kw_body, "carbonation": T.kw_carbonation,
    "tannin": T.tannin, "aromatic": T.kw_aromatic,
    "food_category": T.food_category, "label": T.label_mentioned, "n_foods_listed": T.n_foods_listed})
ALL = pd.concat([W_all, T_all], ignore_index=True)


def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8-sig")
    print(f"{name:32s} {len(df):>7,d} rows")


save(trad, "traditional_liquors.csv")
save(tpairs, "traditional_food_pairs.csv")
save(ALL, "liquor_food_pairs_all.csv")
print("맛 축별 값 있는 술 비율(전체):", {a: round(trad[f"kw_{a}"].notna().mean(), 2) for a in TASTE_RULES})
lab = trad[trad.has_pairing_info == 1]
print("맛 축별 값 있는 술 비율(음식 라벨 있는 술):", {a: round(lab[f"kw_{a}"].notna().mean(), 2) for a in TASTE_RULES}, "| 타닌", round(lab.tannin.notna().mean(), 2))
print("전통주 중 음식 정보 있는 술:", int(trad.has_pairing_info.sum()), "/", len(trad))
print(trad[trad.has_pairing_info == 1].liquor_type.value_counts().to_dict())
print("가장 많이 언급된 음식:", tpairs.groupby("food_category").label_mentioned.sum().sort_values(ascending=False).head(10).to_dict())
