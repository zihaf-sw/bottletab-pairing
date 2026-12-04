#!/usr/bin/env python3
"""맥주: beerdic(블로그 맛 키워드·안주 언급) + 키햐(가격·도수·용량·맛 노트) 연결.

출력 data_pairing/
  beer_liquors.csv     맥주 129종 맛 특성(1~5) + 키햐 정보(겹치는 것만)
  beer_food_pairs.csv  맥주 x 음식분류 라벨 (그 맥주 안주 언급 중 25% 이상을 차지한 음식 분류면 1)
맛 특성(1~5): beerdic 비율을 129종 안 백분위로 바꿈 (1 + 4 x 백분위)
  sweetness=단맛, tannin(쓴맛 자리)=쓴맛, aromatic=과일맛·향+꽃향+향긋, carbonation=탄산 많음/(많음+적음)
  acidity: beerdic '신맛'은 '신선' 같은 단어까지 센 것으로 보여 쓰지 않음(빈칸; 버드와이저 59%, 브루클린 브라운에일 78% 등 라거·브라운에일이 최상위)
  body: 텁텁함 비율 - 맹맹함 비율 (beerdic 입안 느낌 리뷰)
도수·종류: 키햐 > 데일리샷(fetch_dailyshot_prices.py beer, 우리 이름이 상품명 안에 통째로 있고 한 상품이 한 맥주에만 붙은 것)
"""
import os, re
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DP = os.path.join(ROOT, "data_pairing")
b = pd.read_csv(os.path.join(DP, "beerdic_beers.csv"))
k = pd.read_csv(os.path.join(ROOT, "external", "kihya", "kihya_046.csv"))
k = k[k.kind.fillna("").str.startswith("맥주") & ~k.kind.fillna("").str.contains("세트")].copy()

pr = lambda s: (s.rank(pct=True, method="average") * 4 + 1).round(2)
b["sweetness"] = pr(b["pct_단맛"])
b["tannin"] = pr(b["pct_쓴맛"])
b["aromatic"] = pr(b["pct_과일맛_향"].fillna(0) + b["pct_꽃향"].fillna(0) + b["pct_향긋"].fillna(0))
cr = b.carb_many / (b.carb_many + b.carb_few)
b["carbonation"] = pr(cr)
b["acidity"] = np.nan
# body: beerdic 입안 느낌 리뷰 비율. 텁텁함(무겁고 걸쭉) - 맹맹함(묽음)을 129종 안 백분위로 (둘 다 0이면 중간값 근처)
b["body"] = pr(b["pct_텁텁함"].fillna(0) - b["pct_맹맹함"].fillna(0))

# beerdic 이름 -> 키햐 상품 (이름이 같은 제품만. 다른 제품으로 잘못 붙는 짝은 제외)
MATCH = {"산미구엘 맥주": "산미구엘 페일필젠", "밀러 제뉴인 드래프트": "밀러 제뉴인 드래프트", "롱보드아일랜드": "롱보드 아일랜드 라거",
         "바이엔슈테판크리스탈": "바이엔슈테판 크리스탈", "바이엔슈테판헤페바이스": "바이엔슈테판 헤페바이스", "바이엔슈테판비투스": "바이엔슈테판 비투스",
         "버드와이저": "버드와이저", "사이공 맥주": "사이공스페셜", "산미구엘라이트": "산미구엘 라이트", "삿포로프리미엄": "삿포로 프리미엄",
         "에스트렐라 맥주": "에스트렐라 담", "칭따오 맥주": "칭따오 라거", "그롤쉬 프리미엄 라거": "그롤쉬 프리미엄 라거",
         "레페브라운 에일": "레페 브라운", "호가든 오리지날": "호가든 330ml", "스텔라 아르투아 맥주": "스텔라 아르투아",
         "기린이치방 맥주": "기린 이치방", "코젤 다크": "코젤 다크", "에델바이스 스노우 후레쉬": "에델바이스", "에딩거 바이스비어": "에딩거 바이스비어",
         "기네스 드래프트": "기네스 드래프트", "대만망고맥주": "대만 망고 맥주", "가펠쾰쉬": "가펠 쾰쉬", "그레이트 화이트 맥주": "그레이트 화이트",
         "레페브론드": "레페 브론드"}  # 듀벨(Duvel)은 키햐에 베스트말러 두벨(Dubbel)만 있어 제외


def unit_info(r):
    """'330ml 24병 (1박스)' / '500ml * 6' -> 병 용량, 병 수, 병당 가격."""
    vol = re.search(r"(\d+)\s*ml", str(r.volume) + " " + str(r["name"]))
    cnt = re.search(r"(\d+)\s*(병|캔)", str(r["name"])) or re.search(r"\*\s*(\d+)", str(r.volume))
    price = float(re.sub(r"[^\d]", "", str(r.price_sale)) or "nan")
    n = int(cnt.group(1)) if cnt else 1
    return pd.Series(dict(kihya_volume_ml=float(vol.group(1)) if vol else np.nan, kihya_pack=n,
                          kihya_price_per_bottle=round(price / n) if price == price else np.nan,
                          kihya_abv=float(re.search(r"[\d.]+", str(r.abv)).group(0)) if re.search(r"[\d.]+", str(r.abv)) else np.nan))


k = pd.concat([k, k.apply(unit_info, axis=1)], axis=1)
rows = []
for _, r in b.iterrows():
    q = MATCH.get(r["name"])
    m = k[k["name"].str.replace(" ", "").str.contains(re.escape(q.replace(" ", "")))] if q else k.iloc[0:0]
    m = m.sort_values("kihya_pack")  # 같은 맥주 여러 묶음이면 가장 작은 묶음
    rows.append(m.iloc[0][["kihya_id", "name", "kind", "kihya_volume_ml", "kihya_pack", "kihya_price_per_bottle", "kihya_abv",
                           "aroma", "taste", "finish", "url"]].add_prefix("k_").to_dict() if len(m) else {})
kk = pd.DataFrame(rows)
beer = pd.concat([b.reset_index(drop=True), kk], axis=1)
beer.insert(0, "liquor_id", ["B" + str(x).replace(",", "_") for x in beer.beerdic_id])
beer["liquor_type"] = "맥주-" + beer.k_kind.fillna("맥주").str.replace("맥주-", "", regex=False).replace({"맥주": "기타"})
beer["abv"] = beer.k_kihya_abv
DS_KIND = {"라거": "라거", "라거 맥주": "라거", "밀맥주": "밀맥주", "바이젠": "바이젠", "필스너": "필스너", "블론드 에일": "에일",
           "벨지안 스트롱 에일": "에일", "트리펠": "에일", "에일": "에일", "스타우트": "둔켈/흑맥주", "흑맥주": "둔켈/흑맥주", "프룻 비어": "기타"}
dsp = os.path.join(ROOT, "external", "dailyshot", "dailyshot_beer_prices.csv")
if os.path.exists(dsp):
    from sooldamhwa_merge import norm
    d = pd.read_csv(dsp)
    d = d[~d.ds_item_id.duplicated(keep=False) & ~d.ds_kind.astype(str).str.contains("와인")]
    d = d[[norm(a) in norm(c) for a, c in zip(d.product_name, d.ds_name)]].set_index("liquor_id")
    d_abv = pd.to_numeric(d.ds_abv.astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")
    beer["abv"] = beer.abv.fillna(beer.liquor_id.map(d_abv))
    kind = beer.liquor_id.map(d.ds_kind.map(DS_KIND))
    beer["liquor_type"] = np.where((beer.liquor_type == "맥주-기타") & kind.notna(), "맥주-" + kind.fillna(""), beer.liquor_type)
beer.to_csv(os.path.join(DP, "beer_liquors.csv"), index=False, encoding="utf-8-sig")

# 안주 언급 -> 음식 분류. 오징어·감자튀김은 Snack으로 합산.
# 라벨(예전): 그 맥주에서 가장 많이 언급된 음식 분류 상위 2개 = 1 (맥주끼리 비교하던 예전 기준은 AUC 0.55로 거의 무작위였음)
# 언급이 10번 미만인 맥주는 비율이 불안정해 학습에서 뺌
FOOD = {"food_치킨": "Poultry", "food_피자": "Tomato Dishes", "food_치즈": "Hard Cheese", "food_샐러드": "Vegetarian",
        "food_오징어_쥐포": "Snack", "food_감자튀김": "Snack", "food_스테이크": "Beef", "food_소세지": "Cured Meat"}
cnt = beer[list(FOOD)].fillna(0)
cnt.columns = [FOOD[c] for c in cnt.columns]
cnt = cnt.T.groupby(level=0).sum().T
share = cnt.div(cnt.sum(axis=1).replace(0, np.nan), axis=0)
# 라벨 기준 변경(beer_label_compare.py): 상위 2개 고정 -> 그 맥주 안주 언급의 25% 이상인 음식 분류 = 1
# (상위 2개는 치즈·고기에 정답이 몰려 메뉴 Hit@3가 무작위 수준. 25%: AUC 0.800->0.835, 메뉴 Hit@3 무작위 대비 -0.004 -> +0.089)
lab = share.ge(0.25).astype(int)
lab["liquor_id"] = beer.liquor_id
lab = lab[cnt.sum(axis=1) >= 10]
pairs = lab.melt(id_vars="liquor_id", var_name="food_category", value_name="label")
pairs.to_csv(os.path.join(DP, "beer_food_pairs.csv"), index=False, encoding="utf-8-sig")
print("맥주", len(beer), "종 | 키햐 연결", beer.k_kihya_id.notna().sum(), "종 | 학습 쌍", len(pairs), "| 어울림 비율", round(pairs.label.mean(), 3))
print(beer[beer.k_kihya_id.notna()][["name", "k_name", "liquor_type", "abv", "k_kihya_volume_ml", "k_kihya_price_per_bottle"]].to_string())
