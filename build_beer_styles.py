#!/usr/bin/env python3
"""④ 맥주 라벨 보강: craftbeer.com(Brewers Association) 스타일 가이드의 스타일별 음식 페어링.

입력  external/craftbeer/craftbeer_styles.csv (fetch_craftbeer.py), external/craftbeer/raw/*.html
출력  data_pairing/beer_style_liquors.csv     스타일 80종 (맛 축은 페이지에 적힌 수치·단어에서만)
      data_pairing/beer_style_food_pairs.csv  스타일 x 음식분류 (label = 그 스타일 페어링 3개에 해당 분류가 있으면 1)

주의: 개별 맥주가 아니라 '스타일' 단위 라벨이다(스타일마다 메인요리·치즈·디저트 각 1개).
맛 축 (없으면 NaN, 지어내지 않음):
  abv    = 페이지 ABV 범위 중간값
  tannin = IBU 범위 중간값 -> 스타일 80종 안 백분위 1+4·rank  (beerdic 쓴맛과 같은 방식)
  body   = 'Body' 단어: Drying 2 / Soft·Moderate 3 / Mouth-Coating 4 / Sticky 4.5, 'A to B'는 평균, Varies는 NaN
  sweetness = 'Malt' 설명 중 'sweet'가 든 문장의 수준 단어(very low 1.5 ~ very high 4.5) 평균, 수준 없으면 3, 언급 없으면 NaN
  aromatic  = 'Hop' 설명의 수준 단어 평균 (not perceived/absent 1), 없으면 NaN
  acidity, carbonation = NaN (페이지에 수치 없음; sour/tart 스타일만 acidity 4)
"""
import glob
import html as H
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CB = os.path.join(HERE, "external", "craftbeer")
DP = os.path.join(HERE, "data_pairing")

FOOD_EN = {
    "Beef": r"steak|rib-eye|prime rib|roast beef|\bbeef|meatballs",
    "Lamb": r"lamb",
    "Game Meat": r"\bgame\b|venison|duck|foie gras",
    "Pork": r"pork",
    "Poultry": r"chicken|turkey",
    "Cured Meat": r"\bham\b|sausage|bratwurst|kielbasa",
    "Shellfish": r"shellfish|shrimp|mussels|oysters|moules|seafood",
    "Rich Fish": r"salmon|tuna|trout",
    "Lean Fish": r"\bfish\b|ceviche",
    "Spicy Food": r"spicy|jerk|\bmole\b",
    "Pasta": r"spaghetti|fettuccine",
    "Tomato Dishes": r"spaghetti and meatballs|bruschetta",
    "Mushrooms": r"mushroom",
    "Vegetarian": r"salad|vegetables",
    "Appetizer": r"bruschetta|samosa|ceviche",
    "Snack": r"frites|chips|kettle corn|fried|tempura|battered",
    "Hard Cheese": r"cheddar|gouda|swiss|gruyere|emmental|manchego|asiago|colby|\bjack\b|gloucester|wensleydale|firm english|english-style cheeses|nutty cheeses|semi-hard",
    "Maturated Cheese": r"aged (?:cheddar|gouda|swiss|cheeses|semi-hard)|parmesan|mimolette|strong(?:ly flavored)? cheeses|pungent|washed-rind|smear ripened|taleggio|munster|rich cheeses|earthy farmhouse",
    "Soft Cheese": r"brie|camembert|triple creme|ricotta|mascarpone|mozzarella|havarti|creamy cheeses|soft ripened|queso fresco|feta|mild cheeses",
    "Goat Cheese": r"chèvre|chevre|goat",
    "Blue Cheese": r"blue|stilton",
    "Sweet Dessert": r"cake|cookie|pudding|brownie|chocolate|ice cream|gelato|cr[eè]me|custard|flan|biscotti|baklava|s'mores|toffee|panna cotta|\bpie\b|truffle|shortbread|mousse|tart|pastr|fritter|torte|flan|desserts",
    "Fruit Dessert": r"fruit|apple|banana|pear|peach|raspberr|lemon|lime|apricot|plum|persimmon|sorbet|pineapple|watermelon|coconut",
    "Grilled/BBQ": r"grill|barbecue|\bbbq\b|roast|smoked",
}
FOOD_RE = {k: re.compile(v, re.I) for k, v in FOOD_EN.items()}
BODY = {"drying": 2.0, "soft": 3.0, "moderate": 3.0, "mouth-coating": 4.0, "sticky": 4.5}


def lines(path):
    s = open(path, encoding="utf-8").read()
    s = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", s, flags=re.S)
    L = [H.unescape(x).strip() for x in re.sub(r"<[^>]+>", "\n", s).split("\n")]
    return [x for x in L if x]


def after(L, key):
    return L[L.index(key) + 1] if key in L and L.index(key) + 1 < len(L) else ""


def rng_mid(L, unit):
    for x in L:
        m = re.match(r"([\d.]+)\s*-\s*([\d.]+)\s*%?\s*" + unit, x)
        if m:
            return (float(m.group(1)) + float(m.group(2))) / 2
    return np.nan


def body(word):
    if not isinstance(word, str):
        return np.nan
    v = [BODY[w.strip().lower()] for w in word.split(" to ") if w.strip().lower() in BODY]
    return float(np.mean(v)) if v else np.nan


LEVEL = [("very low", 1.5), ("medium-low", 2.5), ("medium-high", 3.5), ("very high", 4.5), ("low", 2.0), ("medium", 3.0),
         ("high", 4.0)]


def levels(sentence):
    """'very low to medium-high' 같은 수준 단어 평균. 긴 표현부터 찾고 지워서 중복 방지."""
    t, v = sentence.lower(), []
    for w, x in LEVEL:
        n = len(re.findall(r"\b" + w + r"\b", t))
        v += [x] * n
        t = re.sub(r"\b" + w + r"\b", " ", t)
    return v


def sweet(malt):
    """'Malt' 설명에서 'sweet'가 들어간 문장만 본다: 수준 단어가 있으면 그 평균, 없으면 단순 언급 3. 'sweet' 언급이 없으면 NaN."""
    v, hit = [], False
    for sent in re.split(r"[.;]", malt):
        if re.search(r"sweet", sent, re.I):
            hit = True
            v += levels(sent)
    return float(np.mean(v)) if v else (3.0 if hit else np.nan)


def hop(h):
    """'Hop' 설명 중 aroma/flavor 문장만(bitterness 문장 제외): 수준 단어 평균, 'not perceived/absent'는 1로 같이 평균. 없으면 NaN."""
    v = []
    for sent in re.split(r"[.;]", h):
        if re.search(r"aroma|flavor", sent, re.I) and not re.search(r"bitterness", sent, re.I):
            v += [1.0] * len(re.findall(r"not perceived|absent|not present", sent, re.I)) + levels(sent)
    first = re.split(r"[.,;]", h)[0]
    if not v and not re.search(r"bitter", first, re.I):  # 'High, exhibiting floral...' 같은 짧은 설명
        v = levels(first)
    return float(np.mean(v)) if v else np.nan


def kind(style):
    s = style.lower()
    if re.search(r"stout|porter|schwarz|dunkel", s):
        return "맥주-둔켈/흑맥주"
    if re.search(r"wheat|weiss|weizen|wit\b|hefe", s):
        return "맥주-밀맥주"
    if re.search(r"pils", s):
        return "맥주-필스너"
    if re.search(r"lager|bock|m[aä]rzen|export|kellerbier|vienna|helles|rauch|dortmunder", s):
        return "맥주-라거"
    return "맥주-에일"


def main():
    st = pd.read_csv(os.path.join(CB, "craftbeer_styles.csv"))
    rows, pairs = [], []
    cats = pd.read_csv(os.path.join(DP, "food_categories.csv")).food_category.tolist()
    for i, r in st.iterrows():
        f = os.path.join(CB, "raw", r.style_slug + ".html")
        L = lines(f)
        items = [x for x in str(r.food_pairings).split(";") if x and x != "Varies"]
        foods = sorted({c for x in items for c, rx in FOOD_RE.items() if rx.search(x)})
        if not foods:
            continue
        lid = f"BS{len(rows) + 1:02d}"
        malt, hp = after(L, "Malt"), after(L, "Hop")
        rows.append(dict(liquor_id=lid, style=r.style, liquor_type=kind(r.style), abv=rng_mid(L, "ABV"),
                         ibu=rng_mid(L, "IBU"), srm=rng_mid(L, "SRM"), body_word=r.Body, malt_text=malt, hop_text=hp,
                         body=body(r.Body), sweetness=sweet(malt), aromatic=hop(hp),
                         acidity=4.0 if re.search(r"sour|gose|lambic|weisse|tart", r.style, re.I) else np.nan,
                         carbonation=np.nan, food_pairings=r.food_pairings, foods=";".join(foods), url=r.url))
        for c in cats:
            pairs.append((lid, c, int(c in foods)))
    df = pd.DataFrame(rows)
    df["tannin"] = 1 + 4 * df.ibu.rank(pct=True, method="average")
    df.loc[df.ibu.isna(), "tannin"] = np.nan
    p = pd.DataFrame(pairs, columns=["liquor_id", "food_category", "label"])
    df.to_csv(os.path.join(DP, "beer_style_liquors.csv"), index=False, encoding="utf-8-sig")
    p.to_csv(os.path.join(DP, "beer_style_food_pairs.csv"), index=False, encoding="utf-8-sig")
    print("스타일", len(df), "| 쌍", len(p), "| 양성 비율", round(p.label.mean(), 3))
    print("값 있는 비율:", df[["abv", "tannin", "body", "sweetness", "aromatic", "acidity"]].notna().mean().round(2).to_dict())
    print(df.liquor_type.value_counts().to_dict())
    print(p.groupby("food_category").label.sum().sort_values(ascending=False).to_dict())


if __name__ == "__main__":
    main()
