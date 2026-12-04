"""술담화 상품(fetch_sooldamhwa.py 결과)을 KATI 전통주표에 붙이는 함수들.

- 맛 수치: 술담화 상품 JSON의 sool 값(0~5, -1=없음). 우리 축은 1~5라 0(탄산 없음/타닌 없음)은 1로 올림.
  sweet->sweetness, acidity->acidity, body->body, carbonic->carbonation, tannin->tannin, bitter는 별도 열로만 보관.
  aromatic(향)은 술담화에 수치가 없어 KATI 문장 추출값을 그대로 씀.
- 매칭: 이름 정규화(괄호·용량·도수·공백 제거) 후 완전일치 -> 한쪽이 다른 쪽을 포함(4글자 이상)하고 양조장 이름도 겹칠 때.
- 음식: 술담화 상품에 걸린 '어울리는 안주' 목록(foods)을 같은 FOOD_KW 정규식으로 음식 분류에 매핑.
"""
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SD_CSV = os.path.join(HERE, "external", "sooldamhwa", "sooldamhwa_products.csv")
AX = {"sweetness": "sd_sweet", "acidity": "sd_acidity", "body": "sd_body", "carbonation": "sd_carbonic", "tannin": "sd_tannin"}
SD_TYPE = {"탁주": "막걸리·탁주", "살균탁주": "막걸리·탁주", "약주": "약주·청주", "살균약주": "약주·청주", "청주": "약주·청주",
           "증류식소주": "증류주", "일반증류주": "증류주", "과실주": "과실주·한국와인", "리큐르": "리큐르", "기타주류": "기타"}


def norm(s):
    if not isinstance(s, str):
        return ""
    s = re.sub(r"[\[\(（【][^\]\)）】]*[\]\)）】]", "", s)          # 괄호 안 (용량·세트 표기)
    s = re.sub(r"\d+(?:\.\d+)?\s?(?:ml|mL|ML|l|L|도|%|병|입|개|종)", "", s)
    s = re.sub(r"선물\s?세트|세트|기획", "", s)
    return re.sub(r"[^0-9A-Za-z가-힣]", "", s).lower()


def load_sd():
    if not os.path.exists(SD_CSV):
        return None
    sd = pd.read_csv(SD_CSV)
    sd = sd[sd.category.notna() & ~sd.category.astype(str).str.contains("맥주")].copy()
    sd["abv"] = pd.to_numeric(sd.abv, errors="coerce")
    for a, c in AX.items():
        sd[a] = pd.to_numeric(sd[c], errors="coerce").clip(lower=1)
    sd["bitter"] = pd.to_numeric(sd["sd_bitter"], errors="coerce")
    sd["key"] = sd.name.map(norm)
    return sd


def match(trad, sd):
    """trad.liquor_id -> sd 행 index. 한 술담화 상품은 한 KATI 술에만."""
    tk = trad.product_name.map(norm)
    by_key = {}
    for i, k in tk.items():
        by_key.setdefault(k, []).append(i)
    out, used = {}, set()

    def abv_ok(i, r):  # 같은 이름의 다른 도수 제품(겨울소주 25% vs 45 등)은 다른 술
        a, b = trad.at[i, "abv"], r.abv
        return pd.isna(a) or pd.isna(b) or abs(a - b) <= 2

    for j, r in sd.iterrows():
        if r.key and r.key in by_key and len(by_key[r.key]) == 1:
            i = by_key[r.key][0]
            if i not in out and abv_ok(i, r):
                out[i] = j; used.add(j)
    brew = trad.brewery.fillna("").map(norm)
    for j, r in sd.iterrows():
        if j in used or len(r.key) < 4:
            continue
        mk = norm(r.get("maker"))
        cand = [i for i, k in tk.items() if i not in out and len(k) >= 4 and (k in r.key or r.key in k)
                and mk and brew[i] and (mk[:3] in brew[i] or brew[i][:3] in mk) and abv_ok(i, r)]
        if len(cand) == 1:
            out[cand[0]] = j; used.add(j)
    return out


def sd_type(r):
    t = SD_TYPE.get(r.category, "기타")
    if t == "막걸리·탁주":  # KATI는 고도/저도로 나뉨: 술담화엔 구분이 없어 도수 8% 이상을 고도로 둠
        t += "(고도)" if (r.abv or 0) >= 8 else "(저도)"
    return t


# ---- 키햐(m.kihya.com) 우리술 시음노트 (fetch_kihya.py 048) ----
KIHYA_CSV = os.path.join(HERE, "external", "kihya", "kihya_048.csv")


def load_kihya():
    if not os.path.exists(KIHYA_CSV):
        return None
    k = pd.read_csv(KIHYA_CSV, dtype=str).fillna("")
    k = k[(k.aroma + k.taste + k.finish).str.strip() != ""].copy()
    # 도수: 상품명의 'N도'/'N%'를 먼저, 없으면 도수 칸. 70 넘는 값(용량을 잘못 읽은 것)은 버림
    from_name = pd.to_numeric(k.name.str.extract(r"(\d+(?:\.\d+)?)\s?(?:도|%)", expand=False), errors="coerce")
    from_field = pd.to_numeric(k.abv.str.extract(r"(\d+(?:\.\d+)?)\s?%", expand=False), errors="coerce")
    k["abv"] = from_name.fillna(from_field).where(lambda x: x <= 70)
    k["key"] = k.name.map(norm)
    k["note"] = ("향: " + k.aroma + " / 맛: " + k.taste + " / 여운: " + k.finish)
    return k


def match_kihya(trad, k):
    """trad index -> 키햐 행 index. 이름 정규화 완전일치(유일) 또는 4글자 이상 포함관계가 유일할 때, 도수 ±2% 안."""
    tk = trad.product_name.map(norm)
    out = {}
    for j, r in k.iterrows():
        if len(r.key) < 2:
            continue
        cand = [i for i, key in tk.items() if key == r.key]
        if len(cand) != 1:
            cand = [i for i, key in tk.items() if len(key) >= 4 and len(r.key) >= 4 and (key in r.key or r.key in key)]
        cand = [i for i in cand if i not in out and (pd.isna(trad.at[i, "abv"]) or pd.isna(r.abv) or abs(trad.at[i, "abv"] - r.abv) <= 2)]
        if len(cand) == 1:
            out[cand[0]] = j
    return out
