#!/usr/bin/env python3
"""키햐 044(와인) 판매 상품을 X-Wines 와인에 매칭해 실제 판매가를 붙임 -> data_pairing/catalog_wine_real.csv

매칭(영문 이름, 지어내지 않기 위해 보수적으로):
- 키햐 name_en 과 X-Wines WineryName·WineName 을 소문자·악센트 제거·단어 단위로 정규화
- 와이너리 단어 전부(관사 제외, Estate·Vineyards 같은 일반어도 포함) + 와인 이름 단어 전부가 키햐 영문명 안에 있어야 후보
- 후보 중 (와이너리+와인 이름) 단어 수가 가장 많은 것이 하나뿐일 때만 채택, 도수 둘 다 있으면 ±1.5% 안
가격: 키햐 판매가(없으면 정가), 묶음/선물세트는 build_catalog 규칙과 같게(세트 제외, N병이면 병당).
"""
import os
import re
import sys
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from build_catalog import load_kihya_prices  # noqa: E402

DP = os.path.join(ROOT, "data_pairing")
ARTICLE = {"the", "de", "di", "del", "la", "le", "les", "du", "des", "y", "e", "and", "d", "l"}
STOP = {"the", "de", "di", "del", "la", "le", "les", "du", "des", "y", "e", "and", "wine", "wines", "winery", "vineyards",
        "vineyard", "estate", "estates", "cellars", "domaine", "chateau", "bodega", "bodegas", "tenuta", "cantina", "weingut"}


def toks(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return [w for w in re.findall(r"[a-z0-9]+", s) if not re.fullmatch(r"(19|20)\d\d|\d+ml|\d+", w)]


def main():
    k = load_kihya_prices("044")
    if k is None:
        raise SystemExit("external/kihya/kihya_044.csv 없음 (fetch_kihya.py 044 먼저)")
    x = pd.read_csv(os.path.join(DP, "xwines_wines.csv"))
    x["wt"] = x.WineryName.map(lambda s: [w for w in toks(s) if w not in STOP])          # 색인용 핵심 단어
    x["wt_full"] = x.WineryName.map(lambda s: [w for w in toks(s) if w not in ARTICLE])   # 매칭 조건: 관사 빼고 전부(Estate·Vineyards 등도)
    x["nt"] = x.WineName.map(toks)
    by_first = defaultdict(list)  # 와이너리 핵심 단어 -> X-Wines 행
    for i, wt in zip(x.index, x.wt):
        if wt:
            by_first[wt[0]].append(i)

    rows, amb = [], 0
    for r in k.itertuples():
        T = set(toks(r.name_en))
        if not T:
            continue
        cand = []
        for w in T & set(by_first):
            for i in by_first[w]:
                wt, nt = x.at[i, "wt_full"], x.at[i, "nt"]
                if nt and set(wt) <= T and set(nt) <= T:
                    a = x.at[i, "ABV"]
                    if pd.isna(r.abv) or pd.isna(a) or abs(a - r.abv) <= 1.5:
                        cand.append((len(set(wt)) + len(set(nt)), i))
        if not cand:
            continue
        best = max(c[0] for c in cand)
        top = {i for s, i in cand if s == best}
        if len(top) != 1:
            amb += 1
            continue
        w = x.loc[top.pop()]
        name = re.sub(r"\[[^\]]*\]|\([^)]*\)", "", r.name)
        name = re.sub(r"\s*\d+(?:\.\d+)?\s*(?:ml|mL|L)\b.*$", "", name).strip()
        rows.append(dict(liquor_id=f"W{w.WineID}", name=name, group="와인", liquor_type=f"와인-{w.Type}", source="X-Wines",
                         abv=w.ABV if pd.notna(w.ABV) else r.abv, volume_ml=r.volume_ml if pd.notna(r.volume_ml) else np.nan,
                         sweetness=w.derived_sweetness, acidity=w.acidity, body=w.body, carbonation=w.derived_carbonation,
                         tannin=w.derived_tannin, aromatic=w.derived_aromatic, price=round(r.price_bottle), price_source="키햐",
                         price_url=r.url, brewery=w.WineryName, taste_words=r.taste, listed_foods=w.harmonize_foods,
                         name_en=r.name_en, xwines_name=f"{w.WineryName} {w.WineName}"))
    out = pd.DataFrame(rows).drop_duplicates("liquor_id")
    out.to_csv(os.path.join(DP, "catalog_wine_real.csv"), index=False, encoding="utf-8-sig")
    print("키햐 와인 상품", len(k), "| X-Wines 매칭", len(out), "| 후보 여러 개라 버림", amb)
    print(out[["name_en", "xwines_name", "liquor_type", "price"]].head(25).to_string())


if __name__ == "__main__":
    main()
