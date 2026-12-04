#!/usr/bin/env python3
"""손님 화면용 '실제 판매 가격' 카탈로그 (시뮬레이션 재고·품질과 무관).

술마다 실제 쇼핑몰에 올라온 판매가를 붙이고, 가격을 찾은 술만 카탈로그에 넣는다. 값은 출처·URL과 함께 저장하며 지어내지 않음.
- 전통주: 술담화(sooldamhwa) 판매가 > 키햐 048(우리술) 판매가 > 데일리샷 판매가 (먼저 찾은 것)
- 맥주:   키햐 046 판매가(묶음이면 병당) > 데일리샷 판매가
- 와인:   키햐 044 판매가 (X-Wines 영문 이름과 매칭) > 데일리샷 판매가
묶음 상품은 '용량 * N' 또는 이름의 'N병/N캔/N개입'으로 나눠 병당 가격으로 바꿈. 구성이 섞인 선물세트는 제외.
출력 data_pairing/catalog_real.csv
"""
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from sooldamhwa_merge import load_sd, match, match_kihya, norm  # noqa: E402

DP = os.path.join(ROOT, "data_pairing")
EXT = os.path.join(ROOT, "external")


def won(s):
    m = re.sub(r"[^\d]", "", str(s))
    return float(m) if m else np.nan


def pack_of(name, volume):
    m = re.search(r"\*\s*(\d+)", str(volume))
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)\s*(?:병|캔|개입|입|팩)\b", str(name))
    return int(m.group(1)) if m else 1


def vol_of(volume):
    v = str(volume)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(ml|mL|ML|L|l)\b", v)
    if not m:
        return np.nan
    x = float(m.group(1))
    return x * 1000 if m.group(2).lower() == "l" else x


def load_kihya_prices(code):
    """키햐 목록 전체(시음노트 없어도) -> 병당 판매가. 섞인 선물세트는 제외."""
    p = os.path.join(EXT, "kihya", f"kihya_{code}.csv")
    if not os.path.exists(p):
        return None
    k = pd.read_csv(p, dtype=str).fillna("")
    k = k[~k.name.str.contains("세트|&|\+|골라담기|택1|랜덤")].copy()
    k["pack"] = [pack_of(n, v) for n, v in zip(k.name, k.volume)]
    k["price_bottle"] = k.price_sale.map(won).fillna(k.price_list.map(won)) / k.pack
    k["volume_ml"] = k.volume.map(vol_of)
    from_name = pd.to_numeric(k.name.str.extract(r"(\d+(?:\.\d+)?)\s?(?:도|%)", expand=False), errors="coerce")
    from_field = pd.to_numeric(k.abv.str.extract(r"(\d+(?:\.\d+)?)\s?%", expand=False), errors="coerce")
    k["abv"] = from_name.fillna(from_field).where(lambda x: x <= 70)
    k["key"] = k.name.map(norm)
    return k[k.price_bottle.notna()].reset_index(drop=True)


def ds_prices():
    d = pd.read_csv(os.path.join(EXT, "dailyshot", "dailyshot_reviews.csv"))
    d = d[d.ds_price.notna()].copy()
    d["volume_ml"] = d.ds_volume.map(vol_of)
    return d.set_index("liquor_id")


def trad_catalog():
    t = pd.read_csv(os.path.join(DP, "traditional_liquors.csv"))
    price = pd.DataFrame(index=t.index, columns=["price", "price_source", "price_url", "shop_volume_ml"], dtype=object)

    # 1) 술담화: 새로 추가된 S행은 price_sd, KATI행은 이름 매칭으로
    sd = load_sd()
    m = match(t, sd)
    for i, j in m.items():
        if pd.notna(sd.at[j, "price"]) and float(sd.at[j, "price"]) > 0:
            n = pack_of(sd.at[j, "name"], "")
            price.loc[i] = [float(sd.at[j, "price"]) / n, "술담화", sd.at[j, "url"], vol_of(sd.at[j, "volumes"])]
    sraw = pd.read_csv(os.path.join(EXT, "sooldamhwa", "sooldamhwa_products.csv")).set_index("sd_id")
    for i in t.index[(t.price_sd > 0) & price.price.isna()]:
        sid = t.at[i, "sd_id"]
        url = sraw.at[sid, "url"] if sid in sraw.index else ""
        vol = vol_of(sraw.at[sid, "volumes"]) if sid in sraw.index else np.nan
        price.loc[i] = [float(t.at[i, "price_sd"]) / pack_of(t.at[i, "product_name"], ""), "술담화", url, vol]

    # 2) 키햐 048
    k = load_kihya_prices("048")
    rest = t[price.price.isna()]
    for i, j in match_kihya(rest, k).items():
        price.loc[i] = [k.at[j, "price_bottle"], "키햐", k.at[j, "url"], k.at[j, "volume_ml"]]

    # 3) 데일리샷
    # 리뷰용 매칭은 느슨해서(이름 포함관계) 가격에는 더 엄격히: 종류가 적힌 술 상품, 도수 ±2, 한 상품이 여러 술에 붙으면 이름 완전일치만
    d = ds_prices()
    d["ds_abv_n"] = pd.to_numeric(d.ds_abv.astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")
    dup = d.ds_item_id.duplicated(keep=False)
    for i in t.index[price.price.isna() & t.liquor_id.isin(d.index)]:
        r = d.loc[t.at[i, "liquor_id"]]
        a = t.at[i, "abv"]
        if pd.isna(r.ds_kind) or pd.isna(r.ds_abv_n) or (pd.notna(a) and abs(a - r.ds_abv_n) > 2):
            continue
        if dup.loc[t.at[i, "liquor_id"]] and norm(r.ds_name) != norm(t.at[i, "product_name"]):
            continue
        price.loc[i] = [float(r.ds_price), "데일리샷", r.ds_url, r.volume_ml]

    t = pd.concat([t, price], axis=1)
    # 가격은 쇼핑몰 판매 용량 기준이므로 용량도 쇼핑몰 값 우선(없으면 KATI 용량)
    t["volume_ml"] = pd.to_numeric(t.shop_volume_ml, errors="coerce").fillna(t.volume_ml)
    c = t[t.price.notna()]
    return pd.DataFrame(dict(
        liquor_id=c.liquor_id, name=c.product_name, group=np.where(c.liquor_type.str.contains("막걸리"), "막걸리", "전통주"),
        liquor_type=c.liquor_type, source=c.source, abv=c.abv, volume_ml=c.volume_ml,
        sweetness=c.kw_sweetness, acidity=c.kw_acidity, body=c.kw_body, carbonation=c.kw_carbonation,
        tannin=c.tannin, aromatic=c.kw_aromatic, price=c.price.astype(float).round(), price_source=c.price_source,
        price_url=c.price_url, brewery=c.brewery, taste_words=c.taste_words, listed_foods=c.foods))


def beer_catalog():
    b = pd.read_csv(os.path.join(DP, "beer_liquors.csv")).drop_duplicates("liquor_id")
    b["name_shop"] = [re.sub(r"\s*\d+(?:\.\d+)?\s*(?:ml|mL|L)\b.*$", "", str(n).split(" (")[0]) if isinstance(n, str) else np.nan for n in b.k_name]
    b["price"], b["price_source"], b["price_url"], b["volume_ml"] = b.k_kihya_price_per_bottle, "키햐", b.k_url, b.k_kihya_volume_ml
    b.loc[b.price.isna(), "price_source"] = np.nan
    # 데일리샷: 우리 이름이 상품명 안에 통째로 있어야(브랜드만 같은 다른 맥주 제외), 와인 등 다른 종류 제외, 한 상품이 여러 맥주에 붙으면 버림
    p = os.path.join(EXT, "dailyshot", "dailyshot_beer_prices.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        d = d[~d.ds_item_id.duplicated(keep=False) & ~d.ds_kind.astype(str).str.contains("와인")]
        d = d[[norm(a) in norm(c) for a, c in zip(d.product_name, d.ds_name)]]
        for r in d.itertuples():
            i = b.index[b.liquor_id == r.liquor_id][0]
            if pd.notna(b.at[i, "price"]):
                continue
            box = re.search(r"\((\d+)\s*(?:캔|병)\)", str(r.ds_name))
            n = pack_of(r.ds_name, r.ds_volume) if not box else int(box.group(1))
            vol = vol_of(r.ds_volume)
            vol = vol if vol == vol else vol_of(r.ds_name)
            b.loc[i, ["price", "price_source", "price_url", "volume_ml"]] = [round(r.ds_price / n), "데일리샷", r.ds_url, vol]
            if pd.isna(b.at[i, "abv"]):
                a = re.search(r"[\d.]+", str(r.ds_abv))
                b.loc[i, "abv"] = float(a.group(0)) if a and r.ds_abv == r.ds_abv else np.nan
            b.loc[i, "name_shop"] = re.sub(r"\[[^\]]*\]|\s*\d+(?:\.\d+)?\s*(?:ml|mL|L)\b.*$|\s*캔$|\s*병$", "", str(r.ds_name)).strip()
    c = b[b.price.notna()]
    return pd.DataFrame(dict(
        liquor_id=c.liquor_id, name=c.name_shop, group="맥주", liquor_type=c.liquor_type, source="beerdic 맥주", abv=c.abv,
        volume_ml=c.volume_ml, sweetness=c.sweetness, acidity=c.acidity, body=c.body, carbonation=c.carbonation, tannin=c.tannin,
        aromatic=c.aromatic, price=c.price.astype(float).round(), price_source=c.price_source, price_url=c.price_url, brewery="",
        taste_words=c.k_taste, listed_foods=""))


def main():
    parts = [trad_catalog(), beer_catalog()]
    wine_path = os.path.join(DP, "catalog_wine_real.csv")  # build_wine_prices.py 결과(있으면)
    if os.path.exists(wine_path):
        parts.append(pd.read_csv(wine_path))
    cat = pd.concat(parts, ignore_index=True)
    cat["name"] = cat.name.astype(str).str.replace(r"\[[^\]]*\]", "", regex=True).str.replace(r"\s*(?:\d+\s*)?(?:병|캔)$", "", regex=True).str.strip()
    # 술담화 원본 상품명이 '사용 가능'(페이지 제목 자체가 그럼)처럼 술 이름이 아닌 것 제외
    cat = cat[~cat.name.isin(["사용 가능"])]
    # KATI에 같은 술이 두 번 있어 같은 판매 페이지가 두 번 붙은 경우 하나만
    cat = cat.drop_duplicates("price_url").reset_index(drop=True)
    cat.to_csv(os.path.join(DP, "catalog_real.csv"), index=False, encoding="utf-8-sig")
    print("카탈로그", len(cat), "종")
    print(cat.groupby(["group", "price_source"]).size().to_string())
    print("용량 빈칸", int(cat.volume_ml.isna().sum()), "| 도수 빈칸", int(cat.abv.isna().sum()))
    print(cat.groupby("group").price.describe()[["min", "50%", "max"]].to_string())


if __name__ == "__main__":
    main()
