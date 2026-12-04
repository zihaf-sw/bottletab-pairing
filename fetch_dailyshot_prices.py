#!/usr/bin/env python3
"""데일리샷에서 맥주(beerdic)·와인 이름으로 상품을 찾아 실제 판매가를 모음 (가격 매핑용).

fetch_dailyshot_reviews.py 와 같은 방식·캐시(external/dailyshot/raw_reviews), 요청 간 1초, robots.txt 허용 경로(/m/)만.
사용: python3 fetch_dailyshot_prices.py beer   -> external/dailyshot/dailyshot_beer_prices.csv
매칭: 정규화 이름이 같거나 한쪽이 다른 쪽을 포함(4글자+). 상품 '종류' 칸이 있는 술 상품만.
"""
import os
import re
import sys
import urllib.parse

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from fetch_dailyshot_reviews import find_item, get, next_data, price_of  # noqa: E402
from sooldamhwa_merge import norm  # noqa: E402


def search(lid, name, key):
    s = get("https://dailyshot.co/m/search/result?q=" + urllib.parse.quote(str(name)), f"search_{lid}.html")
    ids = list(dict.fromkeys(re.findall(r"/m/item/(\d+)", s)))[:5]
    for i in ids:
        h = get(f"https://dailyshot.co/m/item/{i}/reviews", f"item_{i}_reviews.html")
        it = find_item(next_data(h)) if h else None
        if not it:
            continue
        k2 = norm(it.get("name"))
        if not (k2 == key or (len(key) >= 4 and (key in k2 or k2 in key))):
            continue
        info = {x.get("label"): x.get("value") for x in it.get("information", [])}
        if not info.get("종류"):
            continue
        return dict(ds_item_id=i, ds_name=it.get("name"), ds_category=it.get("category_name"), ds_kind=info.get("종류"),
                    ds_abv=info.get("도수"), ds_volume=info.get("용량"), ds_price=price_of(h), ds_url=f"https://dailyshot.co/m/item/{i}")
    return None


def main():
    what = sys.argv[1]
    if what == "beer":
        b = pd.read_csv(os.path.join(ROOT, "data_pairing", "beer_liquors.csv"))
        todo = [(r.liquor_id, r.name) for r in b.itertuples()]
    else:
        raise SystemExit("beer 만 지원")
    rows = []
    for n, (lid, name) in enumerate(todo, 1):
        key = norm(name)
        if len(key) < 2:
            continue
        r = search(lid, name, key)
        if r:
            rows.append(dict(liquor_id=lid, product_name=name, **r))
        if n % 25 == 0:
            print(n, len(todo), "찾음", len(rows), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "external", "dailyshot", f"dailyshot_{what}_prices.csv"), index=False, encoding="utf-8-sig")
    print("찾은 상품", len(out), "/", len(todo), "| 가격 있음", int(out.ds_price.notna().sum()) if len(out) else 0)


if __name__ == "__main__":
    main()
