#!/usr/bin/env python3
"""데일리샷(dailyshot.co)에서 우리 전통주 표의 술마다 상품을 찾아 사용자 리뷰·시음노트 원문을 모음.

robots.txt: /m/ 허용 (Disallow는 /dashboard/ /admin/ /ios/ /accounts/ 뿐). 요청 간 1초.
대상: data_pairing/traditional_liquors.csv 중 음식 라벨이 있는 술 (학습에 쓰이는 술)
1) /m/search/result?q=<이름> 에서 상품 후보 5개 -> 상품 페이지 이름을 정규화해 우리 이름과 같거나 포함(4글자+)이면 채택
2) /m/item/<id>/reviews 의 리뷰 본문(첫 페이지 약 10개) + 베스트 리뷰 + 시음노트(향/맛/여운) + 종류·도수
출력 external/dailyshot/dailyshot_reviews.csv (liquor_id, ds_item_id, ds_name, ds_category, abv, tasting, reviews(구분자 ' ||| '), n_reviews)
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from sooldamhwa_merge import norm  # noqa: E402

RAW = os.path.join(ROOT, "external", "dailyshot", "raw_reviews")
os.makedirs(RAW, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (student research script; 1 req/s)"}


def get(url, cache):
    p = os.path.join(RAW, cache)
    if os.path.exists(p):
        return open(p, encoding="utf-8").read()
    time.sleep(1)
    try:
        t = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read().decode("utf-8", "ignore")
    except (urllib.error.URLError, OSError):  # 시간 초과 포함
        return ""
    open(p, "w", encoding="utf-8").write(t)
    return t


def next_data(html):
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    return json.loads(m.group(1)) if m else {}


def find_item(d):
    """NEXT_DATA 안에서 상품 dict(name + information) 찾기."""
    stack = [d]
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            if "information" in o and "name" in o and "tasting_notes" in o:
                return o
            stack.extend(o.values())
        elif isinstance(o, list):
            stack.extend(o)
    return None


def ld_product(d):
    """NEXT_DATA(dehydratedState) 안의 schema.org Product dict (리뷰 본문·가격이 여기 있음)."""
    stack = [d]
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            if o.get("@type") == "Product":
                return o
            stack.extend(o.values())
        elif isinstance(o, list):
            stack.extend(o)
    return {}


def price_of(html):
    """schema.org Product offers.price (데일리샷 판매가, 원)."""
    off = ld_product(next_data(html)).get("offers") or {}
    return off.get("price") if isinstance(off, dict) else None


def reviews_of(html):
    p = ld_product(next_data(html))
    texts = [r.get("reviewBody", "") for r in p.get("review", []) if isinstance(r, dict)]
    for m in re.finditer(r'"best_review":\s*\{[^{}]*?"text":\s*"((?:[^"\\]|\\.)*)"', html):
        texts.append(json.loads('"' + m.group(1) + '"'))
    return [t.strip() for t in dict.fromkeys(texts) if t and t.strip()]


def main():
    t = pd.read_csv(os.path.join(ROOT, "data_pairing", "traditional_liquors.csv"))
    t = t[t.has_pairing_info == 1]
    rows = []
    for n, r in enumerate(t.itertuples(), 1):
        key = norm(r.product_name)
        if len(key) < 2:
            continue
        s = get("https://dailyshot.co/m/search/result?q=" + urllib.parse.quote(str(r.product_name)), f"search_{r.liquor_id}.html")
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
            tn = " / ".join(f"{x.get('label_ko', x.get('label'))}: {x.get('value')}" for x in it.get("tasting_notes", []))
            rv = reviews_of(h)
            rows.append(dict(liquor_id=r.liquor_id, product_name=r.product_name, ds_item_id=i, ds_name=it.get("name"),
                             ds_category=it.get("category_name"), ds_subcategory=it.get("subcategory_name"),
                             ds_kind=info.get("종류"), ds_abv=info.get("도수"), ds_volume=info.get("용량"),
                             ds_price=price_of(h), ds_url=f"https://dailyshot.co/m/item/{i}", tasting=tn,
                             reviews=" ||| ".join(rv), n_reviews=len(rv)))
            break
        if n % 50 == 0:
            print(n, len(t), "찾음", len(rows), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "external", "dailyshot", "dailyshot_reviews.csv"), index=False, encoding="utf-8-sig")
    print("찾은 술", len(out), "/", len(t), "| 리뷰 있는 술", int((out.n_reviews > 0).sum()), "| 리뷰 합계", int(out.n_reviews.sum()))


if __name__ == "__main__":
    main()
