#!/usr/bin/env python3
"""zzann.co.kr 상품 페이지(external/zzann/raw/products/*.html) -> external/zzann/zzann_products.csv

상품 상세 표의 사실 정보(주종·도수·용량·유통기한·보관방법·가격)와 한 줄 소개·meta 설명만 뽑는다.
수집: 2026-12-04, robots.txt 허용 경로, 1초 간격. 상업적 재배포 전에는 판매처 확인 필요.
"""
import glob
import html
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "external", "zzann", "raw", "products")


def clean(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def shelf_days(s):
    if not isinstance(s, str):
        return None
    m = re.search(r"(\d+)\s*(일|개월|달|년)", s)
    if not m:
        return None
    n = int(m.group(1))
    return n * {"일": 1, "개월": 30, "달": 30, "년": 365}[m.group(2)]


def max_temp(s):
    if not isinstance(s, str):
        return None
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:℃|도|°C|°)\s*(?:이하|미만)", s)
    if m:
        return float(m.group(1))
    if "냉장" in s:
        return 10.0
    return None


rows = []
for f in sorted(glob.glob(os.path.join(RAW, "*.html")), key=lambda x: int(os.path.basename(x)[:-5])):
    t = open(f, encoding="utf-8", errors="ignore").read()
    spec = {}
    for k, v in re.findall(r'<tr rel="([^"]+)"[^>]*>\s*<th[^>]*>.*?</th>\s*<td[^>]*>(.*?)</td>', t, flags=re.S):
        spec.setdefault(k, clean(v))
    desc = re.search(r'<meta name="description" content="([^"]*)"', t)
    kw = re.search(r'<meta name="keywords" content="([^"]*)"', t)
    rev = re.search(r"상품 리뷰.{0,400}?(\d\.\d\d)", t, flags=re.S) or re.search(r"(\d\.\d\d)\s*</[^>]+>\s*<[^>]+>\s*상품 리뷰", t)
    abv = re.search(r"([\d.]+)\s*%", spec.get("알코올 도수", "") or "")
    price = re.sub(r"[^\d]", "", spec.get("판매가", "") or "")
    rows.append(dict(
        zzann_no=int(os.path.basename(f)[:-5]), product_name=spec.get("상품명"), brand=spec.get("브랜드"),
        liquor_type=spec.get("주종"), abv=float(abv.group(1)) if abv else None, volume=spec.get("용량"),
        price_krw=int(price) if price else None, one_line=spec.get("상품 소개"),
        shelf_life_text=spec.get("유통기한"), shelf_life_days=shelf_days(spec.get("유통기한")),
        storage_text=spec.get("보관방법"), storage_max_temp_c=max_temp(spec.get("보관방법")),
        refrigerated=("냉장" in (spec.get("보관방법") or "")),
        meta_description=html.unescape(desc.group(1)) if desc else None,
        meta_keywords=html.unescape(kw.group(1)) if kw else None,
    ))
df = pd.DataFrame(rows)
df = df[df.product_name.notna()]
out = os.path.join(ROOT, "external", "zzann", "zzann_products.csv")
df.to_csv(out, index=False, encoding="utf-8-sig")
print(len(df), "products ->", out)
print(df.liquor_type.value_counts().to_dict())
print("shelf life parsed:", df.shelf_life_days.notna().sum(), "| refrigerated:", df.refrigerated.sum())
