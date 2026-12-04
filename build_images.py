#!/usr/bin/env python3
"""판매가가 있는 술의 상품 사진 주소 찾기 -> data_pairing/catalog_images.csv (liquor_id, image_url)

이미 저장해 둔 쇼핑몰 페이지(external/*/raw)에서 꺼냄. 새로 수집하지 않음.
  술담화  detail/<id>      -> external/sooldamhwa/raw/<id>.html        의 og:image
  키햐    goodsNo=<id>     -> external/kihya/raw/goods_<id>.html       의 og:image
  데일리샷 item/<id>        -> external/dailyshot/raw/item_<id>.html 의 og:image,
                              없으면 raw_reviews/item_<id>_reviews.html 상품 정보의 thumbnail_image
사진 파일은 내려받지 않고, 화면에서 쇼핑몰 주소를 그대로 불러옴(출처 링크와 함께 표시).
"""
import os
import re

import pandas as pd

from fetch_dailyshot_reviews import find_item, next_data

ROOT = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(ROOT, "external")
OG = re.compile(r'og:image"\s+content="([^"]+)"')


def og(path):
    if not os.path.exists(path):
        return None
    m = OG.search(open(path, encoding="utf-8", errors="ignore").read())
    if not m or "og-default" in m.group(1):   # 상품 사진 대신 쇼핑몰 로고(기본 이미지)인 페이지는 사진 없음 처리
        return None
    return m.group(1)


def image_of(src, url):
    if src == "술담화":
        m = re.search(r"detail/(\d+)", url)
        return m and og(os.path.join(EXT, "sooldamhwa", "raw", f"{m.group(1)}.html"))
    if src == "키햐":
        m = re.search(r"goodsNo=(\d+)", url)
        return m and og(os.path.join(EXT, "kihya", "raw", f"goods_{m.group(1)}.html"))
    if src == "데일리샷":
        m = re.search(r"item/(\d+)", url)
        if not m:
            return None
        i = m.group(1)
        img = og(os.path.join(EXT, "dailyshot", "raw", f"item_{i}.html"))
        p = os.path.join(EXT, "dailyshot", "raw_reviews", f"item_{i}_reviews.html")
        if not img and os.path.exists(p):
            it = find_item(next_data(open(p, encoding="utf-8").read())) or {}
            img = it.get("thumbnail_image") or None
        return img
    return None


def main():
    c = pd.read_csv(os.path.join(ROOT, "data_pairing", "catalog_real.csv"))
    c["image_url"] = [image_of(s, u) for s, u in zip(c.price_source, c.price_url)]
    out = c[["liquor_id", "price_source", "image_url"]]
    out.to_csv(os.path.join(ROOT, "data_pairing", "catalog_images.csv"), index=False, encoding="utf-8-sig")
    print(out.groupby("price_source").image_url.apply(lambda s: f"{s.notna().sum()}/{len(s)}").to_string())


if __name__ == "__main__":
    main()
