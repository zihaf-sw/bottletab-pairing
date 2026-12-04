"""술담화(sooldamhwa.com) 상품 상세에서 맛 지표·어울리는 음식 수집.

robots.txt: /damhwaMarket/detail 허용. sitemap-0.xml 의 상세 URL만, 1초 간격.
상품 JSON(__NEXT_DATA__ props.pageProps.product)에서 그대로 가져온다.
  sool: sweet/acidity/tannin/bitter/body/carbonic/fruity/aftertaste  (-1 = 값 없음 → NaN)
  foods: 상품 페이지에 '어울리는 안주'로 걸린 음식 목록
출력: external/sooldamhwa/sooldamhwa_products.csv
"""
import json, os, re, time
import pandas as pd
import urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "external", "sooldamhwa")
RAW = os.path.join(OUT, "raw")
os.makedirs(RAW, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research crawler; 1 req/s)"}
TASTE = ["sweet", "acidity", "tannin", "bitter", "body", "carbonic", "fruity", "aftertaste"]


def get(url, path):
    if os.path.exists(path):
        return open(path, encoding="utf-8").read()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            text = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError:
        time.sleep(1.0)
        return None
    time.sleep(1.0)
    open(path, "w", encoding="utf-8").write(text)
    return text


def product(html):
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        return None
    return json.loads(m.group(1)).get("props", {}).get("pageProps", {}).get("product")


def main():
    sm = get("https://www.sooldamhwa.com/sitemap-0.xml", os.path.join(OUT, "sitemap-0.xml"))
    urls = sorted(set(re.findall(r"<loc>(https://www\.sooldamhwa\.com/damhwaMarket/detail/\d+)</loc>", sm)),
                  key=lambda u: int(u.rsplit("/", 1)[1]))
    rows = []
    for i, u in enumerate(urls):
        pid = u.rsplit("/", 1)[1]
        html = get(u, os.path.join(RAW, f"{pid}.html"))
        p = product(html) if html else None
        if not p:
            continue
        s = p.get("sool") or {}
        row = dict(sd_id=p.get("id"), name=p.get("name"), real_name=p.get("real_name"),
                   maker=(p.get("maker") or {}).get("name") if isinstance(p.get("maker"), dict) else None,
                   category=p.get("soolCategory"), abv=p.get("alcoholContent"), volumes=p.get("volumes"),
                   price_origin=p.get("originPrice"), price=p.get("discountPrice"), status=p.get("status"),
                   taste_note=p.get("tasteNote"), anju_note=p.get("anjuNote"),
                   foods=";".join(f.get("name", "") for f in (p.get("foods") or [])),
                   star=p.get("starRating"), star_n=p.get("starCount"), url=u)
        for k in TASTE:
            v = s.get(k)
            row[f"sd_{k}"] = None if v is None or v == -1 else v
        rows.append(row)
        if i % 50 == 0:
            print(i, len(urls), row["name"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "sooldamhwa_products.csv"), index=False, encoding="utf-8-sig")
    print(df.shape)
    print(df["category"].value_counts())
    print(df[[f"sd_{k}" for k in TASTE]].notna().mean().round(2))


if __name__ == "__main__":
    main()
