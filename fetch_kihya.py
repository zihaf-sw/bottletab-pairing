#!/usr/bin/env python3
"""키햐(m.kihya.com) 카테고리 상품 페이지에서 쇼핑몰이 적은 정보 수집.
robots.txt: /goods/ 허용. 요청 간 1초. 사용: python3 fetch_kihya.py 046 (맥주)
출력 external/kihya/kihya_<cateCd>.csv: 이름, 영문명, 종류, 용량, 도수, 국가, 정가, 판매가, 향/맛/여운, AI Pick, 해시태그, url"""
import html, os, re, sys, time, urllib.error, urllib.request
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "external", "kihya", "raw")
UA = {"User-Agent": "Mozilla/5.0 (student research script)"}


def get(url, cache):
    p = os.path.join(RAW, cache)
    if os.path.exists(p):
        return open(p, encoding="utf-8").read()
    time.sleep(1)
    t = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read().decode("utf-8", "ignore")
    open(p, "w", encoding="utf-8").write(t)
    return t


def flat(t):
    t = re.sub(r"<script.*?</script>|<style.*?</style>|<!--.*?-->", "", t, flags=re.S)
    t = html.unescape(re.sub(r"<[^>]+>", "|", t))
    return re.sub(r"\s*\|[\s|]*", "|", t)


def field(t, label, stop=r"\|"):
    m = re.search(r"\|" + label + r"\|([^|]+)", t)
    return m.group(1).strip() if m else ""


cate = sys.argv[1] if len(sys.argv) > 1 else "046"
ids, page = [], 1
while True:
    try:
        s = get(f"https://m.kihya.com/goods/goods_list.php?cateCd={cate}&page={page}", f"list_{cate}_{page}.html")
    except urllib.error.HTTPError:  # 마지막 페이지 다음은 404
        break
    new = [i for i in dict.fromkeys(re.findall(r"goodsNo=(\d+)", s)) if i not in ids]
    if not new or page > 60:
        break
    ids += new
    page += 1
print("상품 수:", len(ids), "목록 페이지:", page - 1, flush=True)
rows = []
for n, gid in enumerate(ids, 1):
    try:
        t = flat(get(f"https://m.kihya.com/goods/goods_view.php?goodsNo={gid}", f"goods_{gid}.html"))
    except urllib.error.HTTPError:
        continue
    i = t.find("|Aroma|")
    tn = t[i:i + 600] if i >= 0 else ""
    name = re.search(r"\|([^|]+)\|AI Pick\|", t)
    eng = re.search(r"\|([A-Za-z][^|]{3,120})\|[^|]+\|AI Pick\|", t)
    pick = re.search(r"\|AI Pick\|([^|]+)", t)
    rows.append(dict(kihya_id=gid, name=name.group(1) if name else "", name_en=eng.group(1) if eng else "",
                     kind=field(tn, "종류"), volume=field(tn, "용량"), abv=field(tn, "도수"), country=field(tn, "국가"),
                     price_list=field(t, "정가"), price_sale=field(t, "판매가"),
                     aroma=field(tn, "Aroma"), taste=field(tn, "Taste"), finish=field(tn, "Finish"),
                     ai_pick=pick.group(1) if pick else "", hashtags=" ".join(dict.fromkeys(re.findall(r"#[^|#\s]+", t)))[:300],
                     url=f"https://m.kihya.com/goods/goods_view.php?goodsNo={gid}"))
    if n % 20 == 0:
        print(n, flush=True)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(ROOT, "external", "kihya", f"kihya_{cate}.csv"), index=False, encoding="utf-8-sig")
print(out[["name", "kind", "volume", "abv", "price_sale", "taste"]].head(10).to_string())
print("맛 정보 있음:", (out.taste != "").sum(), "/", len(out))
