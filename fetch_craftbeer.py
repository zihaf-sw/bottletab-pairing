"""craftbeer.com (Brewers Association) 맥주 스타일 가이드에서 스타일별 '음식 페어링'과 스타일 수치 수집.

robots.txt: /pages 만 금지, /styles 허용. styles-sitemap.xml 의 스타일 페이지, 1초 간격.
출력 external/craftbeer/craftbeer_styles.csv
  style, url, food_pairings(';'), 그리고 페이지에 적힌 항목 원문(ABV, IBU, Color, Bitterness, Perceived Malt ..., Fermentation ...)
"""
import html as H
import os
import re
import time
import subprocess

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "external", "craftbeer")
RAW = os.path.join(OUT, "raw")
os.makedirs(RAW, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (research crawler; 1 req/s)"}


def get(url):
    path = os.path.join(RAW, url.rstrip("/").rsplit("/", 1)[1] + ".html")
    if os.path.exists(path):
        return open(path, encoding="utf-8").read()
    for _ in range(3):  # urllib이 이 사이트에서 자주 멈춰서 curl 사용
        r = subprocess.run(["curl", "-sL", "-m", "40", "-A", UA["User-Agent"], url], capture_output=True)
        t = r.stdout.decode("utf-8", "replace")
        if r.returncode == 0 and len(t) > 5000:
            break
        time.sleep(3)
    time.sleep(1.0)
    open(path, "w", encoding="utf-8").write(t)
    return t


def text(s):
    s = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", s, flags=re.S)
    s = re.sub(r"<[^>]+>", "\n", s)
    lines = [H.unescape(x).strip() for x in s.split("\n")]
    return [x for x in lines if x]


FIELDS = ["Color", "Clarity", "Perceived Malt Aroma & Flavor", "Perceived Hop Aroma & Flavor", "Perceived Bitterness",
          "Fermentation Characteristics", "Body", "Original Gravity", "Final Gravity", "Alcohol by Weight (Volume)",
          "Bitterness (IBU)", "Color SRM (EBC)"]
STOP = set(FIELDS) | {"Glassware & Serving Temperature", "Commercial Examples", "Appearance", "Aroma & Flavor",
                      "Mouthfeel", "Food Pairings", "Quick Facts", "Characteristics"}


def parse(url, s):
    L = text(s)
    row = {"style_slug": url.rstrip("/").rsplit("/", 1)[1], "url": url}
    m = re.search(r"<h1[^>]*>(.*?)</h1>", s, re.S)
    row["style"] = H.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip() if m else row["style_slug"]
    if "Food Pairings" in L:
        i = L.index("Food Pairings") + 1
        fp = []
        while i < len(L) and L[i] not in STOP and len(fp) < 6:
            fp.append(L[i]); i += 1
        row["food_pairings"] = ";".join(fp)
    for f in FIELDS:
        if f in L:
            i = L.index(f)
            row[f] = L[i + 1] if i + 1 < len(L) and L[i + 1] not in STOP else None
    return row


def main():
    sm = open(os.path.join(OUT, "styles-sitemap.xml"), encoding="utf-8").read()
    urls = [u for u in re.findall(r"<loc>([^<]*)</loc>", sm) if "/styles/" in u]
    rows = [parse(u, get(u)) for u in urls]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "craftbeer_styles.csv"), index=False, encoding="utf-8-sig")
    print(df.shape, "음식 페어링 있는 스타일:", df.food_pairings.notna().sum())
    print(df[["style", "food_pairings"]].head(15).to_string())


if __name__ == "__main__":
    main()
