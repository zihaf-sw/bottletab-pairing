#!/usr/bin/env python3
"""매장 전통주 34종의 데일리샷 상품 페이지에서 Tasting Notes(향/맛/여운) 원문 수집.
robots.txt: /m/ 경로 허용. 요청 간 1초 대기. 결과 external/dailyshot/dailyshot_tasting.csv"""
import json, os, re, time, urllib.parse, urllib.request
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "external", "dailyshot", "raw")
UA = {"User-Agent": "Mozilla/5.0 (student research script)"}


def get(url, cache):
    p = os.path.join(RAW, cache)
    if os.path.exists(p):
        return open(p, encoding="utf-8").read()
    time.sleep(1)
    t = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20).read().decode("utf-8", "ignore")
    open(p, "w", encoding="utf-8").write(t)
    return t


norm = lambda s: re.sub(r"[^가-힣A-Za-z0-9]", "", str(s))
ov = pd.read_csv(os.path.join(ROOT, "data_pairing", "taste_overrides.csv"))
rows = []
for _, r in ov.iterrows():
    q = r["name"]
    s = get("https://dailyshot.co/m/search/result?q=" + urllib.parse.quote(q), f"search_{r.liquor_id}.html")
    ids = list(dict.fromkeys(re.findall(r'/m/item/(\d+)', s)))[:5]
    hit = None
    for i in ids:
        t = get(f"https://dailyshot.co/m/item/{i}", f"item_{i}.html")
        m = re.search(r'"name":"([^"]+)"', t)
        name = m.group(1) if m else ""
        # 이름이 서로 포함 관계일 때만 같은 술로 인정 (공백·기호 제거 후)
        a, b = norm(q), norm(name)
        if a and b and (a in b or b in a):
            tn = re.search(r'"tasting_notes":(\[.*?\])', t)
            notes = {d["label_ko"]: d["value"] for d in json.loads(tn.group(1))} if tn else {}
            hit = dict(dailyshot_id=i, dailyshot_name=name, aroma=notes.get("향", ""), taste=notes.get("맛", ""),
                       finish=notes.get("여운", ""), url=f"https://dailyshot.co/m/item/{i}")
            break
    rows.append(dict(liquor_id=r.liquor_id, name=q, **(hit or {})))
    print(r.liquor_id, q, "->", (hit or {}).get("dailyshot_name", "없음"), "|", (hit or {}).get("taste", ""))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(ROOT, "external", "dailyshot", "dailyshot_tasting.csv"), index=False, encoding="utf-8-sig")
