#!/usr/bin/env python3
"""beerdic(github.com/djflexible/beerdic) 맥주 129종 텍스트 -> 표.
각 파일 = 네이버·다음 블로그에서 그 맥주 글을 모아 맛 키워드·안주 언급 횟수를 센 결과 (원작자 집계값 그대로).
출력 data_pairing/beerdic_beers.csv: 맛·향 비율(%), 목넘김, 탄산 많음/적음, 거품, 계절, 안주 언급 횟수"""
import glob, os, re
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "external", "beerdic", "data", "*.txt"))):
    b = open(f, "rb").read()
    try:
        t = b.decode("utf-8")
    except UnicodeDecodeError:
        t = b.decode("cp949", "ignore")
    base = os.path.basename(f)[:-4]
    num, name = base.split("_", 1)
    r = dict(beerdic_id=num, name=name.strip())
    pct = t.split("퍼센트")[1].split("***")[1] if "퍼센트" in t else ""
    for k, v in re.findall(r"\n\s*([^\n:]+?)\s*:\s*(\d+)%", pct):
        r["pct_" + k.strip().replace("/", "_")] = int(v)
    m = re.search(r"좋아요!\s*:\s*(\d+)", t); r["smooth_good"] = int(m.group(1)) if m else None
    m = re.search(r"거칠어요!\s*:\s*(\d+)", t); r["smooth_rough"] = int(m.group(1)) if m else None
    m = re.search(r"탄산:\s*많아요!\s*:\s*(\d+)", t); r["carb_many"] = int(m.group(1)) if m else None
    m = re.search(r"탄산:\s*적어요!\s*:\s*(\d+)", t); r["carb_few"] = int(m.group(1)) if m else None
    an = t.split("안주")[1] if "*** 안주" in t else ""
    for k, v in re.findall(r"([가-힣,]+)\s*:\s*(\d+)", an):
        r["food_" + k.replace(",", "_")] = int(v)
    rows.append(r)
d = pd.DataFrame(rows)
d.to_csv(os.path.join(ROOT, "data_pairing", "beerdic_beers.csv"), index=False, encoding="utf-8-sig")
print(len(d), "종"); print([c for c in d.columns])
print(d[[c for c in d.columns if c.startswith("food_")]].sum().to_dict())
print(d[["name", "pct_단맛", "pct_쓴맛", "pct_신맛", "pct_과일맛_향", "carb_many", "carb_few", "food_치킨", "food_피자"]].head(8).to_string())
