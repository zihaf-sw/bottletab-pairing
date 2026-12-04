#!/usr/bin/env python3
"""메뉴 60개 각각 만개의레시피 검색 상위 5개 레시피의 재료 목록(JSON-LD recipeIngredient) 수집.
robots.txt: /recipe/ 허용. 요청 간 1초. 결과 external/10000recipe/recipe_ingredients.csv
매운맛 spicy = 매운 재료가 들어간 레시피 비율, 신맛 sour = 신 재료가 들어간 레시피 비율 (0~1)."""
import json, os, re, time, urllib.parse, urllib.request
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "external", "10000recipe", "raw")
UA = {"User-Agent": "Mozilla/5.0 (student research script)"}
SPICY = r"고추장|고춧가루|청양고추|홍고추|땡초|페퍼론치노|베트남고추|마라|두반장|핫소스|칠리|스리라차|고추기름|화자오|산초|와사비|겨자"
SOUR = r"식초|레몬|라임|토마토|케첩|케찹|김치|발사믹|피클|요거트|요구르트|유자"  # 매실액은 한식에서 단맛용이라 제외
SEARCH_Q = {"나물 모둠": "모둠나물", "치즈 플래터": "치즈플레이트", "하몽과 멜론": "하몽 멜론", "브리치즈와 꿀": "브리치즈",
            "모둠회": "생선회", "생선회": "생선회"}
# 레시피 제목에 이 말이 있어야 그 요리로 인정 (검색 결과에 다른 요리가 섞여서)
TITLE_KEY = {"모둠회": r"회(?!오리|전|덮밥)|사시미", "브리치즈와 꿀": r"브리", "치즈 플래터": r"치즈\s?(플레이트|플래터|보드)|치즈",
             "하몽과 멜론": r"하몽|프로슈토", "나물 모둠": r"나물", "곶감치즈말이": r"곶감", "매운닭발": r"닭발",
             "파김치 수육": r"수육", "트러플 감자튀김": r"감자튀김|프렌치\s?프라이", "채끝 스테이크": r"스테이크",
             "연어 카르파초": r"카르파초|카르파치오", "생굴": r"생굴|굴회|석화|굴\s?초장", "가리비 버터구이": r"가리비",
             "감자 뇨끼 크림": r"뇨끼|뇽끼", "감바스 알 아히요": r"감바스", "마르게리타 피자": r"마르게리타|마르게리따",
             "시저 샐러드": r"시저|시져", "리코타 샐러드": r"리코타", "오리 훈제구이": r"오리", "양갈비구이": r"양갈비|램",
             "토마토 파스타": r"토마토", "녹두빈대떡": r"빈대떡", "모둠전": r"모둠전|모듬전", "후라이드치킨": r"후라이드|프라이드|치킨",
             "양념치킨": r"양념치킨|양념 치킨"}
SKIP_TITLE = r"남은|재활용|리메이크|볶음밥"


def get(url, cache):
    p = os.path.join(RAW, cache)
    if os.path.exists(p):
        return open(p, encoding="utf-8").read()
    time.sleep(1)
    t = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20).read().decode("utf-8", "ignore")
    open(p, "w", encoding="utf-8").write(t)
    return t


dishes = pd.read_csv(os.path.join(ROOT, "data", "dishes.csv"))
rows = []
for _, dsh in dishes.iterrows():
    q = SEARCH_Q.get(dsh.dish_name, dsh.dish_name)
    s = get("https://www.10000recipe.com/recipe/list.html?q=" + urllib.parse.quote(q), f"search_{dsh.dish_id}.html")
    ids = list(dict.fromkeys(re.findall(r'href="/recipe/(\d+)"', s)))
    key = TITLE_KEY.get(dsh.dish_name, re.escape(dsh.dish_name.replace(" ", "")))
    kept = 0
    for rid in ids[:15]:  # 제목이 맞는 레시피 5개를 모을 때까지 (최대 15개 확인)
        if kept >= 5:
            break
        t = get(f"https://www.10000recipe.com/recipe/{rid}", f"recipe_{rid}.html")
        m = re.search(r'<script type="application/ld\+json">(.*?)</script>', t, re.S)
        try:
            j = json.loads(m.group(1))
        except Exception:
            continue
        title = j.get("name", "")
        if not re.search(key, title.replace(" ", "") if " " not in key else title) or re.search(SKIP_TITLE, title):
            continue
        kept += 1
        ing = " | ".join(j.get("recipeIngredient") or [])
        rows.append(dict(dish_id=dsh.dish_id, dish_name=dsh.dish_name, recipe_id=rid, recipe_title=title,
                         ingredients=ing, has_spicy=int(bool(re.search(SPICY, ing))), has_sour=int(bool(re.search(SOUR, ing))),
                         spicy_words=";".join(sorted(set(re.findall(SPICY, ing)))), sour_words=";".join(sorted(set(re.findall(SOUR, ing)))),
                         url=f"https://www.10000recipe.com/recipe/{rid}"))
    ids = list(range(kept))
    print(dsh.dish_name, len(ids), flush=True)
r = pd.DataFrame(rows)
r.to_csv(os.path.join(ROOT, "external", "10000recipe", "recipe_ingredients.csv"), index=False, encoding="utf-8-sig")
agg = r.groupby(["dish_id", "dish_name"]).agg(n_recipes=("recipe_id", "size"), spicy=("has_spicy", "mean"), sour=("has_sour", "mean")).reset_index()
agg.to_csv(os.path.join(ROOT, "external", "10000recipe", "dish_spicy_sour.csv"), index=False, encoding="utf-8-sig")
print(agg.round(2).to_string())
