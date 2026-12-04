#!/usr/bin/env python3
"""손님 화면에 넘기기 전 연결 점검: 메뉴·음식분류·맛·실제 판매가 카탈로그·추천이 빠짐없이 이어졌는지."""
import os
import numpy as np
import pandas as pd
import pairing_recommender as pr

DP, D1 = pr.DP, pr.D1
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("OK  " if cond else "FAIL"), name, detail)


dishes = pd.read_csv(os.path.join(D1, "dishes.csv"))
dm = pd.read_csv(os.path.join(DP, "dish_category_map_real.csv"))
dt = pd.read_csv(os.path.join(DP, "dish_taste_real.csv"))
cats = set(pd.read_csv(os.path.join(DP, "food_categories.csv")).food_category)
check("메뉴 60개 모두 음식분류 연결", set(dishes.dish_name) <= set(dm.dish_name), f"빠진 메뉴: {sorted(set(dishes.dish_name) - set(dm.dish_name))}")
check("연결된 음식분류가 모두 27개 안에 있음", set(dm.food_category) <= cats, f"{sorted(set(dm.food_category) - cats)}")
check("메뉴 60개 모두 실제 맛 값 있음", set(dishes.dish_name) <= set(dt.dish_name))
na = dt.set_index("dish_name")[["fatty", "salty", "sweet", "umami", "spicy", "sour"]].isna()
print("     메뉴 맛 빈칸:", {d: list(na.columns[na.loc[d]]) for d in na.index if na.loc[d].any()})

inv = pr.load_catalog()  # 손님 화면: 실제 판매가 카탈로그 (시뮬레이션 재고와 분리)
check("카탈로그 술 모두 실제 가격·출처 URL 있음", inv.price.notna().all() and (inv.price > 0).all() and inv.price_url.notna().all(),
      f"{len(inv)}종, 그룹별 {inv.group.value_counts().to_dict()}")
check("liquor_id 중복 없음", not inv.liquor_id.duplicated().any(), str(inv[inv.liquor_id.duplicated()].liquor_id.tolist()))
print("     가격 출처:", inv.price_source.value_counts().to_dict())
print("     도수 빈칸:", inv[inv.abv.isna()].name.tolist())
print("     용량 빈칸:", inv[inv.volume_ml.isna()].name.tolist())
for a in ["sweetness", "acidity", "body", "carbonation", "aromatic"]:
    miss = inv[inv[a].isna()]
    print(f"     맛 '{a}' 빈칸: {len(miss)}/{len(inv)}", miss.group.value_counts().to_dict() if len(miss) else "")

model, mcats = pr.load_model()
bad = []
for d in dishes.dish_name:
    for typ in ["상관없음", "막걸리", "전통주", "와인", "맥주"]:
        try:
            r, _ = pr.recommend(d, drink_type=typ, model=model, cats=mcats, inv=inv)
            if r is None or len(r) < 3 or r.reason.fillna("").eq("").any():
                bad.append((d, typ, 0 if r is None else len(r)))
        except Exception as e:  # noqa: BLE001
            bad.append((d, typ, repr(e)[:80]))
check("메뉴 60개 x 주종 5개 모두 Top3 + 이유 문장", not bad, f"문제 {len(bad)}건: {bad[:8]}")
print("\n전체:", "통과" if ok else "확인 필요")
