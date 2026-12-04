#!/usr/bin/env python3
"""④ BottleTAB 음식-술 페어링 추천 (머신러닝 베이스라인).

흐름
  1) 매장 재고 만들기: v1 매장 상품 슬롯에 실제 술 연결 (와인=X-Wines, 전통주=공공데이터 전통주정보)
  2) 궁합 모델 학습: 술 특성 x 음식 맛 프로파일 -> '어울림' 확률 (HistGradientBoosting, 교차 피처 포함)
     라벨: X-Wines Harmonize + 전통주 '특징' 문장 (실제 데이터, Positive-Unlabeled)
  3) 추천: ③ 품질 '정상' 병만 후보 -> 궁합 점수 + 손님 취향·예산·평점 -> 상위 3개 (주종 다양성) + 이유 한 줄

사용
  python3 pairing_recommender.py train                      # 학습 + 평가 + 저장 (models/)
  python3 pairing_recommender.py recommend --dish 해물파전 [--budget 50000] [--type 막걸리|전통주|와인|상관없음] [--sweet 낮음|보통|높음]
  python3 pairing_recommender.py demo                       # 메뉴 60개 전부 추천 -> outputs/recommendations.csv
"""
import argparse
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
DP = os.path.join(ROOT, "data_pairing")
D1 = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
OUTS = os.path.join(ROOT, "outputs")
SEED = 7
REF = None


def josa(word, pair=("이", "가")):
    ch = word[-1]
    if "가" <= ch <= "힣":
        return word + (pair[0] if (ord(ch) - 0xAC00) % 28 else pair[1])
    return word + pair[1]

FOOD_AX = ["salty", "sweet", "sour", "spicy", "umami", "fatty", "intensity"]
REAL_AX = ["fatty", "salty", "sweet", "umami", "spicy", "sour"]  # 식약처 영양DB(지방·나트륨·당류·단백질) + 레시피 재료(매운·신)
LIQ_AX = ["abv", "sweetness", "acidity", "body", "carbonation", "tannin", "aromatic"]
MAIN_MAP = {"달걀": "채소"}  # 학습 데이터에 없는 주재료 -> 가까운 값
KO_LIQ = {"acidity": "산미", "carbonation": "탄산", "sweetness": "은은한 단맛", "body": "바디감", "tannin": "타닌",
          "abv": "도수", "aromatic": "향"}
KO_FOOD = {"fatty": "기름진 맛", "spicy": "매운맛", "salty": "짭짤한 간", "umami": "감칠맛", "sweet": "단맛",
           "fishy": "해산물 풍미", "sour": "새콤함", "intensity": "진한 맛"}


# ----------------------------------------------------------------------------
# 피처
# ----------------------------------------------------------------------------
def add_features(df):
    """df: 술 피처(LIQ_AX, liquor_type) + 음식 피처(f_*) -> 교차 피처 추가."""
    x = df.copy()
    s5 = lambda c: x[c] / 5.0
    alc = (x["abv"].clip(0, 60) - 5) / 40
    x["ix_fatty_x_acid"] = x.f_fatty * s5("acidity")
    x["ix_fatty_x_carb"] = x.f_fatty * s5("carbonation")
    x["ix_fatty_x_alc"] = x.f_fatty * alc
    x["ix_spicy_x_alc"] = x.f_spicy * alc
    x["ix_spicy_x_sweet"] = x.f_spicy * s5("sweetness")
    x["ix_spicy_x_tannin"] = x.f_spicy * s5("tannin")
    x["ix_sweet_gap"] = x.f_sweet - s5("sweetness")
    x["ix_weight_gap"] = (x.f_intensity - s5("body")).abs()
    x["ix_salty_x_acid"] = x.f_salty * s5("acidity")
    x["ix_umami_x_tannin"] = x.f_umami * s5("tannin")
    x["ix_sour_x_acid"] = x.f_sour * s5("acidity")
    return x


FEATS = (["liquor_type"] + LIQ_AX + ["f_main"] + [f"f_{a}" for a in FOOD_AX] +
         ["ix_fatty_x_acid", "ix_fatty_x_carb", "ix_fatty_x_alc", "ix_spicy_x_alc", "ix_spicy_x_sweet",
          "ix_spicy_x_tannin", "ix_sweet_gap", "ix_weight_gap", "ix_salty_x_acid",
          "ix_umami_x_tannin", "ix_sour_x_acid"] + ["te_type_food"])

# 주종x음식 빈도 특징(타깃 인코딩): '이 주종은 이 음식 분류와 얼마나 자주 같이 적히나'.
# 학습 데이터 안에서만 계산(교차검증 때는 학습 fold에서만, 학습 행 자신은 안쪽 fold로) -> 평가 정답이 새지 않음.
# 표본이 적은 조합은 그 주종 평균 쪽으로 당김(TE_M개 만큼의 가상 표본).
TE_M = 20
_TE = None


def te_fit(lt, fc, y):
    d = pd.DataFrame({"lt": lt, "fc": fc, "y": y})
    by_t = d.groupby("lt").y.mean()
    g = d.groupby(["lt", "fc"]).y.agg(["sum", "count"])
    tm = by_t.reindex(g.index.get_level_values(0)).values
    rate = (g["sum"].values + TE_M * tm) / (g["count"].values + TE_M)
    return dict(rate=dict(zip(g.index, rate)), by_type=by_t.to_dict(), prior=float(d.y.mean()))


def te_apply(lt, fc, t):
    return np.array([t["rate"].get((a, b), t["by_type"].get(a, t["prior"])) for a, b in zip(lt, fc)], float)


def to_model_frame(x, cats):
    x = x.copy()
    if "te_type_food" in x:
        pass
    elif "food_category" in x and _TE is not None:
        lt = x["liquor_type"].astype(str).values
        x["te_type_food"] = te_apply(lt, food_key(lt, x["food_category"].values), _TE)
    else:
        x["te_type_food"] = np.nan
    for c in ("liquor_type", "f_main"):
        x[c] = pd.Categorical(x[c], categories=cats[c])
    return x[FEATS]


def _with_intensity(df):
    """진한 정도 = 지방·나트륨·단백질 백분위의 평균 (실제 값에서 계산)."""
    df["intensity"] = df[["fatty", "salty", "umami"]].mean(axis=1)
    return df


def food_cat_frame():
    """음식 분류 27개: 주재료 + 실제 맛 값 (build_food_taste.py)."""
    F = pd.read_csv(os.path.join(DP, "food_categories.csv"))[["food_category", "name_kr", "main_ingredient"]]
    T = _with_intensity(pd.read_csv(os.path.join(DP, "food_category_taste_real.csv")))
    F = F.merge(T[["food_category"] + FOOD_AX], on="food_category")
    return F.rename(columns={a: f"f_{a}" for a in FOOD_AX} | {"main_ingredient": "f_main"})


def beer_training_rows():
    """beerdic 맥주 129종 x 안주 분류 (build_beer.py)."""
    bl = pd.read_csv(os.path.join(DP, "beer_liquors.csv"))
    bp = pd.read_csv(os.path.join(DP, "beer_food_pairs.csv"))
    B = bp.merge(bl[["liquor_id", "liquor_type"] + LIQ_AX], on="liquor_id")
    B["source"] = "beerdic 맥주"
    B["n_foods_listed"] = B.groupby("liquor_id").label.transform("sum")
    if os.path.exists(os.path.join(DP, "beer_style_food_pairs.csv")):  # craftbeer.com 스타일별 페어링 (build_beer_styles.py)
        sl = pd.read_csv(os.path.join(DP, "beer_style_liquors.csv"))
        sp = pd.read_csv(os.path.join(DP, "beer_style_food_pairs.csv"))
        S = sp.merge(sl[["liquor_id", "liquor_type"] + LIQ_AX], on="liquor_id")
        S["source"] = "craftbeer 스타일"
        S["n_foods_listed"] = S.groupby("liquor_id").label.transform("sum")
        B = pd.concat([B, S], ignore_index=True)
    return B


# 맥주만 음식 분류 27개를 7개 묶음으로 합쳐 학습·평가 (와인·전통주는 27개 그대로).
# 맥주 라벨(블로그 안주 언급 8종, craftbeer 스타일 페어링 3개)은 세부 분류를 구분할 만큼 촘촘하지 않음:
# 묶음으로 craftbeer 0.788 -> 0.860, beerdic 0.760 -> 0.771. 전통주는 묶으면 0.789 -> 0.704로 떨어져 제외.
FOOD_GROUP = {
    "Beef": "G_고기", "Lamb": "G_고기", "Veal": "G_고기", "Game Meat": "G_고기", "Pork": "G_고기", "Poultry": "G_고기",
    "Cured Meat": "G_가공육·구이", "Grilled/BBQ": "G_가공육·구이",
    "Shellfish": "G_해산물", "Rich Fish": "G_해산물", "Lean Fish": "G_해산물",
    "Jeon/Buchim": "G_한식 안주", "Korean Meal": "G_한식 안주", "Vegetarian": "G_한식 안주", "Mushrooms": "G_한식 안주",
    "Spicy Food": "G_매운 음식",
    "Hard Cheese": "G_치즈·양식", "Maturated Cheese": "G_치즈·양식", "Soft Cheese": "G_치즈·양식", "Goat Cheese": "G_치즈·양식",
    "Blue Cheese": "G_치즈·양식", "Pasta": "G_치즈·양식", "Tomato Dishes": "G_치즈·양식", "Appetizer": "G_치즈·양식",
    "Sweet Dessert": "G_디저트·간식", "Fruit Dessert": "G_디저트·간식", "Snack": "G_디저트·간식",
}


def is_grouped_type(lt):
    return pd.Series(lt, dtype=str).str.startswith("맥주").values


def food_key(lt, fc):
    """모델이 보는 음식 단위: 맥주는 묶음, 와인·전통주는 분류 그대로."""
    w = ~is_grouped_type(lt)
    fc = pd.Series(fc, dtype=object).values
    return np.where(w, fc, pd.Series(fc).map(FOOD_GROUP).fillna(pd.Series(fc)).values)


def food_frame_all():
    """분류 27개 + 묶음 7개의 맛 (묶음 = 소속 분류 맛 평균, 주재료 = 가장 흔한 것)."""
    F = food_cat_frame()
    G = F.assign(food_category=F.food_category.map(FOOD_GROUP)).dropna(subset=["food_category"])
    G = G.groupby("food_category").agg({**{f"f_{a}": "mean" for a in FOOD_AX}, "f_main": lambda s: s.mode().iloc[0]}).reset_index()
    return pd.concat([F, G], ignore_index=True)


def load_training():
    A = pd.read_csv(os.path.join(DP, "liquor_food_pairs_all.csv"))
    if os.path.exists(os.path.join(DP, "beer_food_pairs.csv")):
        A = pd.concat([A, beer_training_rows()], ignore_index=True)
    w = ~is_grouped_type(A.liquor_type)
    W, O = A[w], A[~w].copy()
    O["food_category"] = O.food_category.map(FOOD_GROUP)
    lab = O.groupby(["liquor_id", "food_category"]).label.max().reset_index()   # 묶음 안 하나라도 어울림이면 1
    attrs = O.drop(columns=["food_category", "label"]).drop_duplicates("liquor_id")
    O = lab.merge(attrs, on="liquor_id")
    A = pd.concat([W, O], ignore_index=True)
    F = food_frame_all()
    X = A.merge(F[["food_category", "f_main"] + [f"f_{a}" for a in FOOD_AX]], on="food_category")
    return add_features(X)


# ----------------------------------------------------------------------------
# 1) 매장 재고: v1 상품 슬롯 -> 실제 술
# ----------------------------------------------------------------------------
SLOT_TYPE = {"생막걸리": ("막걸리·탁주(저도)", "막걸리·탁주(고도)"), "살균막걸리": ("막걸리·탁주(저도)", "막걸리·탁주(고도)"),
             "약주·청주": ("약주·청주",), "증류식소주": ("증류주",), "과실주": ("과실주·한국와인",)}


_BEER_LAB = None


def beer_label(lid, cat):
    global _BEER_LAB
    if _BEER_LAB is None:
        bp = pd.read_csv(os.path.join(DP, "beer_food_pairs.csv"))
        _BEER_LAB = set(map(tuple, bp[bp.label == 1][["liquor_id", "food_category"]].values))
    return (lid, cat) in _BEER_LAB


def build_inventory():
    prod = pd.read_csv(os.path.join(D1, "products.csv"))
    trad = pd.read_csv(os.path.join(DP, "traditional_liquors.csv"))
    xw = pd.read_csv(os.path.join(DP, "xwines_wines.csv"))
    sw = pd.read_csv(os.path.join(DP, "store_wines.csv"))
    rng = np.random.default_rng(SEED)
    rows, used, beer_pool = [], set(), None
    for _, p in prod.iterrows():
        if p.category in SLOT_TYPE:
            pool = trad[(trad.has_pairing_info == 1) & trad.liquor_id.str.startswith("K") & trad.volume_ml.notna() & trad.liquor_type.isin(SLOT_TYPE[p.category]) & ~trad.liquor_id.isin(used)]
            if p.category in ("생막걸리", "살균막걸리"):
                pool = pool[pool.abv <= 9]
            r = pool.iloc[int(rng.integers(len(pool)))]
            used.add(r.liquor_id)
            rows.append(dict(product_id=p.product_id, slot_category=p.category, liquor_id=r.liquor_id, source="KATI 전통주정보",
                             name=r.product_name, group="막걸리" if "막걸리" in p.category else "전통주", liquor_type=r.liquor_type,
                             abv=r.abv, sweetness=r.kw_sweetness, acidity=r.kw_acidity, body=r.kw_body,
                             carbonation=r.kw_carbonation, tannin=r.tannin, aromatic=r.kw_aromatic, rating_mean=np.nan,
                             price_bottle=p.price_bottle, price_glass=p.price_glass, volume_ml=r.volume_ml, volume_note="KATI 용량",
                             evidence=r.pairing_text, listed_foods=r.foods, taste_words=r.taste_words))
        elif p.category == "병맥주":  # v1 병맥주 슬롯 -> 키햐에서 파는 beerdic 맥주 (가격·용량·도수는 키햐 판매 정보)
            if beer_pool is None:
                bl = pd.read_csv(os.path.join(DP, "beer_liquors.csv"))
                beer_pool = bl[bl.k_kihya_id.notna() & bl.k_kihya_price_per_bottle.notna()].reset_index(drop=True)
            pool = beer_pool[~beer_pool.liquor_id.isin(used)]
            r = pool.iloc[int(rng.integers(len(pool)))]
            used.add(r.liquor_id)
            rows.append(dict(product_id=p.product_id, slot_category=p.category, liquor_id=r.liquor_id, source="beerdic 맥주",
                             name=re.sub(r"\s*\d+(?:\.\d+)?\s*(?:ml|mL|L)\b.*$", "", r.k_name.split(" (")[0]), group="맥주", liquor_type=r.liquor_type, abv=r.abv,
                             sweetness=r.sweetness, acidity=r.acidity, body=r.body, carbonation=r.carbonation, tannin=r.tannin,
                             aromatic=r.aromatic, rating_mean=np.nan, price_bottle=r.k_kihya_price_per_bottle, price_glass=np.nan,
                             volume_ml=r.k_kihya_volume_ml, volume_note="키햐 판매 단위(박스가/병 수)", evidence="",
                             listed_foods=";".join(c for c in ("Poultry", "Tomato Dishes", "Hard Cheese", "Vegetarian", "Snack", "Beef", "Cured Meat")
                                                   if beer_label(r.liquor_id, c)), taste_words=f"{r.k_taste}"))
        elif p.product_id in set(sw.product_id):
            w = xw.set_index("WineID").loc[sw.set_index("product_id").loc[p.product_id, "WineID"]]
            rows.append(dict(product_id=p.product_id, slot_category=p.category, liquor_id=f"W{w.name}", source="X-Wines",
                             name=f"{w.WineryName} {w.WineName}", group="와인", liquor_type=f"와인-{w.Type}", abv=w.ABV,
                             sweetness=w.derived_sweetness, acidity=w.acidity, body=w.body, carbonation=w.derived_carbonation,
                             tannin=w.derived_tannin, aromatic=w.derived_aromatic, rating_mean=w.rating_mean,
                             price_bottle=p.price_bottle, price_glass=p.price_glass, volume_ml=750.0,
                             volume_note="X-Wines에 용량 없음, 와인 표준 750ml로 표시", evidence="", listed_foods=w.harmonize_foods))
    inv = pd.DataFrame(rows)

    # ③ 연결: 지금 '정상'인 병 수와 먼저 낼 병(FIFO). 지금은 시뮬레이션 정답 상태를 쓰고, ③ 모델이 생기면 예측값으로 교체.
    b = pd.read_csv(os.path.join(D1, "bottles.csv"))
    t = pd.read_csv(os.path.join(D1, "truth_bottles.csv"))
    bt = b.merge(t, on="bottle_id")
    ok = bt[(bt.true_state_now == "정상") & bt.opened_ts.isna()].sort_values("arrival_ts")
    first = ok.groupby("product_id").first()
    inv["n_ok_bottles"] = inv.product_id.map(ok.groupby("product_id").size()).fillna(0).astype(int)
    inv["n_held_bottles"] = inv.product_id.map(bt[bt.true_state_now != "정상"].groupby("product_id").size()).fillna(0).astype(int)
    inv["serve_bottle_id"] = inv.product_id.map(first.bottle_id)
    inv["serve_bottle_quality"] = inv.product_id.map(first.true_quality_now)
    inv["serve_bottle_arrival"] = inv.product_id.map(first.arrival_ts)
    return inv


def load_catalog():
    """손님 화면용: 실제 쇼핑몰 판매가가 있는 술만 (build_catalog.py 결과). 시뮬레이션 재고·품질과 무관."""
    c = pd.read_csv(os.path.join(DP, "catalog_real.csv"))
    trad = pd.read_csv(os.path.join(DP, "traditional_liquors.csv"), usecols=["liquor_id", "pairing_text"]).set_index("liquor_id")
    c["product_id"] = c.liquor_id
    c["price_bottle"] = c.price
    c["price_glass"] = np.nan
    c["rating_mean"] = np.nan
    c["evidence"] = c.liquor_id.map(trad.pairing_text).fillna("")
    c["volume_note"] = c.price_source + " 판매 용량"
    return c


# ----------------------------------------------------------------------------
# 2) 학습·평가
# ----------------------------------------------------------------------------
def expand_labels(X, weight=0.3):
    """맛 기반 어울림 확장 (학습용). 술마다 적힌 음식과 맛(REAL_AX)이 가장 가까운 '안 적힌' 음식 1개를,
    그 출처에서 실제로 같이 적힌 음식쌍 거리의 중앙값보다 가까울 때만 어울림(가중치 weight)으로 추가.
    평가는 항상 원래 라벨(label)로만 함."""
    T = pd.read_csv(os.path.join(DP, "food_category_taste_real.csv")).set_index("food_category")[REAL_AX]
    cats = list(T.index)
    V = T.values
    D = np.sqrt(np.nanmean((V[:, None, :] - V[None, :, :]) ** 2, axis=2))
    D = pd.DataFrame(D, index=cats, columns=cats)
    X = X.copy()
    X["label_train"] = X.label.astype(float)
    X["w_train"] = 1.0
    for src, g in X.groupby("source"):
        pos = g[g.label == 1].groupby("liquor_id").food_category.apply(lambda s: sorted(set(s)))
        co = [D.loc[a, b] for fs in pos for i, a in enumerate(fs) for b in fs[i + 1:]]
        tau = float(np.median(co)) if co else 0
        srccats = sorted(g.food_category.unique())
        add = {}
        for lid, fs in pos.items():
            cand = [c for c in srccats if c not in fs]
            if not cand:
                continue
            dist = D.loc[cand, fs].min(axis=1)
            c = dist.idxmin()
            if dist[c] <= tau:
                add[(lid, c)] = True
        key = list(zip(g.liquor_id, g.food_category))
        hit = np.array([k in add for k in key])
        idx = g.index[hit]
        X.loc[idx, "label_train"] = 1.0
        X.loc[idx, "w_train"] = weight
        print(f"  [{src}] 확장 기준 거리 {tau:.3f}, 추가된 어울림 {hit.sum():,}쌍 (원래 {int(g.label.sum()):,}쌍)")
    return X


class SourceModels:
    """와인 모델과 전통주 모델을 따로 두고, 행의 주종(와인-*)을 보고 맞는 모델로 점수를 냄.
    출처마다 라벨 습관과 맛 피처 출처가 달라 한 모델에 섞으면 서로의 점수를 흔듦."""
    def __init__(self, models):
        self.models = models  # {"wine": model, "trad": model}

    def predict_proba(self, Xm):
        lt = Xm["liquor_type"].astype(str)
        w = lt.str.startswith("와인").values
        b = lt.str.startswith("맥주").values
        out = np.zeros((len(Xm), 2))
        for key, mask in (("wine", w), ("beer", b), ("trad", ~w & ~b)):
            if mask.any():
                out[mask] = self.models[key].predict_proba(Xm[mask])
        return out


def train(expand=False):
    X = load_training()
    if expand:
        X = expand_labels(X)
    ytr = X["label_train"].values if expand else X.label.values
    wtr = X["w_train"].values if expand else np.ones(len(X))
    cats = {"liquor_type": sorted(X.liquor_type.unique()), "f_main": sorted(set(X.f_main.unique()) | {"채소"})}
    global _TE
    _TE = None
    Xm, y, g = to_model_frame(X, cats), X.label.values, X.liquor_id.values
    lt, fc = X.liquor_type.astype(str).values, X.food_category.values
    j_te = list(Xm.columns).index("te_type_food")

    def te_inner(rows):
        """학습 행의 빈도 특징: 술 단위 안쪽 5-fold로, 자기 라벨을 안 보고 계산."""
        out = np.zeros(len(rows))
        for a, b in GroupKFold(5).split(rows, groups=g[rows]):
            out[b] = te_apply(lt[rows[b]], fc[rows[b]], te_fit(lt[rows[a]], fc[rows[a]], ytr[rows[a]]))
        return out
    params = dict(categorical_features="from_dtype", max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                  l2_regularization=1.0, random_state=SEED)
    tp = os.path.join(MODELS, "tuned_params.json")  # tune_pairing.py 결과(있으면 출처별로 덮어씀)
    tuned = json.load(open(tp)) if os.path.exists(tp) else {}
    P = lambda key: {**params, **tuned.get(key, {})}  # noqa: E731
    is_w = (X.source == "X-Wines").values
    is_b = X.source.isin(["beerdic 맥주", "craftbeer 스타일"]).values
    parts = {"wine": is_w, "trad": ~is_w & ~is_b, "beer": is_b}

    def cv(cols):
        o = np.zeros(len(X))
        for key, msk in parts.items():  # 와인·전통주 각각 따로 학습·평가
            idx = np.where(msk)[0]
            for tr, te in GroupKFold(5).split(idx, y[idx], g[idx]):
                if "te_type_food" in cols:
                    Xm.iloc[idx[tr], j_te] = te_inner(idx[tr])
                    Xm.iloc[idx[te], j_te] = te_apply(lt[idx[te]], fc[idx[te]], te_fit(lt[idx[tr]], fc[idx[tr]], ytr[idx[tr]]))
                m = HistGradientBoostingClassifier(**P(key)).fit(Xm.iloc[idx[tr]][cols], ytr[idx[tr]],
                                                                 sample_weight=wtr[idx[tr]])
                o[idx[te]] = m.predict_proba(Xm.iloc[idx[te]][cols])[:, 1]
        return o

    oof = cv(list(Xm.columns))
    os.makedirs(MODELS, exist_ok=True)  # 교차검증 예측 저장 -> eval_extra.py (술별 AUC·합의 라벨·메뉴 Hit@3)
    X[["liquor_id", "source", "liquor_type", "food_category", "label"]].assign(oof=oof).to_csv(
        os.path.join(MODELS, "oof.csv"), index=False, encoding="utf-8-sig")
    metrics = {"expand_labels": int(expand), "auc_all": roc_auc_score(y, oof)}
    for src in X.source.unique():
        k = (X.source == src).values
        metrics[f"auc_{src}"] = roc_auc_score(y[k], oof[k])
    # 비교: 교차 피처 없이 / 주종x음식 평균 비율
    base_cols = ["liquor_type"] + LIQ_AX + ["f_main"] + [f"f_{a}" for a in FOOD_AX]
    oof2 = cv(base_cols)
    metrics["auc_no_interactions"] = roc_auc_score(y, oof2)
    rate = X.groupby(["liquor_type", "food_category"]).label.transform("mean")
    metrics["auc_baseline_type_x_food_rate(leaky_upper)"] = roc_auc_score(y, rate)

    for key, msk in parts.items():  # 최종 모델: 학습 행은 안쪽 fold 값, 예측 때는 전체로 만든 표(_TE)
        idx = np.where(msk)[0]
        Xm.iloc[idx, j_te] = te_inner(idx)
    subs = {key: HistGradientBoostingClassifier(**P(key)).fit(Xm[msk], ytr[msk], sample_weight=wtr[msk]) for key, msk in parts.items()}
    _TE = te_fit(lt, fc, ytr)
    model = SourceModels(subs)
    # 기준 술 묶음: 출처마다 '어울림' 표기 습관이 달라, 같은 출처 평균 술 대비 몇 배인지(lift)로 비교
    ref = (X.drop_duplicates("liquor_id")[["liquor_id", "source", "liquor_type"] + LIQ_AX]
           .groupby("source", group_keys=False)[["liquor_id", "source", "liquor_type"] + LIQ_AX].apply(lambda g: g.sample(min(len(g), 400), random_state=SEED)))
    os.makedirs(MODELS, exist_ok=True)
    joblib.dump(dict(models=subs, cats=cats, ref=ref, te=_TE), os.path.join(MODELS, "pairing_hgb.joblib"))

    # 메뉴 단위 평가: 매장 와인 22종 순위 vs 연결표 기반 약한 정답
    inv = build_inventory()
    ev = store_wine_eval()
    sc = score_all(model, cats, inv[inv.group == "와인"])
    hits, rand = [], []
    for dish, gdf in sc.groupby("dish_name"):
        e = ev[ev.dish_name == dish].set_index("product_id").weak_match_score
        if e.max() <= 0:
            continue
        good = set(e[e >= e.max() - 1e-9].index)
        top = gdf.sort_values("pair_score", ascending=False).product_id.head(3)
        hits.append(len(good & set(top)) > 0)
        rand.append(1 - np.prod([(len(e) - len(good) - i) / (len(e) - i) for i in range(3)]))
    metrics["dish_wine_hit@3"] = float(np.mean(hits))
    metrics["dish_wine_hit@3_random"] = float(np.mean(rand))
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}
    json.dump(metrics, open(os.path.join(MODELS, "metrics_expand.json" if expand else "metrics.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def store_wine_eval():
    """메뉴 x 매장 와인 약한 정답: 메뉴가 속한 음식 분류(dish_category_map_real) 중 와인 Harmonize 에 든 비율."""
    dm = pd.read_csv(os.path.join(DP, "dish_category_map_real.csv"))
    sw = pd.read_csv(os.path.join(DP, "store_wines.csv"))
    rows = [dict(dish_name=dn, product_id=w.product_id,
                 weak_match_score=float(g[g.food_category.isin(str(w.harmonize_foods).split(";"))].weight.sum()))
            for dn, g in dm.groupby("dish_name") for _, w in sw.iterrows()]
    return pd.DataFrame(rows)


def load_model():
    path = os.path.join(MODELS, "pairing_hgb.joblib")
    if not os.path.exists(path):
        train()
    m = joblib.load(path)
    global REF, _TE
    REF = m["ref"]
    _TE = m.get("te")
    if "models" not in m:  # 예전 한 모델 파일이면 다시 학습
        train()
        m = joblib.load(path)
        REF = m["ref"]
    return SourceModels(m["models"]), m["cats"]


# ----------------------------------------------------------------------------
# 3) 점수·추천·이유
# ----------------------------------------------------------------------------
def dish_frame():
    d = pd.read_csv(os.path.join(D1, "dishes.csv"))[["dish_id", "dish_name", "main_ingredient", "cuisine"]]
    t = _with_intensity(pd.read_csv(os.path.join(DP, "dish_taste_real.csv")))  # 메뉴 맛: 식약처DB + 레시피
    d = d.merge(t[["dish_name"] + FOOD_AX], on="dish_name")
    d = d.rename(columns={a: f"f_{a}" for a in FOOD_AX} | {"main_ingredient": "f_main"})
    d["f_main"] = d.f_main.replace(MAIN_MAP)
    return d


def cross(dishes, inv):
    k = dishes.assign(_k=1).merge(inv.assign(_k=1), on="_k").drop(columns="_k")
    return add_features(k)


def score_all(model, cats, inv, dishes=None):
    dishes = dish_frame() if dishes is None else dishes
    k = cross(dishes, inv)
    if _TE is not None and "dish_name" in k:  # 메뉴 단위 빈도 특징 = 메뉴가 속한 분류(묶음)들의 가중 평균
        dm = pd.read_csv(os.path.join(DP, "dish_category_map_real.csv"))
        u = k[["dish_name", "liquor_type"]].astype(str).drop_duplicates().merge(dm, on="dish_name")
        u["te"] = te_apply(u.liquor_type.values, food_key(u.liquor_type.values, u.food_category.values), _TE) * u.weight
        te = (u.groupby(["dish_name", "liquor_type"]).te.sum() / u.groupby(["dish_name", "liquor_type"]).weight.sum()).rename("te_type_food").reset_index()
        k = k.merge(te, on=["dish_name", "liquor_type"], how="left") if "te_type_food" not in k else k
    k["pair_score"] = model.predict_proba(to_model_frame(k, cats))[:, 1]
    return k


TASTE_ADJ = {"acidity": ("산뜻한 산미", "부드러운 산미"), "carbonation": ("청량한 탄산", "잔잔한 탄산"),
             "sweetness": ("은은한 단맛", "드라이한 맛"), "body": ("묵직한 바디감", "가벼운 바디감"),
             "tannin": ("타닌", "부드러운 질감"), "abv": ("높은 도수", "순한 도수")}
_REF = None


def type_reference():
    """주종별 맛 특성의 25/50/75% 값 (전체 학습 데이터 기준). 매장 재고만 쓰면 와인 종류별 병 수가 적어 비교가 안 됨."""
    global _REF
    if _REF is None:
        a = pd.read_csv(os.path.join(DP, "liquor_food_pairs_all.csv")).drop_duplicates("liquor_id")
        _REF = a.groupby("liquor_type")[["acidity", "carbonation", "sweetness", "body", "tannin", "abv"]].quantile([.25, .5, .75])
    return _REF


def rule_match(row):
    """모델 교차 피처(ix_*)와 같은 음식-맛 규칙으로 '이 술의 어떤 맛이 이 음식과 맞는지' 점수."""
    g = lambda a: (row.get(a) if pd.notna(row.get(a)) else 3.0) / 5
    f = lambda a: row.get(f"f_{a}", 0) or 0
    return {"acidity": (f("fatty") + f("salty") + f("sour")) * g("acidity"),
            "carbonation": f("fatty") * g("carbonation") + 0.5 * f("spicy") * g("carbonation"),
            "sweetness": f("spicy") * g("sweetness") + f("sweet") * (1 - abs(f("sweet") - g("sweetness"))),
            "body": 1 - abs((row.get("f_intensity", .5) or .5) - g("body")),
            "tannin": (f("fatty") + f("umami")) * g("tannin") if str(row.get("liquor_type", "")).startswith("와인") else 0}


def explain(model, cats, row, inv_type_median):
    """술 특성 하나씩 같은 주종의 대표값(25/50/75%)으로 바꿨을 때 점수가 평균 얼마나 떨어지는지 -> 가장 큰 기여 특성.
    기여가 뚜렷한 특성이 없으면 음식-맛 규칙(rule_match)으로 가장 잘 맞는 특성을 고름 ('전체적인 균형' 문장은 쓰지 않음)."""
    pred = lambda rr: model.predict_proba(to_model_frame(add_features(pd.DataFrame(rr)), cats))[:, 1]
    base = pred([row])[0]
    ref = type_reference()
    lt = row.get("liquor_type")
    contrib = {}
    is_wine = str(lt).startswith("와인")
    for a in ("acidity", "carbonation", "sweetness", "body", "tannin", "abv"):
        if pd.isna(row[a]) or (a == "tannin" and not is_wine):  # 전통주 타닌은 고정값(1)이라 이유로 쓰지 않음
            continue
        vals = list(ref.loc[lt, a].dropna().values) if lt in ref.index.get_level_values(0) else []
        vals = [v for v in vals + [inv_type_median.get(a)] if pd.notna(v) and v != row[a]]
        if not vals:
            continue
        alts = []
        for v in vals:
            r2 = dict(row); r2[a] = v; alts.append(r2)
        contrib[a] = base - pred(alts).mean()
    med = lambda a: ref.loc[(lt, .5), a] if lt in ref.index.get_level_values(0) and pd.notna(ref.loc[(lt, .5), a]) \
        else inv_type_median.get(a, row[a])
    food_top = max(("fatty", "spicy", "salty", "umami", "sweet", "sour"), key=lambda a: -1 if pd.isna(row[f"f_{a}"]) else row[f"f_{a}"])
    taste = {k: v for k, v in contrib.items() if k != "abv" and v > 0.003}
    if taste:
        a = max(taste, key=taste.get)
    elif contrib.get("abv", 0) > 0.003:
        a = "abv"
    else:
        rm = {k: v for k, v in rule_match(row).items() if pd.notna(row.get(k)) and (k != "tannin" or is_wine)}
        a = max(rm, key=rm.get) if rm else "abv"  # 소개문에 맛 표현이 하나도 없으면 실제 값인 도수로 설명
    m = med(a)
    hi = row[a] >= m if pd.notna(m) else row[a] >= 3
    adj = TASTE_ADJ[a][0 if hi else 1]
    if a == "carbonation" and row[a] <= 1.5:
        adj = "탄산 없는 깔끔한 맛"
    text = f"{KO_FOOD[food_top]}에 {josa(adj)} 잘 어울려요"
    return text, contrib


def _pct(values, pool):
    """values가 pool(같은 출처 기준 술 묶음의 점수) 안에서 몇 %ile인지 (0~100). 출처가 달라도 비교 가능."""
    pool = np.sort(np.asarray(pool))
    return 100.0 * np.searchsorted(pool, np.asarray(values), side="right") / len(pool)


def serving(r, budget=None):
    """판매 단위 표기: 병이면 'bottle 750ml', 잔이면 'glass'. 예산이 병값보다 작고 잔 판매가 있으면 잔으로 추천."""
    has_glass = pd.notna(r.price_glass)
    if budget and r.price_bottle > budget and has_glass and r.price_glass <= budget:
        return "glass", int(r.price_glass)
    vol = f"{int(r.volume_ml)}ml" if pd.notna(r.volume_ml) else "용량 정보 없음"
    return f"bottle {vol}", int(r.price_bottle)


def recommend(dish_name, budget=None, drink_type="상관없음", sweet_pref="보통", k=3, model=None, cats=None, inv=None):
    """와인 모델·전통주 모델로 각각 점수를 낸 뒤, 같은 출처 기준 술들 대비 백분위로 바꿔 한 줄로 합쳐 Top k."""
    model, cats = (model, cats) if model is not None else load_model()
    inv = build_inventory() if inv is None else inv
    d = dish_frame()
    dsel = d[d.dish_name == dish_name]
    if dsel.empty:
        raise SystemExit(f"메뉴 '{dish_name}' 없음. 가능한 메뉴: {', '.join(d.dish_name)}")
    if "n_ok_bottles" in inv:                                       # 매장 재고(시뮬레이션) 모드: ③ 정상 병이 있는 술만
        cand = inv[inv.n_ok_bottles > 0].copy()
        held = inv[(inv.n_ok_bottles == 0)].name.tolist()
    else:                                                           # 실제 판매가 카탈로그 모드(손님 화면)
        cand, held = inv.copy(), []
    if drink_type != "상관없음":
        cand = cand[cand.group == drink_type]
    if budget:
        cand = cand[(cand.price_bottle <= budget) | (cand.price_glass.fillna(np.inf) <= budget)]
    if cand.empty:
        return pd.DataFrame(), held
    sc = score_all(model, cats, cand, dsel)
    # 메뉴의 음식분류(dish_category_map)에 대한 점수도 섞기
    dmap = pd.read_csv(os.path.join(DP, "dish_category_map_real.csv"))
    F = food_cat_frame()
    cm = dmap[dmap.dish_name == dish_name].merge(F, on="food_category")
    fc = cm[["food_category", "weight", "f_main"] + [f"f_{a}" for a in FOOD_AX]]
    kc = cross(fc, cand)
    kc["p"] = model.predict_proba(to_model_frame(kc, cats))[:, 1] * kc.weight
    sc["category_score"] = sc.product_id.map(kc.groupby("product_id").p.sum())
    # 기준 술 묶음(출처별 최대 400종)의 같은 메뉴 점수 분포
    rp = score_all(model, cats, REF, dsel)
    kr = cross(fc, REF)
    kr["p"] = model.predict_proba(to_model_frame(kr, cats))[:, 1] * kr.weight
    rc = kr.groupby(["source", "liquor_id"]).p.sum().reset_index()
    sc["pair_pct"] = np.nan
    sc["category_pct"] = np.nan
    for src, idx in sc.groupby("source").groups.items():
        sc.loc[idx, "pair_pct"] = _pct(sc.loc[idx, "pair_score"], rp[rp.source == src].pair_score)
        sc.loc[idx, "category_pct"] = _pct(sc.loc[idx, "category_score"], rc[rc.source == src].p)
    sp = {"낮음": -1, "보통": 0, "높음": 1}[sweet_pref]
    sc["pref_bonus"] = 5 * sp * (sc.sweetness.fillna(3) - 3)       # 단맛 취향 (값 없으면 보정 안 함)
    sc["final_score"] = 0.5 * sc.pair_pct + 0.5 * sc.category_pct + sc.pref_bonus
    picks = sc.sort_values("final_score", ascending=False).head(k)
    med = inv.groupby("liquor_type")[["acidity", "carbonation", "sweetness", "body", "tannin", "abv"]].median()
    out = []
    g = lambda r, c: r[c] if c in r and pd.notna(r[c]) else None  # noqa: E731
    for rank, (_, r) in enumerate(picks.iterrows(), 1):
        why, _ = explain(model, cats, r.to_dict(), med.loc[r.liquor_type].to_dict())
        listed = set(str(r.listed_foods).split(";"))
        if r.source == "KATI 전통주정보" and isinstance(r.evidence, str) and r.evidence and set(cm.food_category) & listed:
            why += f" (양조장 설명: {r.evidence[:60]}{'…' if len(r.evidence) > 60 else ''})"
        elif r.source == "beerdic 맥주" and set(cm.food_category) & listed:
            kr = pd.read_csv(os.path.join(DP, "food_categories.csv")).set_index("food_category").name_kr
            why += f" (맥주 블로그에서 {', '.join(kr.get(c, c) for c in sorted(set(cm.food_category) & listed))} 안주로 많이 언급)"
        elif r.source == "X-Wines" and set(cm.food_category) & listed:
            why += f" (X-Wines 페어링 목록에 {', '.join(sorted(set(cm.food_category) & listed))} 포함)"
        unit, price = serving(r, budget)
        out.append(dict(dish=dish_name, rank=rank, name=r["name"], group=r.group, liquor_type=r.liquor_type,
                        unit=unit, price=price, price_bottle=int(r.price_bottle),
                        price_glass=pd.NA if pd.isna(r.price_glass) else int(r.price_glass),
                        abv=None if pd.isna(r.abv) else round(float(r.abv), 1), volume_ml=r.volume_ml, volume_note=r.volume_note, reason=why,
                        final_score=round(r.final_score, 1), pair_pct=round(r.pair_pct, 1),
                        category_pct=round(r.category_pct, 1), product_id=r.product_id, serve_bottle_id=g(r, "serve_bottle_id"),
                        serve_bottle_quality=g(r, "serve_bottle_quality"), n_ok_bottles=g(r, "n_ok_bottles"),
                        price_source=g(r, "price_source"), price_url=g(r, "price_url"), taste_words=g(r, "taste_words"),
                        sweetness=g(r, "sweetness"), acidity=g(r, "acidity"), body=g(r, "body"), carbonation=g(r, "carbonation"),
                        source=r.source))
    return pd.DataFrame(out), held


def print_recs(dish, rec, held, budget=None):
    print(f"\n[{dish}] 에는 이런 술이 좋아요 (예산 {f'{budget:,}원' if budget else '제한 없음'})")
    for _, r in rec.iterrows():
        glass = f" / glass {int(r.price_glass):,}원" if r.unit.startswith("bottle") and pd.notna(r.price_glass) else ""
        print(f" {r['rank']}. {r['name']} ({r.liquor_type}) | {r.unit} {r.price:,}원{glass} | {r.abv}%")
        print(f"    왜 좋은지: {r.reason}")
        if "n_ok_bottles" in r and pd.notna(r.n_ok_bottles):
            print(f"    먼저 낼 병: {r.serve_bottle_id} (정상 재고 {int(r.n_ok_bottles)}병)")
    if held:
        print(f" ※ 정상 재고가 없어 제외: {', '.join(held)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "recommend", "demo"])
    ap.add_argument("--dish")
    ap.add_argument("--budget", type=int)
    ap.add_argument("--type", default="상관없음", choices=["상관없음", "막걸리", "전통주", "와인", "맥주"])
    ap.add_argument("--sweet", default="보통", choices=["낮음", "보통", "높음"])
    ap.add_argument("--expand", action="store_true", help="맛 기반 어울림 확장 라벨로 학습")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.expand)
    elif a.cmd == "recommend":
        rec, held = recommend(a.dish, a.budget, a.type, a.sweet)
        print_recs(a.dish, rec, held, a.budget)
    else:
        model, cats = load_model()
        inv = build_inventory()
        os.makedirs(OUTS, exist_ok=True)
        inv.to_csv(os.path.join(OUTS, "store_inventory_real.csv"), index=False, encoding="utf-8-sig")
        recs = pd.concat([recommend(d, model=model, cats=cats, inv=inv)[0] for d in dish_frame().dish_name], ignore_index=True)
        recs.to_csv(os.path.join(OUTS, "recommendations.csv"), index=False, encoding="utf-8-sig")
        print(f"{len(recs)} rows -> outputs/recommendations.csv")
        print(recs.groupby("group").size().to_dict())
        for dname in ["해물파전", "삼겹살구이"]:
            print_recs(dname, recs[recs.dish == dname], [])


if __name__ == "__main__":
    main()
