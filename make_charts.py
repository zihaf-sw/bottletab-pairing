"""발표 페이지용 분석 그래프 데이터 만들기 → web/present.html 의 `const CH = ...` 에 넣음.

python3 make_charts.py      (약 2~3분)
전부 실제 학습 데이터·모델 예측·시뮬레이션 기록에서 계산해요 (지어낸 값 없음).
"""
import glob, json, re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score

HERE = Path(__file__).resolve().parent
GROUP = {"X-Wines": "와인", "KATI 전통주정보": "전통주", "술담화": "전통주", "beerdic 맥주": "맥주", "craftbeer 스타일": "맥주"}
TASTE = [("sweetness", "단맛"), ("acidity", "산미"), ("body", "바디"), ("carbonation", "탄산"), ("tannin", "타닌"), ("aromatic", "향"), ("abv", "도수")]
CH = {}


def r3(x): return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


# ---------------- ML ----------------
import pairing_recommender as pr
d = pr.load_training()
d["grp"] = d.source.map(GROUP)
liq = d.drop_duplicates("liquor_id")

# 1) 출처별 결측 비율 (술 단위)
CH["ml_missing"] = dict(rows=["와인", "전통주", "맥주"], cols=[ko for _, ko in TASTE],
                        z=[[r3(liq[liq.grp == g][c].isna().mean()) for c, _ in TASTE] for g in ["와인", "전통주", "맥주"]],
                        n=[int((liq.grp == g).sum()) for g in ["와인", "전통주", "맥주"]])

# 2) 단맛·바디 분포 (술 단위, 값이 있는 술만, 반올림 1~5)
def dist(col):
    out = {}
    for g in ["와인", "전통주", "맥주"]:
        v = liq[liq.grp == g][col].dropna().round().clip(1, 5)
        c = v.value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
        out[g] = [r3(x) for x in (c / max(1, c.sum())).tolist()]
    return out
CH["ml_dist"] = dict(cats=["1", "2", "3", "4", "5"], sweetness=dist("sweetness"), body=dist("body"))

# 3) 와인 타닌 구간별 정답 비율 (음식별 선)
w = d[d.grp == "와인"].copy()
bins = [0, 1.5, 2, 2.5, 3, 3.5, 4, 5.1]
lab = ["~1.5", "1.5~2", "2~2.5", "2.5~3", "3~3.5", "3.5~4", "4~"]
w["tb"] = pd.cut(w.tannin, bins, labels=lab, right=False)
FOOD = [("Beef", "소고기"), ("Poultry", "닭·가금류"), ("Lean Fish", "담백한 생선"), ("Shellfish", "조개·갑각류")]
lines = {}
for f, ko in FOOD:
    s = w[w.food_category == f].groupby("tb", observed=False).label.mean()
    lines[ko] = [r3(s.get(b)) for b in lab]
CH["ml_tannin"] = dict(cats=lab, lines=lines, n=[int((w.tb == b).sum() / max(1, w.food_category.nunique())) for b in lab])

# 4) 전통주: 음식 매운맛 구간별 정답 비율
t = d[d.grp == "전통주"].copy()
q = pd.qcut(t.f_spicy.rank(method="first"), 5, labels=["가장 안 매움", "2", "3", "4", "가장 매움"])
s = t.groupby(q, observed=False).label.mean()
CH["ml_spicy"] = dict(cats=list(s.index.astype(str)), v=[r3(x) for x in s.values],
                      edges=[r3(x) for x in t.groupby(q, observed=False).f_spicy.mean().values])

# 5) 출처별 정답 비율
CH["ml_pos"] = dict(cats=["와인", "전통주", "맥주"], v=[r3(d[d.grp == g].label.mean()) for g in ["와인", "전통주", "맥주"]])

# 6) ROC 곡선 (최종 모델의 out-of-fold 예측)
o = pd.read_csv(HERE / "models/oof.csv", usecols=["source", "label", "oof"]).dropna(subset=["oof"])
o["grp"] = o.source.map(GROUP)
roc = {}
for g in ["와인", "전통주", "맥주"]:
    x = o[o.grp == g]
    fpr, tpr, _ = roc_curve(x.label, x.oof)
    grid = np.linspace(0, 1, 41)
    roc[g] = dict(auc=r3(roc_auc_score(x.label, x.oof)), tpr=[r3(v) for v in np.interp(grid, fpr, tpr)], n=int(len(x)))
CH["ml_roc"] = dict(fpr=[r3(v) for v in np.linspace(0, 1, 41)], curves=roc)
print("ML 끝", {g: roc[g]["auc"] for g in roc})

# ---------------- DL ----------------
z = np.load(HERE / "dl_cache/v3.npz", allow_pickle=True)
lens, y, qv = z["lens"], z["y"], z["q"]
edges = [1, 8, 15, 29, 61, 91, 120, 121]
lab = ["1주 이하", "1~2주", "2~4주", "1~2달", "2~3달", "3~4달", "120일(최대)"]
cnt = [int(((lens >= a) & (lens < b)).sum()) for a, b in zip(edges[:-1], edges[1:])]
CH["dl_len"] = dict(cats=lab, v=cnt, capped=r3((lens >= 120).mean()), median=int(np.median(lens)))
hb = np.linspace(0, 1, 21)
h, _ = np.histogram(qv, hb)
CH["dl_quality"] = dict(edges=[r3(x) for x in hb], v=h.tolist(), th=[0.45, 0.70])
cats = list(z["cat_names"]); C = z["C"]
rows = []
for i, c in enumerate(cats):
    m = C == i
    if m.sum() == 0: continue
    rows.append((c, int(m.sum()), r3((y[m] == 1).mean()), r3((y[m] == 2).mean())))
rows.sort(key=lambda r: -(r[2] + r[3]))
CH["dl_cat"] = dict(cats=[r[0] for r in rows[:10]], caution=[r[2] for r in rows[:10]], danger=[r[3] for r in rows[:10]], n=[r[1] for r in rows[:10]])

# 예시 병 두 개의 실제(시뮬레이션) 보관 온도 기록: 같은 매장·같은 종류, 정상 vs 위험
tb = pd.read_csv(HERE / "data_v3/truth_bottles.csv")
bd = pd.read_parquet(HERE / "data_v3/bottle_daily/S001.parquet", columns=["bottle_id", "category", "days_since_arrival", "zone_temp_mean", "zone_temp_max", "true_quality"])
tbs = tb[tb.store_id == "S001"].set_index("bottle_id")
cand = bd.groupby("bottle_id").agg(cat=("category", "first"), n=("days_since_arrival", "size"), tmax=("zone_temp_max", "max"))
cand = cand[(cand.cat == "생막걸리") & (cand.n >= 20) & (cand.n <= 60)].join(tbs[["true_state_now", "true_defect", "true_quality_now"]])
pick = {}
for st in ["정상", "위험"]:
    c = cand[(cand.true_state_now == st) & (cand.true_defect == "없음")]
    if len(c):
        b = c.sort_values("tmax", ascending=(st == "정상")).index[0]
        s = bd[bd.bottle_id == b].sort_values("days_since_arrival")
        pick[st] = dict(id=b, temp=[r3(v) for v in s.zone_temp_mean], tmax=[r3(v) for v in s.zone_temp_max],
                        quality=[r3(v) for v in s.true_quality], q_end=r3(c.loc[b, "true_quality_now"]))
CH["dl_example"] = dict(cat="생막걸리", store="S001", bottles=pick)
print("DL 끝", {k: (v["id"], len(v["temp"])) for k, v in pick.items()})

# 텍스트 모델 글 길이 (토큰 수 대신 글자 수)
import text_train as tt
td = tt.load()
L = td.text.str.len()
e = [0, 100, 200, 400, 600, 800, 1000, 1500, 99999]
lab = ["~100", "100~200", "200~400", "400~600", "600~800", "800~1천", "1천~1.5천", "1.5천~"]
CH["tx_len"] = dict(cats=lab, v=[int(((L >= a) & (L < b)).sum()) for a, b in zip(e[:-1], e[1:])], median=int(L.median()))

p = HERE / "web/present.html"
s = p.read_text()
s = re.sub(r"const CH = [^\n]*\n", "const CH = " + json.dumps(CH, ensure_ascii=False).replace("\\", "\\\\") + ";\n", s, count=1)
p.write_text(s)
(HERE / "models/present_charts.json").write_text(json.dumps(CH, ensure_ascii=False))
print("저장", len(json.dumps(CH)) // 1024, "KB")
