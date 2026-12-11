"""텍스트 모델 결과(models/text_metrics.json)를 발표 페이지와 README에 채우기.

python3 fill_text_results.py
1차·2차 결과가 있으면 둘 다 표에 넣고, 사례·혼동행렬은 점수가 더 좋은 쪽을 써요.
"""
import json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "models/text_metrics.json").read_text())

# 1차 실행(예전 코드)이 남긴 이름을 새 이름으로 맞춤
OLD = "RoBERTa 파인튜닝 (256토큰)"
NEW1 = "RoBERTa 파인튜닝 1차 (8회, 학습률 3e-5)"
comp = {}
for k, v in R["compare"].items():
    comp[NEW1 if k == OLD else k] = v
curves = dict(R.get("curves", {}))
if "curve_fold1" in R:
    curves.setdefault(NEW1, R["curve_fold1"])
conf = {}
for k, v in R.get("confusion", {}).items():
    if k in ("단맛", "산미", "바디"):
        conf.setdefault(NEW1, {})[k] = v
    else:
        conf[k] = v

ft = [k for k in comp if "파인튜닝" in k]
best = max(ft, key=lambda k: comp[k]["평균"])
base_best = max((k for k in comp if "파인튜닝" not in k), key=lambda k: comp[k]["평균"])
gain = comp[best]["평균"] - comp[base_best]["평균"]

if gain > 0.02:
    cmp_html = (f"<b>알게 된 점</b>: 파인튜닝({best.split(' (')[0]})이 평균 <b>{comp[best]['평균']:.3f}</b>로 가장 좋았어요 "
                f"({base_best} {comp[base_best]['평균']:.3f}보다 +{gain:.3f}). 찍기(0.21)보다는 훨씬 낫지만, 글만으로 맛을 정확히 맞히긴 아직 어려워요.")
else:
    cmp_html = (f"<b>솔직한 결과</b>: 파인튜닝 평균 <b>{comp[best]['평균']:.3f}</b>는 {base_best} 방식({comp[base_best]['평균']:.3f})과 <b>거의 같았어요</b>. "
                f"글이 487개뿐이라 1억 개 파라미터를 고치기엔 데이터가 적었어요. 찍기(0.21)보다는 확실히 나아서, 글에 맛 정보가 들어 있는 건 맞아요.")
if len(ft) > 1:
    a, b = ft[0], ft[-1]
    cmp_html += f" 1차 → 2차(회차·학습률 늘림): {comp[a]['평균']:.3f} → {comp[b]['평균']:.3f}."

cm = conf.get(best) or next(iter(conf.values()))
d = cm["단맛"]
cm_html = (f"'낮음'을 '높음'으로 본 것 {d[0][2]}개, '높음'을 '낮음'으로 본 것 {d[2][0]}개 — 정반대로 틀리는 일이 꽤 있어요. "
           "아래 사례처럼 \"단맛은 강하지 않다\" 같은 부정 표현이나, 글과 점수가 서로 다른 경우 때문이에요.")

cases = [
    dict(cls="ok", head="맞힘 · 단맛 높음", name="조흔 로제와인",
         quote="달콤한 포도 젤리를 연상캐 하는 새콤달콤한 로제 와인",
         why="맛 단어가 글에 그대로 있으면 잘 맞혀요 (확신 86%)"),
    dict(cls="bad", head="틀림 · 낮음 → 높음", name="미라실 블루베리 와인",
         quote="…술의 단맛은 그리 강하게 느껴지진 않을…",
         why="<b>왜?</b> \"블루베리·풍미\" 같은 과일 단어에 끌리고 \"강하지 않다\"는 부정을 놓쳤어요"),
    dict(cls="warn", head="정답이 흔들림 · 낮음 → 높음", name="오롯이 복숭아 4.5%",
         quote="복숭아의 달콤함을 오롯이 담아냈어요~ …새콤달콤한…",
         why="<b>왜?</b> 글은 \"달콤함\"인데 판매처 점수는 '단맛 낮음' — 모델보다 <b>정답 자체가 글과 달라요</b>"),
]
TXT = dict(data=R["data"], compare=comp, curve_fold1=curves.get(best) or next(iter(curves.values())),
           confusion={"단맛": d}, cmp_html=cmp_html, cm_html=cm_html, cases=cases,
           title="맛 단어가 글에 있으면 맞히고, 부정문·흔들리는 정답에선 틀려요")

p = HERE / "web/present.html"
s = p.read_text()
s = re.sub(r"const TXT = [^\n]*\n", "const TXT = " + json.dumps(TXT, ensure_ascii=False).replace("\\", "\\\\") + ";\n", s, count=1)
s = s.replace("첫 번째 묶음(fold)의 실제 학습 기록", f"{best} · 첫 번째 묶음(fold)의 실제 학습 기록")
p.write_text(s)

md = ["| 방법 | 단맛 | 산미 | 바디 | 평균 |", "|---|---|---|---|---|"]
NAME = {"찍기": "찍기 (가장 많은 단계)", "TF-IDF + 로지스틱": "TF-IDF 글자조각 + 로지스틱"}
for k, v in comp.items():
    row = [f"{v[x]:.3f}" for x in ("단맛", "산미", "바디", "평균")]
    if k == best: row = [f"**{x}**" for x in row]
    md.append(f"| {NAME.get(k, k)} | " + " | ".join(row) + " |")
md += ["", re.sub(r"<[^>]+>", "", cmp_html).replace("&quot;", '"')]
rp = HERE / "README.md"
r = rp.read_text()
r = re.sub(r"<!-- TEXT_RESULTS -->.*?<!-- /TEXT_RESULTS -->", "<!-- TEXT_RESULTS -->\n" + "\n".join(md) + "\n<!-- /TEXT_RESULTS -->", r, flags=re.S)
rp.write_text(r)
print("best", best, comp[best]["평균"], "gain", round(gain, 4))
