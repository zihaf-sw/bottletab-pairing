#!/usr/bin/env python3
"""BottleTAB 가상(합성) 데이터 생성기.

③ 숙성·품질 변화 예측  /  ④ 레시피 기반 음식 페어링 과제용.

시나리오
- 한 매장, 주류 60종 x 병 50개 = 3,000병. 박스(12병) 단위 입고.
  가장 오래된 박스는 10병이 이미 팔려 2병만 남아 있음 -> 2 + 12 x 4 = 50병.
- 같은 날 들어온 박스/병이라도 배송 중 박스 내 위치, 보관 구역·칸, 재배치,
  개봉 여부, 병 개별 결함 때문에 품질이 서로 달라짐.
- 생막걸리는 배송 중 냉장이 깨지면 '오늘 입고'인데도 이미 변질된 상태로 도착할 수 있음.
- 품질 저하는 Arrhenius(Q10) 방식으로 온도에 따라 가속.
  생막걸리 총산 변화는 김현수 외(2020) 10/15/25℃ 91일 결과(0.14% -> 0.33/0.35/0.40%)에 맞춤.
  그 외 계수(유통기한, Q10, 임계온도 등)는 가정값이며 README에 명시.

실행: python3 generate_data.py   (결과: ./data/*.csv)
"""
import os
import numpy as np
import pandas as pd

SEED = 20261204
rng = np.random.default_rng(SEED)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)

START = pd.Timestamp("2026-08-01 00:00")
ND = 126                      # 2026-08-01 ~ 2026-12-04 (오늘)
H = ND * 24
TS = pd.date_range(START, periods=H, freq="h")
HOD = np.arange(H) % 24
DOW = TS.dayofweek.values
FRAC = np.arange(H) / H
FUT_DAYS = 90                 # '주의'까지 남은 일수 계산용 미래 시뮬레이션
FUT_H = FUT_DAYS * 24

Q_CAUTION, Q_DANGER = 0.70, 0.45


def state_of(q):
    return np.where(q >= Q_CAUTION, "정상", np.where(q >= Q_DANGER, "주의", "위험"))


def ar1(n, sd, tau):
    a = np.exp(-1 / tau)
    e = rng.normal(0, sd * np.sqrt(1 - a * a), n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x


# ----------------------------------------------------------------------------
# 1. 외기·실내 온도
# ----------------------------------------------------------------------------
weather = ar1(H, 2.0, 48)
outdoor = 30 - 23 * FRAC + 4.5 * np.sin(2 * np.pi * (HOD - 9) / 24) + weather
indoor = 26.0 - 5.5 * FRAC + 1.2 * np.sin(2 * np.pi * (HOD - 14) / 24) + 0.25 * weather + rng.normal(0, 0.2, H)
warehouse = 29 - 14 * FRAC + 2.5 * np.sin(2 * np.pi * (HOD - 9) / 24) + 0.6 * weather + rng.normal(0, 0.3, H)
heatwave = (TS >= "2026-08-10") & (TS < "2026-08-15")
warehouse[heatwave] += 4
outdoor[heatwave] += 3

# 영업시간 문 여닫음 (17시~01시 영업, 15~16시 재고 채우기)
door_base = np.zeros(24)
door_base[[15, 16]] = 1.5
door_base[17], door_base[18] = 3, 5
door_base[[19, 20, 21]] = 8
door_base[[22, 23]] = 6
door_base[0] = 3
door_lam = door_base[HOD] * np.where(np.isin(DOW, [4, 5]), 1.4, 1.0)

# ----------------------------------------------------------------------------
# 2. 보관 구역
# ----------------------------------------------------------------------------
# positions: name -> (온도 오프셋 ℃, 문 열림 민감도)
ZONES = {
    "Z1": dict(name="막걸리 전용 냉장고", kind="fridge", set=3.5, alpha=0.45, leak=0.02, gain=0.12, door=1.0,
               rh=(72, 4), bias=0.0, positions={"back": (0.0, 0.5), "middle": (0.4, 1.0), "front": (0.9, 1.5), "door": (2.0, 2.5)}),
    "Z2": dict(name="쇼케이스 냉장고(유리문·조명)", kind="fridge", set=5.0, alpha=0.40, leak=0.04, gain=0.10, door=1.3,
               rh=(60, 5), bias=-0.8, positions={"back": (0.0, 0.5), "middle": (0.5, 1.0), "front": (1.2, 1.5), "door": (2.5, 2.5)}),
    "Z3": dict(name="와인셀러A(화이트·스파클링)", kind="fridge", set=9.0, alpha=0.30, leak=0.015, gain=0.08, door=0.5,
               rh=(63, 3), bias=0.0, positions={"lower": (0.0, 0.5), "middle": (0.6, 1.0), "upper": (1.3, 1.2)}),
    "Z4": dict(name="와인셀러B(레드)", kind="fridge", set=14.0, alpha=0.30, leak=0.015, gain=0.06, door=0.4,
               rh=(68, 3), bias=0.0, positions={"lower": (0.0, 0.5), "middle": (0.5, 1.0), "upper": (1.0, 1.2)}),
    "Z5": dict(name="홀 진열선반(상온)", kind="ambient", rh=None, bias=0.0,
               positions={"lower": (0.0, 0), "middle": (0.8, 0), "upper": (1.8, 0)}),
    "Z6": dict(name="창고(상온)", kind="ambient", rh=None, bias=0.0,
               positions={"floor": (-0.5, 0), "rack": (0.5, 0), "top": (1.5, 0)}),
    # 맥주 냉장고: 유리문 + LED 조명(영업시간 200lux), 문을 가장 자주 엶 (data_v2 'BEER' 구역과 같은 설정)
    "Z7": dict(name="맥주 냉장고(유리문·조명)", kind="fridge", set=4.0, alpha=0.40, leak=0.035, gain=0.12, door=1.6,
               rh=(60, 5), bias=0.0, positions={"back": (0.0, 0.5), "middle": (0.5, 1.0), "front": (1.0, 1.5), "door": (2.2, 2.5)}),
}
ZIDS = list(ZONES)


def win(a, b):
    return (TS >= pd.Timestamp(a)) & (TS < pd.Timestamp(b))


EVENTS = [  # (zone, start, end, type, 설명)
    ("Z2", "2026-09-14 02:00", "2026-09-14 14:00", "power_off", "새벽 정전으로 쇼케이스 냉장고 12시간 정지"),
    ("Z3", "2026-10-03 10:00", "2026-10-05 16:00", "power_off", "와인셀러A 컴프레서 고장(54시간)"),
    ("Z1", "2026-11-08 01:00", "2026-11-08 07:00", "door_ajar", "마감 후 막걸리 냉장고 문 덜 닫힘(6시간)"),
    ("Z4", "2026-11-20 00:00", "2026-11-24 00:00", "setpoint", "와인셀러B 설정온도 18℃로 잘못 변경(4일)"),
    ("Z6", "2026-08-10 00:00", "2026-08-15 00:00", "heatwave", "폭염으로 창고 온도 상승"),
]

T_true, RH, LUX, DOORS = {}, {}, {}, {}
for z, c in ZONES.items():
    doors = rng.poisson(door_lam * c.get("door", 0))
    if c["kind"] == "fridge":
        setp = np.full(H, c["set"])
        alpha = np.full(H, c["alpha"])
        leak = np.full(H, c["leak"])
        for ez, a, b, typ, _ in EVENTS:
            if ez != z:
                continue
            m = win(a, b)
            if typ == "power_off":
                alpha[m], leak[m] = 0.0, 0.10
            elif typ == "door_ajar":
                leak[m] = 0.25
            elif typ == "setpoint":
                setp[m] = 18.0
        T = np.zeros(H)
        T[0] = c["set"]
        for h in range(1, H):
            T[h] = (T[h - 1] + alpha[h] * (setp[h] - T[h - 1]) + leak[h] * (indoor[h] - T[h - 1])
                    + c["gain"] * doors[h] + rng.normal(0, 0.12))
        rh = c["rh"][0] + ar1(H, c["rh"][1], 24)
    else:
        T = (indoor if z == "Z5" else warehouse).copy()
        base = (72 - 37 * FRAC) if z == "Z5" else (78 - 35 * FRAC)
        rh = base + ar1(H, 5, 24)
    lux = np.zeros(H)
    shop_on = (HOD >= 15) | (HOD == 0)
    if z == "Z2":
        lux[shop_on] = 400
    if z == "Z7":
        lux[shop_on] = 200
    if z == "Z5":
        lux[(HOD >= 9) & (HOD < 17)] += 300
        lux[shop_on] += 500
    T_true[z], RH[z], LUX[z], DOORS[z] = T, np.clip(rh, 15, 95), lux, doors

# 구역x칸 별 실제 온도
ZP = [(z, p) for z in ZIDS for p in ZONES[z]["positions"]]
ZP_IDX = {zp: i for i, zp in enumerate(ZP)}
ZP_ZONE = np.array([ZIDS.index(z) for z, _ in ZP])
Tpos = np.zeros((len(ZP), H))
for i, (z, p) in enumerate(ZP):
    off, dm = ZONES[z]["positions"][p]
    gain = ZONES[z].get("gain", 0)
    Tpos[i] = T_true[z] + off + dm * gain * 0.5 * DOORS[z]
LUX_A = np.stack([LUX[z] for z in ZIDS])
RH_A = np.stack([RH[z] for z in ZIDS])


def tile_future(a):
    """마지막 7일 패턴을 반복해 미래 FUT_H 시간을 붙인다."""
    last = a[..., -168:]
    reps = int(np.ceil(FUT_H / 168))
    return np.concatenate([a, np.tile(last, reps)[..., :FUT_H]], axis=-1)


Tpos_f, LUX_f, RH_f = tile_future(Tpos), tile_future(LUX_A), tile_future(RH_A)

# 센서 기록(관측값): 측정오차, Z2 센서 -0.8℃ 보정오차, 결측
sensor_rows = []
for z in ZIDS:
    logged = T_true[z] + rng.normal(0, 0.2, H) + ZONES[z]["bias"]
    rh_log = RH[z] + rng.normal(0, 1.5, H)
    miss = rng.random(H) < 0.01
    if z == "Z1":
        miss |= win("2026-10-20 08:00", "2026-10-21 02:00")
    if z == "Z6":
        miss |= win("2026-09-01 00:00", "2026-09-03 12:00")
    logged[miss] = np.nan
    rh_log[miss] = np.nan
    sensor_rows.append(pd.DataFrame({
        "timestamp": TS, "zone_id": z, "temp_c": np.round(logged, 2), "humidity_pct": np.round(rh_log, 1),
        "door_open_count": DOORS[z] if ZONES[z]["kind"] == "fridge" else 0, "light_lux": LUX[z],
    }))
sensor = pd.concat(sensor_rows, ignore_index=True)

# 구역-일 단위 관측 요약 (bottle_daily 에 붙임)
sensor["date"] = sensor["timestamp"].dt.normalize()
g = sensor.groupby(["zone_id", "date"])
zone_daily = pd.DataFrame({
    "zone_temp_mean": g["temp_c"].mean(), "zone_temp_max": g["temp_c"].max(), "zone_temp_min": g["temp_c"].min(),
    "zone_temp_std": g["temp_c"].std(), "zone_hrs_gt_8c": g["temp_c"].apply(lambda s: (s > 8).sum()),
    "zone_hrs_gt_12c": g["temp_c"].apply(lambda s: (s > 12).sum()),
    "zone_hrs_gt_25c": g["temp_c"].apply(lambda s: (s > 25).sum()),
    "zone_sensor_missing_hrs": g["temp_c"].apply(lambda s: s.isna().sum()),
    "zone_humidity_mean": g["humidity_pct"].mean(), "zone_door_open_sum": g["door_open_count"].sum(),
    "zone_light_lux_mean": g["light_lux"].mean(),
}).round(3).reset_index()
sensor = sensor.drop(columns="date")

# ----------------------------------------------------------------------------
# 3. 주류 60종
# ----------------------------------------------------------------------------
CATS = {
    "생막걸리": dict(n=12, group="막걸리", Tref=4, shelf=25, Q10=3.0, Tcrit=10, k_heat=0.0008, open_days=3, open_p=0.02, light=0.2,
                 cold=True, cold_fail=0.15, transit=(4, 30), window=21, price=(9000, 22000), glass=False, abv=(6, 9),
                 zones={"Z1": .65, "Z2": .30, "Z5": .05}, tca=0, leak=.008, overferm=.015, color=.4, cork=False,
                 taste=dict(sweet=(2, 4), acid=(2, 4), body=(3, 4), carb=(2, 4), tannin=(1, 1), nuruk=(4, 5), fruity=(1, 2)),
                 styles=["생막걸리", "생탁주", "쌀 생막걸리", "유기농 생막걸리", "밤 생막걸리", "유자 생막걸리", "찹쌀 생막걸리",
                         "고구마 생막걸리", "옥수수 생막걸리", "흑미 생막걸리", "드라이 생막걸리", "스파클링 생막걸리"]),
    "살균막걸리": dict(n=6, group="막걸리", Tref=8, shelf=180, Q10=2.0, Tcrit=25, k_heat=0.0002, open_days=4, open_p=0.03, light=0.2,
                  cold=False, transit=(8, 48), window=60, price=(7000, 14000), glass=False, abv=(6, 8),
                  zones={"Z1": .4, "Z2": .4, "Z5": .2}, tca=0, leak=.008, overferm=0, color=.4, cork=False,
                  taste=dict(sweet=(3, 4), acid=(2, 3), body=(3, 3), carb=(2, 3), tannin=(1, 1), nuruk=(3, 4), fruity=(1, 2)),
                  styles=["살균 막걸리", "쌀 막걸리", "단호박 막걸리", "바나나 막걸리", "잣 막걸리", "알밤 막걸리"]),
    "약주·청주": dict(n=6, group="전통주", Tref=8, shelf=270, Q10=2.2, Tcrit=25, k_heat=0.0003, open_days=14, open_p=0.06, light=0.3,
                 cold=False, transit=(8, 48), window=100, price=(15000, 40000), glass=True, abv=(13, 16),
                 zones={"Z2": .5, "Z1": .2, "Z5": .3}, tca=0, leak=.01, overferm=0, color=.9, cork=False,
                 taste=dict(sweet=(2, 4), acid=(2, 3), body=(2, 4), carb=(1, 1), tannin=(1, 1), nuruk=(3, 4), fruity=(2, 3)),
                 styles=["약주", "청주", "국화 약주", "찹쌀 청주", "솔잎 약주", "과하주"]),
    "증류식소주": dict(n=6, group="전통주", Tref=15, shelf=3000, Q10=1.5, Tcrit=35, k_heat=0.00005, open_days=60, open_p=0.08,
                  light=0.05, cold=False, transit=(8, 48), window=120, price=(20000, 90000), glass=True, abv=(25, 45),
                  zones={"Z5": .6, "Z6": .3, "Z2": .1}, tca=0, leak=.005, overferm=0, color=.1, cork=False,
                  taste=dict(sweet=(1, 2), acid=(1, 1), body=(2, 4), carb=(1, 1), tannin=(1, 1), nuruk=(2, 3), fruity=(1, 2)),
                  styles=["증류식 소주 25", "증류식 소주 41", "오크숙성 소주", "쌀 소주", "보리 소주", "고구마 소주"]),
    "과실주": dict(n=4, group="전통주", Tref=10, shelf=365, Q10=2.0, Tcrit=28, k_heat=0.0002, open_days=10, open_p=0.05, light=0.3,
                cold=False, transit=(8, 48), window=100, price=(15000, 35000), glass=True, abv=(8, 13),
                zones={"Z2": .5, "Z5": .3, "Z6": .2}, tca=0, leak=.01, overferm=0, color=.6, cork=False,
                taste=dict(sweet=(3, 5), acid=(3, 4), body=(2, 3), carb=(1, 3), tannin=(1, 2), nuruk=(1, 1), fruity=(4, 5)),
                styles=["복분자주", "사과 와인", "오미자 스파클링", "매실주"]),
    "레드와인": dict(n=8, group="와인", Tref=14, shelf=1500, Q10=2.5, Tcrit=28, k_heat=0.001, open_days=4, open_p=0.06, light=0.1,
                 cold=False, transit=(12, 60), window=120, price=(35000, 150000), glass=True, abv=(12.5, 15),
                 zones={"Z4": .6, "Z5": .15, "Z6": .25}, tca=.025, leak=.01, overferm=0, color=.5, cork=True,
                 taste=dict(sweet=(1, 2), acid=(2, 4), body=(3, 5), carb=(1, 1), tannin=(3, 5), nuruk=(1, 1), fruity=(3, 4)),
                 styles=["카베르네 소비뇽", "피노 누아", "메를로", "시라", "템프라니요", "산지오베제", "말벡", "그르나슈"]),
    "화이트와인": dict(n=7, group="와인", Tref=10, shelf=700, Q10=2.5, Tcrit=26, k_heat=0.001, open_days=4, open_p=0.06, light=0.5,
                  cold=False, transit=(12, 60), window=120, price=(30000, 110000), glass=True, abv=(11, 13.5),
                  zones={"Z3": .6, "Z2": .3, "Z6": .1}, tca=.025, leak=.01, overferm=0, color=1.0, cork=True,
                  taste=dict(sweet=(1, 3), acid=(3, 5), body=(2, 3), carb=(1, 1), tannin=(1, 1), nuruk=(1, 1), fruity=(3, 5)),
                  styles=["소비뇽 블랑", "샤르도네", "리슬링", "피노 그리지오", "알바리뇨", "슈냉 블랑", "게뷔르츠트라미너"]),
    "스파클링와인": dict(n=4, group="와인", Tref=8, shelf=500, Q10=2.5, Tcrit=26, k_heat=0.001, open_days=1.5, open_p=0.04, light=0.5,
                   cold=False, transit=(12, 60), window=120, price=(35000, 120000), glass=True, abv=(11, 12.5),
                   zones={"Z3": .6, "Z2": .3, "Z6": .1}, tca=.015, leak=.008, overferm=0, color=.7, cork=True,
                   taste=dict(sweet=(1, 3), acid=(4, 5), body=(2, 2), carb=(5, 5), tannin=(1, 1), nuruk=(1, 1), fruity=(3, 4)),
                   styles=["브뤼", "엑스트라 드라이", "블랑 드 블랑", "스파클링 로제"]),
    "내추럴와인": dict(n=4, group="와인", Tref=12, shelf=300, Q10=2.8, Tcrit=24, k_heat=0.002, open_days=3, open_p=0.08, light=0.4,
                  cold=False, transit=(12, 60), window=120, price=(40000, 90000), glass=True, abv=(10, 12.5),
                  zones={"Z3": .4, "Z4": .4, "Z6": .2}, tca=.02, leak=.012, overferm=0, color=.8, cork=True,
                  taste=dict(sweet=(1, 2), acid=(4, 5), body=(2, 3), carb=(1, 3), tannin=(1, 3), nuruk=(1, 1), fruity=(4, 4)),
                  styles=["펫낫", "오렌지 와인", "내추럴 레드", "내추럴 화이트"]),
    "로제와인": dict(n=3, group="와인", Tref=10, shelf=500, Q10=2.5, Tcrit=26, k_heat=0.001, open_days=4, open_p=0.05, light=0.5,
                 cold=False, transit=(12, 60), window=120, price=(30000, 70000), glass=True, abv=(11, 13),
                 zones={"Z3": .5, "Z2": .3, "Z6": .2}, tca=.02, leak=.01, overferm=0, color=.9, cork=True,
                 taste=dict(sweet=(1, 3), acid=(3, 4), body=(2, 2), carb=(1, 1), tannin=(1, 2), nuruk=(1, 1), fruity=(4, 4)),
                 styles=["프로방스 스타일 로제", "그르나슈 로제", "피노 누아 로제"]),
    # 병맥주: 살균한 수입·국산 병/캔 맥주 (data_v2 '라거 병맥주' 설정). 잔술 없음, 병 단위 판매.
    # 맥주 고유 결함 = 일광취(빛에 노출된 홉 성분이 분해돼 생기는 냄새): 아래 6절에서 누적 조도로 모델링
    "병맥주": dict(n=12, group="맥주", Tref=6, shelf=365, Q10=2.0, Tcrit=30, k_heat=0.0002, open_days=0.2, open_p=0.0, light=0.5,
                cold=False, transit=(8, 48), window=40, price=(3000, 8000), glass=False, abv=(4, 5.5),
                zones={"Z7": .7, "Z2": .2, "Z6": .1}, tca=0, leak=.004, overferm=0, color=.3, cork=False, skunk=True,
                taste=dict(sweet=(1, 3), acid=(1, 2), body=(2, 3), carb=(4, 5), tannin=(1, 1), nuruk=(1, 1), fruity=(1, 3)),
                styles=[f"병맥주 슬롯 {i:02d}" for i in range(1, 13)]),
}
assert sum(c["n"] for c in CATS.values()) == 72

KR_PREFIX = ["해담", "들녘", "솔내음", "달빛", "한결", "가람", "소백", "청명", "별빛", "온새미", "미리내", "늘봄", "다솜",
             "해오름", "은하수", "바람결", "산들", "보름", "노을", "윤슬", "새벽", "고운", "초록", "하늬", "여울", "도담",
             "아라", "마루", "누리", "푸름", "한빛", "단비", "이슬", "봄내", "청솔"]
WINE_ESTATE = ["Colline Aurea", "Bodega Sereno", "Weingut Lindtal", "Domaine Belvent", "Tenuta Ombra", "Quinta do Vale Claro",
               "Clos Marnier", "Valle Serra", "Maison Ferrand", "Hollow Creek", "Cantina Lumi", "Domaine Silex Blanc",
               "Rio Azul Estate", "Château Pradel", "Kiwa Ridge", "Weingut Sonnhof", "Bodega Altamar", "Domaine Lune",
               "Pietra Viva", "Old Mill Cellars", "Tenuta Fiora", "Mas des Cigales", "Cielo Alto", "Saint-Aubert", "Ridgeback Hill", "Domaine Orme"]
rng.shuffle(KR_PREFIX)
rng.shuffle(WINE_ESTATE)


def flavor_tags(t):
    tags = []
    if t["sweet"] >= 4: tags.append("달콤함")
    if t["sweet"] <= 1: tags.append("드라이")
    if t["acid"] >= 4: tags.append("산뜻함")
    if t["carb"] >= 4: tags.append("청량한 탄산")
    if t["body"] >= 4: tags.append("묵직함")
    if t["body"] <= 2: tags.append("가벼움")
    if t["tannin"] >= 4: tags.append("떫은 타닌")
    if t["nuruk"] >= 4: tags.append("구수한 누룩향")
    if t["fruity"] >= 4: tags.append("과실향")
    return tags


products = []
pid = 0
for cat, c in CATS.items():
    for i in range(c["n"]):
        pid += 1
        t = {k: int(rng.integers(lo, hi + 1)) for k, (lo, hi) in c["taste"].items()}
        abv = round(float(rng.uniform(*c["abv"])) * 2) / 2
        style = c["styles"][i]
        if c["group"] == "와인":
            name = f"{WINE_ESTATE.pop()} {style}"
        elif c["group"] == "맥주":
            name = style  # 실제 맥주는 pairing_recommender 재고 단계에서 키햐 맥주로 연결
        else:
            name = f"{KR_PREFIX.pop()} {style}"
        price = int(round(rng.uniform(*c["price"]) / 1000) * 1000)
        tags = flavor_tags(t)
        products.append(dict(
            product_id=f"P{pid:02d}", product_name=name, category=cat, group=c["group"], abv=abv,
            sweetness=t["sweet"], acidity=t["acid"], body=t["body"], carbonation=t["carb"], tannin=t["tannin"],
            nuruk_grain=t["nuruk"], fruitiness=t["fruity"], flavor_tags=";".join(tags),
            price_bottle=price, price_glass=(int(round(price / 5 / 1000) * 1000) if c["glass"] else np.nan),
            recommended_temp_c=c["Tref"], shelf_life_days_at_rec_temp=c["shelf"], opened_life_days=c["open_days"],
            unpasteurized=(cat == "생막걸리"), cork_closure=c["cork"],
            description=f"{name}: {cat}, 도수 {abv}%. " + (", ".join(tags) if tags else "균형 잡힌 맛") +
                        f". 권장 보관 {c['Tref']}℃, 개봉 후 약 {c['open_days']}일 내 소진 권장.",
        ))
products = pd.DataFrame(products)
PROD = products.set_index("product_id")

# ----------------------------------------------------------------------------
# 4. 입고 박스 (입고분)
# ----------------------------------------------------------------------------
SUPPLIERS = {"막걸리": ["SUP_양조장A", "SUP_양조장B", "SUP_양조장C"], "전통주": ["SUP_전통주도매A", "SUP_전통주도매B"],
             "와인": ["SUP_와인수입사A", "SUP_와인수입사B", "SUP_와인수입사C"], "맥주": ["SUP_맥주수입사A", "SUP_맥주수입사B"]}
EXPOSURE = np.array([1.0 if (r in (0, 2) and c in (0, 3)) else 0.8 if (r in (0, 2) or c in (0, 3)) else 0.55
                     for r in range(3) for c in range(4)])  # 3x4 박스 칸별 외기 노출

makg_ids = products.loc[products.category == "생막걸리", "product_id"].tolist()
forced_today = set(rng.choice(makg_ids, 3, replace=False))       # 오늘 입고분
forced_fail = next(iter(forced_today))                           # 그중 1종은 오늘 냉장 실패로 도착

boxes, transit_rows, box_transit = [], [], {}
bx = 0
for _, p in products.iterrows():
    c = CATS[p.category]
    days = np.sort(rng.integers(ND - 1 - c["window"], ND, size=5))
    for i in range(1, 5):
        if rng.random() < 0.3:
            days[i] = days[i - 1]                # 같은 날 2박스 이상 입고
    if p.product_id in forced_today:
        days[-1] = ND - 1
    days = np.sort(days)
    sizes = [2, 12, 12, 12, 12]
    for k in range(5):
        bx += 1
        box_id = f"BX{bx:04d}"
        arr_h = int(days[k] * 24 + rng.integers(13, 17))
        if p.product_id in forced_today and k == 4:
            arr_h = int((ND - 1) * 24 + 13)
        th = int(rng.integers(c["transit"][0], c["transit"][1] + 1))
        summer = FRAC[arr_h] < 0.45
        cold = c["cold"] or (p.group == "와인" and rng.random() < (0.5 if summer else 0.2))
        fail = cold and rng.random() < c.get("cold_fail", 0.08)
        if p.product_id == forced_fail and k == 4:
            fail, th = True, 40
        hs = np.arange(arr_h - th, arr_h).clip(0)
        amb = outdoor[hs] + 3.0 * ((HOD[hs] >= 10) & (HOD[hs] <= 17) & summer)
        # 택배 허브(물류센터) 상온 대기 구간: 겨울에도 실내 온도(약 21℃)에 노출
        dwell = int(th * rng.uniform(0.3, 0.6))
        d0_ = int(rng.integers(0, th - dwell + 1))
        hub = np.zeros(th, bool)
        hub[d0_:d0_ + dwell] = True
        amb = np.where(hub, np.maximum(amb, rng.normal(21, 1.5)), amb)
        Tbox = np.zeros(th)
        if cold and not fail:
            Tbox = 4 + rng.normal(0, 0.6, th)
        else:
            k0 = (int(rng.integers(0, max(1, th // 2))) if not (p.product_id == forced_fail and k == 4) else 2) if fail else 0
            prev = 4.0 if fail else 18.0
            for j in range(th):
                if fail and j < k0:
                    Tbox[j] = 4 + rng.normal(0, 0.5)
                else:
                    prev = prev + (amb[j] - prev) * (1 - np.exp(-1 / (5 if fail else 2)))
                    Tbox[j] = prev + rng.normal(0, 0.3)
        logger = rng.random() < (0.85 if cold else 0.5)
        logged = Tbox + rng.normal(0, 0.3, th)
        if logger:
            transit_rows.append(pd.DataFrame({"box_id": box_id, "timestamp": TS[0] + pd.to_timedelta(arr_h - th + np.arange(th), "h"),
                                              "hours_before_arrival": th - np.arange(th), "temp_c": np.round(logged, 2)}))
        box_transit[box_id] = (Tbox, cold)
        boxes.append(dict(box_id=box_id, product_id=p.product_id, supplier_id=rng.choice(SUPPLIERS[p.group]),
                          arrival_ts=TS[0] + pd.Timedelta(hours=arr_h), arrival_h=arr_h, bottles_in_stock=sizes[k],
                          bottles_sold_before=12 - sizes[k], delivery_mode="냉장배송" if cold else "상온배송",
                          transit_hours=th, logger_available=logger,
                          logged_transit_temp_mean=round(logged.mean(), 2) if logger else np.nan,
                          logged_transit_temp_max=round(logged.max(), 2) if logger else np.nan,
                          _cold_fail=fail))
boxes = pd.DataFrame(boxes)
transit = pd.concat(transit_rows, ignore_index=True)

# ----------------------------------------------------------------------------
# 5. 병 단위: 배치, 재배치, 개봉, 결함
# ----------------------------------------------------------------------------
bottles = []
bid = 0
for _, b in boxes.iterrows():
    p = PROD.loc[b.product_id]
    c = CATS[p.category]
    zk, zp_ = list(c["zones"]), np.array(list(c["zones"].values()))
    primary = rng.choice(zk, p=zp_)
    slots = np.sort(rng.choice(12, b.bottles_in_stock, replace=False))
    for s in slots:
        bid += 1
        z = primary if rng.random() < 0.75 else rng.choice(zk, p=zp_)
        pos = rng.choice(list(ZONES[z]["positions"]))
        bottles.append(dict(bottle_id=f"ID_{bid:04d}", product_id=b.product_id, category=p.category, box_id=b.box_id,
                            box_slot=int(s) + 1, arrival_h=b.arrival_h, zone0=z, pos0=pos))
bottles = pd.DataFrame(bottles)
NB = len(bottles)

# 재배치: 상온에 둔 병을 나중에 제자리(냉장/셀러)로 옮기거나, 진열용으로 쇼케이스로 이동
moves = {}
for i, r in bottles.iterrows():
    c = CATS[r.category]
    pref = max(c["zones"], key=c["zones"].get)
    left = H - r.arrival_h
    if left < 48:
        continue
    if r.zone0 in ("Z5", "Z6") and pref not in ("Z5", "Z6") and rng.random() < 0.4:
        mh = r.arrival_h + int(rng.uniform(12, min(left - 1, 24 * 10)))
        moves[i] = (mh, pref, rng.choice(list(ZONES[pref]["positions"])), "제자리 보관")
    elif rng.random() < 0.04 and r.zone0 != "Z2":
        mh = r.arrival_h + int(rng.uniform(12, left - 1))
        moves[i] = (mh, "Z2", rng.choice(list(ZONES["Z2"]["positions"])), "진열 이동")

# 개봉: 잔술 판매
open_h = np.full(NB, -1)
open_reason = np.array([""] * NB, dtype=object)
for i, r in bottles.iterrows():
    c = CATS[r.category]
    left = H - r.arrival_h
    if left > 72 and rng.random() < c["open_p"]:
        open_h[i] = r.arrival_h + 24 + int(rng.integers(0, left - 48))
        open_reason[i] = "잔술 판매"
# 개봉: 매주 월요일 15시 QC 샘플링 (막걸리 4병 + 기타 4병)
for d in range(ND):
    if DOW[d * 24] != 0:
        continue
    h = d * 24 + 15
    avail = (bottles.arrival_h.values < h) & ((open_h < 0) | (open_h > h))
    is_m = bottles.category.isin(["생막걸리", "살균막걸리"]).values
    for mask in (avail & is_m, avail & ~is_m):
        idx = np.flatnonzero(mask)
        if len(idx):
            for j in rng.choice(idx, min(4, len(idx)), replace=False):
                open_h[j], open_reason[j] = h, "QC 검사"

# ----------------------------------------------------------------------------
# 6. 병별 시간 단위 품질 시뮬레이션
# ----------------------------------------------------------------------------
day_idx_all = np.arange(H + FUT_H) // 24
loc_rows, daily_rows, scan_rows, insp_rows, truth_rows = [], [], [], [], []
SCAN_EVERY = 168

for i, r in bottles.iterrows():
    c = CATS[r.category]
    p = PROD.loc[r.product_id]
    a = int(r.arrival_h)
    Tbox, cold = box_transit[r.box_id]
    e = EXPOSURE[r.box_slot - 1]
    Tb = (4 + (Tbox - 4) * e) if cold else (Tbox.mean() + (Tbox - Tbox.mean()) * e)
    th = len(Tb)

    # 위치 스케줄 (미래 구간은 마지막 위치 유지)
    zp = np.full(H + FUT_H - a, ZP_IDX[(r.zone0, r.pos0)])
    loc_rows.append((r.bottle_id, TS[a], r.zone0, r.pos0, "입고"))
    if i in moves:
        mh, z2, p2, why = moves[i]
        zp[mh - a:] = ZP_IDX[(z2, p2)]
        loc_rows.append((r.bottle_id, TS[mh], z2, p2, why))
    hs = np.arange(a, H + FUT_H)
    off = rng.normal(0, 0.3)
    Ts = Tpos_f[zp, hs] + off
    zone_i = ZP_ZONE[zp]
    lux = LUX_f[zone_i, hs]
    rh = RH_f[zone_i, hs]
    oh = open_h[i]
    opened_s = (hs >= oh) if oh >= 0 else np.zeros(len(hs), bool)

    Tall = np.concatenate([Tb, Ts])
    luxall = np.concatenate([np.zeros(th), lux])
    rhall = np.concatenate([np.full(th, 60.0), rh])
    opened = np.concatenate([np.zeros(th, bool), opened_s])

    # 결함
    tca = rng.random() < c["tca"]
    leak = rng.random() < c["leak"]
    over = rng.random() < c["overferm"]
    dh_transit = np.maximum(0, Tb - c["Tcrit"]).sum()
    if r.category == "생막걸리" and rng.random() < 1 - np.exp(-dh_transit / 150):
        over = True
    # 일광취(맥주): 병마다 빛 민감도가 달라(병 색·충전 상태) 누적 조도(lux·시간)가 그 병의 한계를 넘는 시점부터 냄새가 생김
    skunk_h = -1
    if c.get("skunk"):
        lim = rng.lognormal(np.log(200 * 24 * 14), 0.6)          # 중앙값: 200lux 조명 아래 약 2주
        cum_lux = np.cumsum(luxall)
        hit = np.flatnonzero(cum_lux > lim)
        skunk_h = int(hit[0]) if len(hit) else -1
    skunk = skunk_h >= 0 and skunk_h <= th + (H - 1 - a)          # 오늘까지 생긴 것만 결함으로 기록
    defects = [n for n, f in (("코르크오염(TCA)", tca), ("밀봉불량(누설)", leak), ("과발효(가스팽창)", over),
                              ("일광취(빛 노출)", skunk)) if f]

    m_b = rng.lognormal(0, 0.15)
    r_day = 0.3 / c["shelf"]
    r_open = 0.3 / c["open_days"]
    pre_age = rng.uniform(1, 4) * r_day if r.category == "생막걸리" else rng.uniform(0, 0.02)
    q0 = 1 - rng.uniform(0, 0.04) - pre_age
    tca_loss = rng.uniform(0.30, 0.50) if tca else 0.0

    f = c["Q10"] ** ((Tall - c["Tref"]) / 10)
    dmult = (3.0 if over else 1.0) * (2.5 if leak else 1.0)
    light_m = 1 + c["light"] * luxall / 500
    hum_m = np.where(c["cork"] & (rhall < 45), 1.15, 1.0)
    base = np.where(opened, r_open, r_day)
    dq = base / 24 * f * m_b * dmult * light_m * hum_m + c["k_heat"] * np.maximum(0, Tall - c["Tcrit"])
    q_vis = np.clip(q0 - np.cumsum(dq), 0, 1)
    q = np.clip(q_vis - tca_loss, 0, 1)
    if skunk_h >= 0:                                              # 일광취: 색·탄산은 그대로라 겉으론 안 보이고 맛만 떨어짐
        skunk_loss = rng.uniform(0.25, 0.45)
        q[skunk_h:] = np.clip(q[skunk_h:] - skunk_loss, 0, 1)

    aging = np.cumsum(f) / 24
    is_mak = c["group"] == "막걸리"
    if is_mak:
        ta_r = (0.19 / 91 / 24) * 1.23 ** ((Tall - 10) / 10) * (2.5 if over else 1) * (0.25 if r.category == "살균막걸리" else 1)
        ta_r = ta_r + 0.00002 * np.maximum(0, Tall - c["Tcrit"])
        ta = (rng.normal(0.14, 0.012) if r.category == "생막걸리" else rng.normal(0.16, 0.01)) + np.cumsum(ta_r)
        gas_r = (0.05 if r.category == "생막걸리" else 0.008) / 24 * 3.0 ** ((Tall - 4) / 10) * (3 if over else 1)
        gas = np.cumsum(gas_r)
        if oh >= 0:
            k = th + (oh - a)
            gas[k:] = 0
    else:
        ta = gas = np.full(len(Tall), np.nan)
    dh_cum = np.cumsum(np.maximum(0, Tall - 28))  # 코르크 밀림용

    # ---- 진실값 요약
    now = th + (H - 1 - a)
    k_arr = th
    fut_q = q[now:]
    below_c = np.flatnonzero(fut_q < Q_CAUTION)
    below_d = np.flatnonzero(fut_q < Q_DANGER)
    truth_rows.append(dict(
        bottle_id=r.bottle_id, true_quality_at_arrival=round(q[k_arr], 4), true_state_at_arrival=state_of(q[k_arr]).item(),
        true_quality_now=round(q[now], 4), true_state_now=state_of(q[now]).item(),
        true_days_to_caution=(round(below_c[0] / 24, 2) if len(below_c) else f">{FUT_DAYS}"),
        true_days_to_danger=(round(below_d[0] / 24, 2) if len(below_d) else f">{FUT_DAYS}"),
        true_defect=";".join(defects) if defects else "없음", true_tca_loss=round(tca_loss, 3),
        true_transit_degree_hours_over_crit=round(dh_transit, 1), true_box_slot_exposure=e,
        true_cold_chain_failure=bool(boxes.loc[boxes.box_id == r.box_id, "_cold_fail"].item()),
        true_bottle_temp_offset_c=round(off, 3), true_rate_multiplier=round(m_b, 3),
        true_light_exposure_luxh_now=round(float(luxall[:now + 1].sum())),
        true_skunk_day=(round((skunk_h - th) / 24, 2) if skunk_h >= 0 else np.nan),
    ))

    # ---- 일 단위 (입고일 ~ 오늘)
    d0 = a // 24
    for d in range(d0, ND):
        s_h = max(a, d * 24)
        e_h = d * 24 + 23
        ks, ke = th + s_h - a, th + e_h - a
        tt = Tall[ks:ke + 1]
        zcur = ZP[zp[e_h - a]]
        daily_rows.append((r.bottle_id, r.product_id, r.category, TS[d * 24].normalize(), zcur[0], zcur[1],
                           d - d0, bool(opened[ke]), (round((e_h - oh) / 24, 2) if (oh >= 0 and e_h >= oh) else np.nan),
                           bool(i in moves and moves[i][0] // 24 == d),
                           round(tt.mean(), 2), round(tt.max(), 2), round(q[ke], 4), state_of(q[ke]).item(),
                           round(aging[ke], 2), (round(ta[ke], 4) if is_mak else np.nan), (round(gas[ke], 3) if is_mak else np.nan)))

    # ---- 카메라 스캔 (입고 시 + 7일마다 + 오늘)
    scan_hs = list(range(a, H, SCAN_EVERY))
    if scan_hs[-1] != H - 1:
        scan_hs.append(H - 1)
    for sh in scan_hs:
        if sh != a and rng.random() < 0.05:
            continue  # 스캔 누락
        k = th + sh - a
        op = bool(opened[k])
        days_in = (sh - a) / 24
        fill = np.nan if op else rng.normal(0, 1.2) - (min(25, 0.6 * days_in * rng.uniform(0.6, 1.4)) if leak else 0)
        if is_mak:
            bulge = float(np.clip(1 / (1 + np.exp(-2.5 * (gas[k] - 1.8))) + rng.normal(0, 0.08), 0, 1))
            sed = float(np.clip(0.1 + 0.5 * (1 - np.exp(-days_in / 5)) + rng.normal(0, 0.05), 0, 1))
            bub = float(np.clip(0.2 + 0.3 * gas[k] + rng.normal(0, 0.1), 0, 1))
        else:
            bulge = float(np.clip(rng.normal(0.02, 0.02), 0, 1))
            sed = float(np.clip(rng.normal(0.12 if r.category == "내추럴와인" else 0.01, 0.03), 0, 1))
            bub = float(np.clip((0.6 if r.category in ("스파클링와인", "병맥주") else 0.05) + rng.normal(0, 0.08), 0, 1))
        color = max(0.0, c["color"] * (1 - q_vis[k]) * 10 + rng.normal(0, 0.8))
        cork = max(0.0, 0.02 * dh_cum[k] ** 0.7 + rng.normal(0, 0.3)) if c["cork"] else np.nan
        scan_rows.append((r.bottle_id, TS[sh], "입고" if sh == a else "정기", op, round(fill, 2) if not op else np.nan,
                          round(bulge, 3), round(sed, 3), round(bub, 3), round(color, 2),
                          round(cork, 2) if c["cork"] else np.nan, round(float(rng.uniform(0.55, 1.0)), 2)))

    # ---- 개봉 시 검사 기록 (실제로 얻을 수 있는 라벨)
    if oh >= 0:
        k = th + oh - a
        qq = q[k]
        sens = int(np.clip(np.round(1 + 4 * qq + rng.normal(0, 0.4)), 1, 5))
        off_fl = bool((tca and rng.random() < 0.85) or (0 <= skunk_h <= k and rng.random() < 0.8)
                      or (qq < Q_DANGER and rng.random() < 0.8))
        verdict = "폐기" if (sens <= 2 or off_fl) else ("주의" if sens == 3 else "판매가능")
        is_qc = open_reason[i] == "QC 검사"
        insp_rows.append(dict(
            bottle_id=r.bottle_id, inspected_ts=TS[oh], reason=open_reason[i],
            inspector=("점주" if is_qc else rng.choice(["점주", "홀직원"])), sensory_score_1to5=sens,
            off_flavor_detected=off_fl, verdict=verdict,
            measured_total_acidity_pct=(round(ta[k] + rng.normal(0, 0.008), 3) if (is_mak and is_qc) else np.nan),
            measured_ph=(round(4.25 - 1.6 * (ta[k] - 0.14) + rng.normal(0, 0.03), 2) if (is_mak and is_qc) else np.nan),
        ))

bottles["opened_ts"] = [TS[h] if h >= 0 else pd.NaT for h in open_h]
bottles["open_reason"] = open_reason
bottles["arrival_ts"] = [TS[h] for h in bottles.arrival_h]
locs = pd.DataFrame(loc_rows, columns=["bottle_id", "from_ts", "zone_id", "position", "reason"])
last_loc = locs.groupby("bottle_id").last()
bottles["current_zone"] = bottles.bottle_id.map(last_loc.zone_id)
bottles["current_position"] = bottles.bottle_id.map(last_loc.position)

daily = pd.DataFrame(daily_rows, columns=[
    "bottle_id", "product_id", "category", "date", "zone_id", "position", "days_since_arrival", "is_opened",
    "days_since_open", "moved_today", "true_bottle_temp_mean", "true_bottle_temp_max", "true_quality", "true_state",
    "true_aging_index", "true_total_acidity_pct", "true_gas_index"])
daily = daily.merge(zone_daily, on=["zone_id", "date"], how="left")
obs_cols = ["bottle_id", "product_id", "category", "date", "zone_id", "position", "days_since_arrival", "is_opened",
            "days_since_open", "moved_today"] + [c for c in zone_daily.columns if c.startswith("zone_") and c != "zone_id"]
daily = daily[obs_cols + [c for c in daily.columns if c.startswith("true_")]]

scans = pd.DataFrame(scan_rows, columns=[
    "bottle_id", "scan_ts", "scan_type", "is_opened", "fill_level_dev_mm", "cap_bulge_score", "sediment_separation",
    "bubble_score", "color_delta_e", "cork_protrusion_mm", "image_quality"])
insp = pd.DataFrame(insp_rows).sort_values("inspected_ts")
truth = pd.DataFrame(truth_rows)

# 입고 시 육안 점검(박스 단위): 캡이 눈에 띄게 부푼 경우만 발견
arr_scan = scans[scans.scan_type == "입고"].merge(bottles[["bottle_id", "box_id"]], on="bottle_id")
mx = arr_scan.groupby("box_id").cap_bulge_score.max()
boxes["arrival_visual_check"] = [("캡 부풂 발견" if (mx.get(b, 0) > 0.6 and rng.random() < 0.7) else "이상 없음")
                                 for b in boxes.box_id]

# ----------------------------------------------------------------------------
# 7. ④ 페어링: 메뉴(레시피) 60종
# ----------------------------------------------------------------------------
# name, main, method, cuisine, sauce, ingredients, salty, sweet, sour, spicy, umami, fatty, intensity, fishy, price
DISHES = [
    ("해물파전", "해산물", "부침", "한식", "간장", "오징어, 새우, 쪽파, 부침가루", .5, .1, 0, .1, .6, .7, .5, .3, 18000),
    ("김치전", "채소", "부침", "한식", "김치", "김치, 돼지고기, 부침가루", .6, .1, .4, .4, .5, .7, .5, 0, 14000),
    ("감자전", "채소", "부침", "한식", "소금", "감자, 소금", .3, .1, 0, 0, .3, .6, .3, 0, 13000),
    ("육전", "소", "부침", "한식", "간장", "소고기 우둔, 달걀, 밀가루", .5, .1, 0, 0, .7, .7, .5, 0, 22000),
    ("굴전", "해산물", "부침", "한식", "소금", "굴, 달걀, 밀가루", .5, .1, 0, 0, .7, .6, .4, .5, 20000),
    ("모둠전", "혼합", "부침", "한식", "간장", "동그랑땡, 동태전, 호박전, 꼬치전", .5, .1, 0, 0, .6, .7, .5, .1, 24000),
    ("녹두빈대떡", "곡물", "부침", "한식", "간장", "녹두, 숙주, 고사리, 돼지고기", .5, .1, 0, .1, .5, .8, .6, 0, 16000),
    ("두부김치", "돼지", "볶음", "한식", "고추장", "두부, 김치, 돼지고기", .6, .3, .2, .4, .6, .6, .6, 0, 18000),
    ("보쌈", "돼지", "찜", "한식", "소금", "돼지 삼겹, 된장, 무김치", .5, .1, 0, .1, .6, .7, .6, 0, 32000),
    ("족발", "돼지", "조림", "한식", "간장", "돼지 족, 간장, 생강, 팔각", .6, .3, 0, 0, .7, .8, .7, 0, 35000),
    ("제육볶음", "돼지", "볶음", "한식", "고추장", "돼지 앞다리, 고추장, 양파", .6, .4, 0, .6, .6, .7, .8, 0, 18000),
    ("닭볶음탕", "닭", "탕", "한식", "고추장", "닭, 감자, 고춧가루, 고추장", .6, .3, 0, .6, .6, .5, .8, 0, 28000),
    ("골뱅이무침", "해산물", "무침", "한식", "고추장", "골뱅이, 소면, 채소, 초고추장", .5, .4, .6, .7, .5, .1, .6, .4, 20000),
    ("오징어볶음", "해산물", "볶음", "한식", "고추장", "오징어, 양배추, 고추장", .6, .4, 0, .7, .6, .4, .7, .3, 19000),
    ("도토리묵무침", "채소", "무침", "한식", "간장", "도토리묵, 상추, 간장 양념", .5, .2, .3, .3, .4, .1, .3, 0, 14000),
    ("어묵탕", "해산물", "탕", "한식", "간장", "어묵, 무, 다시마 육수", .6, .1, 0, .1, .7, .2, .4, .2, 16000),
    ("홍합탕", "해산물", "탕", "한식", "소금", "홍합, 마늘, 청양고추", .5, 0, 0, .1, .8, .1, .3, .4, 15000),
    ("계란말이", "달걀", "부침", "한식", "소금", "달걀, 채소", .4, .2, 0, 0, .4, .4, .3, 0, 12000),
    ("닭강정", "닭", "튀김", "한식", "단짠양념", "닭, 물엿, 간장, 땅콩", .5, .7, 0, .3, .5, .8, .7, 0, 22000),
    ("후라이드치킨", "닭", "튀김", "한식", "소금", "닭, 튀김옷", .5, 0, 0, 0, .5, .9, .6, 0, 21000),
    ("양념치킨", "닭", "튀김", "한식", "고추장", "닭, 양념소스", .5, .7, 0, .4, .5, .8, .8, 0, 23000),
    ("떡볶이", "곡물", "조림", "한식", "고추장", "떡, 어묵, 고추장", .6, .6, 0, .7, .4, .3, .7, 0, 13000),
    ("순대", "돼지", "찜", "한식", "소금", "순대, 내장", .4, 0, 0, 0, .5, .5, .5, 0, 14000),
    ("육회", "소", "무침", "한식", "참기름", "소고기 우둔, 배, 참기름, 노른자", .4, .4, 0, 0, .7, .4, .5, 0, 28000),
    ("모둠회", "해산물", "생", "한식", "초장", "광어, 우럭, 연어, 초장", .3, 0, 0, .1, .6, .3, .4, .6, 45000),
    ("장어구이", "해산물", "구이", "한식", "간장", "민물장어, 데리야끼 소스", .5, .5, 0, 0, .7, .9, .8, .3, 42000),
    ("불고기", "소", "볶음", "한식", "간장", "소고기, 간장, 배즙, 양파", .5, .5, 0, 0, .7, .5, .6, 0, 25000),
    ("소갈비찜", "소", "찜", "한식", "간장", "소갈비, 간장, 무, 대추", .6, .5, 0, 0, .8, .7, .9, 0, 45000),
    ("삼겹살구이", "돼지", "구이", "한식", "소금", "돼지 삼겹살, 쌈채소", .5, 0, 0, 0, .6, .9, .7, 0, 19000),
    ("곱창구이", "돼지", "구이", "한식", "소금", "소곱창, 부추", .5, 0, 0, .2, .7, 1.0, .8, .1, 30000),
    ("매운닭발", "닭", "볶음", "한식", "고추장", "닭발, 청양고추, 고춧가루", .6, .3, 0, 1.0, .5, .4, .9, 0, 20000),
    ("해물탕", "해산물", "탕", "한식", "고춧가루", "꽃게, 새우, 조개, 고춧가루", .6, 0, 0, .6, .8, .2, .8, .4, 45000),
    ("버섯전골", "채소", "탕", "한식", "간장", "모둠버섯, 소고기 육수", .5, .1, 0, .1, .9, .2, .5, 0, 30000),
    ("나물 모둠", "채소", "무침", "한식", "된장", "시금치, 고사리, 도라지, 참기름", .4, .1, 0, 0, .5, .1, .2, 0, 12000),
    ("잡채", "곡물", "볶음", "한식", "간장", "당면, 소고기, 채소", .5, .4, 0, 0, .5, .5, .4, 0, 16000),
    ("약과", "디저트", "튀김", "한식", "꿀", "밀가루, 꿀, 참기름", .1, .9, 0, 0, 0, .6, .5, 0, 8000),
    ("곶감치즈말이", "디저트", "생", "퓨전", "없음", "곶감, 크림치즈, 호두", .2, .8, 0, 0, .3, .5, .4, 0, 12000),
    ("치즈 플래터", "유제품", "생", "양식", "없음", "체다, 고다, 블루치즈, 크래커", .6, .1, .1, 0, .8, .8, .7, 0, 28000),
    ("브리치즈와 꿀", "유제품", "생", "양식", "꿀", "브리치즈, 꿀, 견과", .4, .6, 0, 0, .6, .8, .5, 0, 18000),
    ("하몽과 멜론", "돼지", "생", "양식", "소금", "생햄, 멜론", .8, .5, 0, 0, .7, .5, .5, 0, 22000),
    ("트러플 감자튀김", "채소", "튀김", "양식", "트러플오일", "감자, 트러플오일, 파르메산", .6, 0, 0, 0, .6, .8, .5, 0, 14000),
    ("채끝 스테이크", "소", "구이", "양식", "소금", "채끝, 소금, 후추, 버터", .5, 0, 0, .1, .8, .7, .9, 0, 48000),
    ("연어 카르파초", "해산물", "생", "양식", "레몬", "생연어, 올리브오일, 레몬, 케이퍼", .4, 0, .5, 0, .5, .5, .3, .4, 22000),
    ("생굴", "해산물", "생", "양식", "레몬", "생굴, 레몬, 미뇨네트", .5, 0, .4, 0, .7, .2, .3, .7, 24000),
    ("감바스 알 아히요", "해산물", "볶음", "양식", "올리브오일", "새우, 마늘, 올리브오일, 페페론치노", .5, 0, 0, .3, .6, .8, .5, .3, 21000),
    ("까르보나라", "곡물", "볶음", "양식", "크림", "파스타, 관찰레, 노른자, 페코리노", .6, .1, 0, 0, .8, .9, .8, 0, 20000),
    ("토마토 파스타", "곡물", "볶음", "양식", "토마토", "파스타, 토마토소스, 바질", .5, .2, .6, .1, .6, .4, .5, 0, 18000),
    ("마르게리타 피자", "유제품", "베이킹", "양식", "토마토", "도우, 토마토, 모짜렐라, 바질", .6, .2, .5, 0, .7, .6, .6, 0, 22000),
    ("시저 샐러드", "채소", "생", "양식", "크림", "로메인, 앤초비 드레싱, 파르메산", .5, .1, .3, 0, .5, .5, .3, .1, 16000),
    ("리코타 샐러드", "채소", "생", "양식", "발사믹", "리코타, 채소, 발사믹", .3, .3, .6, 0, .3, .3, .2, 0, 16000),
    ("다크초콜릿", "디저트", "생", "양식", "없음", "카카오 70%", .1, .6, 0, 0, .2, .6, .6, 0, 9000),
    ("티라미수", "디저트", "베이킹", "양식", "크림", "마스카포네, 에스프레소, 코코아", .1, .8, 0, 0, .2, .7, .6, 0, 11000),
    ("마라샹궈", "혼합", "볶음", "중식", "마라", "소고기, 새우, 채소, 마라소스", .7, .2, 0, 1.0, .7, .7, 1.0, .1, 32000),
    ("오리 훈제구이", "오리", "구이", "한식", "소금", "훈제오리, 부추", .5, .1, 0, 0, .7, .7, .7, 0, 28000),
    ("양갈비구이", "양", "구이", "양식", "향신료", "양갈비, 쯔란, 로즈마리", .5, 0, 0, .3, .7, .8, .9, 0, 39000),
    ("가리비 버터구이", "해산물", "구이", "양식", "버터", "가리비, 버터, 마늘", .5, .2, 0, 0, .8, .7, .5, .4, 26000),
    ("감자 뇨끼 크림", "곡물", "볶음", "양식", "크림", "뇨끼, 생크림, 파르메산", .5, .1, 0, 0, .6, .8, .7, 0, 19000),
    ("새우튀김", "해산물", "튀김", "한식", "소금", "새우, 튀김옷", .5, 0, 0, 0, .5, .8, .5, .2, 17000),
    ("김치찌개", "돼지", "탕", "한식", "김치", "김치, 돼지고기, 두부", .7, .1, .4, .5, .7, .5, .8, 0, 12000),
    ("파김치 수육", "돼지", "찜", "한식", "김치", "돼지 수육, 파김치", .6, .2, .3, .3, .6, .6, .6, 0, 28000),
]
dishes = pd.DataFrame(DISHES, columns=["dish_name", "main_ingredient", "cooking_method", "cuisine", "main_seasoning",
                                       "ingredients", "salty", "sweet", "sour", "spicy", "umami", "fatty", "intensity",
                                       "fishy", "price"])
dishes.insert(0, "dish_id", [f"D{i + 1:02d}" for i in range(len(dishes))])
assert len(dishes) == 60

REASON_TEXT = {
    "기름기_정리": ("+", "기름진 맛을 탄산과 산미가 깔끔하게 정리해 줌"),
    "매운맛_완화": ("+", "은은한 단맛이 매운맛을 부드럽게 감싸 줌"),
    "해산물_산미": ("+", "산뜻한 산미가 해산물의 감칠맛을 살려 줌"),
    "무게감_매칭": ("+", "음식과 술의 무게감이 비슷해 어느 한쪽이 묻히지 않음"),
    "짠맛_대비": ("+", "짭짤한 간을 단맛과 산미가 받쳐 줌"),
    "감칠맛_누룩": ("+", "누룩의 구수함이 음식의 감칠맛과 잘 어울림"),
    "붉은고기_타닌": ("+", "타닌이 고기·치즈의 지방과 단백질을 정리해 줌"),
    "산미_매칭": ("+", "음식의 새콤함과 술의 산미가 맞물림"),
    "전통_조합": ("+", "전·부침과 막걸리, 한식과 전통주는 익숙한 조합"),
    "와인_치즈": ("+", "치즈의 짠맛·지방과 와인이 잘 맞음"),
    "디저트_단맛": ("+", "술의 단맛이 디저트를 받쳐 줌"),
    "고도수_기름": ("+", "높은 도수가 기름진 맛을 씻어 줌"),
    "매운맛_충돌": ("-", "높은 도수나 타닌이 매운맛을 더 맵게 느끼게 함"),
    "비린맛_충돌": ("-", "타닌이 해산물의 비린맛을 끌어올림"),
    "단맛_불균형": ("-", "음식이 술보다 달아 술이 시고 쓰게 느껴짐"),
    "감칠맛_타닌충돌": ("-", "강한 감칠맛이 타닌의 떫은맛을 키움"),
    "고도수_부담": ("-", "도수가 높아 담백한 음식의 맛을 덮음"),
    "누룩_유제품충돌": ("-", "누룩향이 버터·크림·치즈 풍미와 겹쳐 텁텁하게 느껴짐"),
}


def pair_contrib(d, p):
    S, A, B, C, T = p.sweetness / 5, p.acidity / 5, p.body / 5, p.carbonation / 5, p.tannin / 5
    N = p.nuruk_grain / 5
    alc = (p.abv - 5) / 40
    sea = d.main_ingredient == "해산물"
    red = 1.0 if d.main_ingredient in ("소", "양", "오리") else 0.7 if d.main_ingredient == "유제품" else 0.0
    mak = p.group == "막걸리"
    trad = p.group in ("막걸리", "전통주")
    wine = p.group == "와인"
    return {
        "기름기_정리": d.fatty * (0.9 * A + 0.6 * C - 0.75) * 1.0,
        "매운맛_완화": d.spicy * (S - 0.4) * 1.2,
        "매운맛_충돌": -d.spicy * (alc * 1.5 + max(0, T - 0.2) * 1.2),
        "단맛_불균형": -max(0.0, d.sweet - S) * 1.5,
        "디저트_단맛": (d.main_ingredient == "디저트") * (S - 0.5) * 1.2,
        "비린맛_충돌": -d.fishy * max(0, T - 0.2) * 2.5,
        "해산물_산미": sea * (A - 0.5) * 1.0,
        "무게감_매칭": 0.35 - abs(d.intensity - B) * 1.2,
        "짠맛_대비": d.salty * (0.6 * S + 0.4 * A - 0.45) * 0.8,
        "감칠맛_누룩": d.umami * (N - 0.3) * 0.7,
        "감칠맛_타닌충돌": -d.umami * max(0, T - 0.4) * 0.4 * (red == 0),
        "붉은고기_타닌": red * (0.5 + 0.5 * d.fatty) * (T - 0.4) * 2.2,
        "누룩_유제품충돌": -((d.cuisine == "양식") or d.main_ingredient in ("유제품", "디저트")) * max(0, N - 0.4) * 1.2,
        "산미_매칭": d.sour * (A - 0.5) * 1.0,
        "전통_조합": (d.cooking_method == "부침") * mak * 0.5 + (d.cuisine == "한식") * trad * 0.15,
        "와인_치즈": (d.main_ingredient == "유제품") * wine * 0.3,
        "고도수_기름": d.fatty * alc * 0.5,
        "고도수_부담": -(alc > 0.5) * (1 - d.intensity) * 0.4,
    }


pair_rows = []
for _, d in dishes.iterrows():
    for _, p in products.iterrows():
        cb = pair_contrib(d, p)
        pair_rows.append(dict(dish_id=d.dish_id, product_id=p.product_id, raw=sum(cb.values()), **{f"c_{k}": v for k, v in cb.items()}))
pairs = pd.DataFrame(pair_rows)
z = (pairs.raw - pairs.raw.mean()) / pairs.raw.std()
pairs["true_pair_score"] = np.clip(3.0 + 0.9 * z, 1, 5).round(3)
ccols = [c for c in pairs.columns if c.startswith("c_")]


def top_reasons(row, sign, n=2):
    vals = row[ccols].astype(float)
    vals = vals[vals > 0.05] if sign == "+" else vals[vals < -0.05]
    vals = vals.sort_values(ascending=(sign == "-"))
    return ";".join(REASON_TEXT[k[2:]][1] for k in vals.index[:n])


pairs["true_pos_reasons"] = pairs.apply(lambda r: top_reasons(r, "+"), axis=1)
pairs["true_neg_reasons"] = pairs.apply(lambda r: top_reasons(r, "-"), axis=1)
pair_truth = pairs[["dish_id", "product_id", "true_pair_score", "true_pos_reasons", "true_neg_reasons"] + ccols].round(4)

# 전문가·점주·직원 평가 (전체 3,600쌍 중 45%만 평가됨)
RATERS = ([("R_SOM1", "소믈리에", 0.35, 0.0, 0.0), ("R_SOM2", "소믈리에", 0.40, -0.1, 0.0)] +
          [("R_OWN1", "점주", 0.55, 0.1, 0.3), ("R_OWN2", "점주", 0.55, 0.0, 0.0)] +
          [(f"R_STF{i}", "홀직원", 0.85, 0.2, 0.0) for i in range(1, 5)])
rating_rows = []
sel = pairs.sample(frac=0.45, random_state=SEED)
for _, r in sel.iterrows():
    k = rng.choice([1, 1, 2, 2, 3])
    for ri in rng.choice(len(RATERS), k, replace=False):
        rid, role, sd, bias, mak_bias = RATERS[ri]
        is_mak = PROD.loc[r.product_id, "group"] == "막걸리"
        s = r.true_pair_score + bias + mak_bias * is_mak + rng.normal(0, sd)
        rating = int(np.clip(np.round(s), 1, 5))
        comment = (r.true_pos_reasons.split(";")[0] if rating >= 4 and r.true_pos_reasons else
                   r.true_neg_reasons.split(";")[0] if rating <= 2 and r.true_neg_reasons else "")
        rating_rows.append(dict(dish_id=r.dish_id, product_id=r.product_id, rater_id=rid, rater_role=role,
                                rating_1to5=rating, comment=comment))
ratings = pd.DataFrame(rating_rows)

# 주문 로그 (암묵적 피드백): 2026-10-01 ~ 2026-12-04
NO = 6000
ord_days = rng.integers(ND - 65, ND, NO)
ord_h = ord_days * 24 + rng.choice([17, 18, 19, 20, 21, 22, 23], NO, p=[.06, .14, .22, .22, .18, .12, .06])
dish_pop = rng.dirichlet(np.ones(60) * 0.8)
score_mat = pairs.pivot(index="dish_id", columns="product_id", values="true_pair_score").loc[dishes.dish_id, products.product_id].values
P_S = products.sweetness.values
P_PRICE = products.price_bottle.values
P_GROUP = products.group.values
NP = len(products)
order_rows = []
for o in range(NO):
    di = rng.choice(len(dishes), p=dish_pop)
    sweet_pref = rng.choice(["낮음", "보통", "높음"], p=[.35, .4, .25])
    type_pref = rng.choice(["막걸리", "전통주", "와인", "맥주", "상관없음"], p=[.22, .13, .27, .13, .25])
    budget = int(rng.choice([30000, 50000, 80000, 150000], p=[.3, .35, .25, .1]))
    policy = rng.choice(["추천없음", "직원추천", "무작위탐색"], p=[.4, .35, .25])
    if policy == "직원추천":  # 직원은 인기·저가 위주로 고름 (편향된 로깅 정책)
        w = np.exp(-P_PRICE / 40000) * (1 + (P_GROUP == "막걸리"))
        shown = rng.choice(NP, 3, replace=False, p=w / w.sum())
    elif policy == "무작위탐색":
        shown = rng.choice(NP, 3, replace=False)
    else:
        shown = np.array([], int)
    sp = {"낮음": -1, "보통": 0, "높음": 1}[sweet_pref]
    u = (1.3 * score_mat[di] + 0.35 * sp * (P_S - 3) + 0.8 * ((P_GROUP == type_pref) | (type_pref == "상관없음"))
         - 1.5 * (P_PRICE > budget) + rng.gumbel(0, 1, NP))
    u[shown] += 0.8
    ch = int(np.argmax(u))
    sat = int(np.clip(np.round(score_mat[di, ch] + 0.3 * sp * (P_S[ch] - 3) / 2 + rng.normal(0, 0.6)), 1, 5))
    order_rows.append(dict(order_id=f"O{o + 1:05d}", order_ts=TS[0] + pd.Timedelta(hours=int(ord_h[o]), minutes=int(rng.integers(0, 60))),
                           dish_id=dishes.dish_id[di], party_size=int(rng.integers(1, 6)), sweet_pref=sweet_pref,
                           drink_type_pref=type_pref, budget_krw=budget, rec_policy=policy,
                           shown_product_ids=";".join(products.product_id[shown]), chosen_product_id=products.product_id[ch],
                           accepted_recommendation=bool(ch in shown),
                           satisfaction_1to5=(sat if rng.random() < 0.4 else np.nan)))
orders = pd.DataFrame(order_rows).sort_values("order_ts")

# ----------------------------------------------------------------------------
# 8. 저장
# ----------------------------------------------------------------------------
zones_df = pd.DataFrame([dict(zone_id=z, zone_name=c["name"], zone_type=c["kind"], setpoint_c=c.get("set", np.nan),
                              positions=";".join(c["positions"]), sensor_note=("센서 -0.8℃ 보정오차" if c["bias"] else ""))
                         for z, c in ZONES.items()])
events_df = pd.DataFrame([dict(zone_id=z, start=a, end=b, event_type=t, description=s) for z, a, b, t, s in EVENTS])

bottles_out = bottles[["bottle_id", "product_id", "category", "box_id", "box_slot", "arrival_ts", "current_zone",
                       "current_position", "opened_ts", "open_reason"]]
boxes_out = boxes.drop(columns=["arrival_h", "_cold_fail"])


def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8-sig")
    print(f"{name:32s} {len(df):>8,d} rows")


save(products, "products.csv")
save(zones_df, "storage_zones.csv")
save(events_df, "storage_events.csv")
save(sensor, "zone_sensor_hourly.csv")
save(boxes_out, "boxes.csv")
save(transit, "transit_sensor_hourly.csv")
save(bottles_out, "bottles.csv")
save(locs, "bottle_location_history.csv")
save(scans, "bottle_scans.csv")
save(insp, "inspections.csv")
save(daily, "bottle_daily.csv")
save(truth, "truth_bottles.csv")
save(dishes, "dishes.csv")
save(ratings, "pairing_ratings.csv")
save(orders, "orders.csv")
save(pair_truth, "truth_pairs.csv")
