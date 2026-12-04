#!/usr/bin/env python3
"""BottleTAB ③ 품질 변화 예측(딥러닝)용 대규모 가상 데이터 v3 (실제 기온 + 실제 냉장고 패턴, 1년).

v3에서 바뀐 점 (v2 대비)
- 기간: 2025-11-29 ~ 2026-11-28 (365일, 1시간 간격). 계절이 한 바퀴 돌도록
- 바깥 기온: 수식으로 지어낸 값 대신 **실제 기온** (Open-Meteo 과거 날씨, 8개 지역, fetch_openmeteo.py)
  폭염 이벤트도 지어낸 날짜 대신 실제 기온에서 '일 최고 33℃ 이상(기상청 폭염 기준)'인 날로 정함
- 냉장고(막걸리·쇼케이스·맥주 냉장고): **방콕 가정 냉장고 123대 실측**(build_fridge_patterns.py)에서
    · 냉장고마다 다른 평균 온도 차이(실측 가운데칸 평균 - 중앙값)를 설정온도에 더함 (0.5℃ 아래로는 안 내려가게)
    · 문칸이 가운데칸보다 따뜻한 정도를 실측 분포에서 뽑음 (0~8℃로 자름)
    · 시간별 작은 흔들림을 지어낸 잡음 대신 실측 흔들림(1시간 평균 - 냉장고 평균)을 이어 붙여 씀
    · 냉장고 안 습도 기준값도 실측 분포에서 뽑음
  와인셀러는 가정 냉장고와 달라서 v2 방식 유지
- 1년 동안 들어왔다 **팔려 나간 병**도 기록 (예전 입고 박스마다 3병씩 추적). 병마다 exit_ts(판매 시각) / 아직 재고면 비어 있음
  -> 여름에 들어온 병, 겨울에 들어온 병이 모두 생김
- 사고(정전·문 열림·설정 오류 등) 빈도는 기간이 길어진 만큼 비례해서 늘림 (하루당 빈도는 v2와 같음)

아래는 v2 설명 그대로.

v1과 다른 점
- 매장 여러 곳(9가지 업종), 주류 22종류 / 상품 약 440개, 상품별 재고 수량이 1병~100병 이상으로 제각각
- 박스 크기도 주종별로 다름 (막걸리 12·20, 와인 6·12, 맥주 24, 희석식소주 20 ...)
- 기간: 2026-06-01 ~ 2026-12-04 (187일, 여름 폭염 포함)
- 매장마다 냉장고 성능·직원 실수 빈도·사고(정전, 문 열림, 설정 오류, 컴프레서 서서히 고장)가 다름
- 상품마다 유통기한·온도민감도(Q10) 개별 편차. 탁주 유통기한은 zzann 실측 분포(30~150일)를 따름
- 매장 단위 train/val/test 분할 열 제공 (처음 보는 매장 일반화)

실행:  python3 generate_quality_v3.py            (기본 목표 150,000병 ≈ 매장 95곳)
       python3 generate_quality_v3.py --target 5000   (빠른 테스트)
출력:  data_v3/  (작은 표는 CSV, 큰 표는 parquet 폴더: pd.read_parquet("data_v3/bottle_daily"))
"""
import argparse
import os
import shutil
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "data_v3")
EXT = os.path.join(ROOT, "external")
SEED = 20261204

START = pd.Timestamp("2025-11-29 00:00")
ND = 365
EV_SCALE = ND / 187   # v2(187일) 대비 사고 빈도 배율
H = ND * 24
FUT_DAYS = 60
FUT_H = FUT_DAYS * 24
TS = pd.date_range(START, periods=H, freq="h")
HOD = np.arange(H) % 24
DOW = np.asarray(TS.dayofweek)
DOY = np.asarray(TS.dayofyear)
DATES = pd.date_range(START, periods=ND, freq="D")
Q_CAUTION, Q_DANGER = 0.70, 0.45


def state_of(q):
    return np.where(q >= Q_CAUTION, "정상", np.where(q >= Q_DANGER, "주의", "위험"))


# ============================================================================
# 주류 종류 22개
#   shelf: 권장온도에서 미개봉 품질 0.70 도달 일수(후보 중 상품별로 선택), roles: 보관 구역 선호
# ============================================================================
def C(**k):
    base = dict(Tref=10, shelf=[365], Q10=2.0, Tcrit=28, k_heat=0.0002, open_days=14, open_p=0.05, light=0.2,
                cold=False, cold_fail=0.08, transit=(8, 48), window=120, box=[12], abv=(10, 15), tca=0.0,
                leak=0.008, overferm=0.0, color=0.5, cork=False, gas=False, ta=False, styles=["기본"])
    base.update(k)
    return base


CATS = {
    "생막걸리": C(group="막걸리", Tref=4, shelf=[30, 30, 45, 60, 60, 90], Q10=3.0, Tcrit=10, k_heat=0.0008, open_days=3,
              open_p=0.02, cold=True, cold_fail=0.15, transit=(4, 30), window=25, box=[12, 20], abv=(6, 9),
              overferm=0.015, color=0.4, gas=True, ta=True, roles={"COLD": .6, "SHOW": .3, "BEER": .05, "SHELF": .05},
              styles=["생막걸리", "생탁주", "쌀 생막걸리", "유기농 생막걸리", "밤 생막걸리", "유자 생막걸리", "찹쌀 생막걸리",
                      "고구마 생막걸리", "옥수수 생막걸리", "흑미 생막걸리", "드라이 생막걸리", "스파클링 생막걸리", "땅콩 생막걸리",
                      "단호박 생막걸리", "딸기 생막걸리", "복숭아 생막걸리", "허브 생막걸리", "누룩 생막걸리", "청주 섞은 막걸리",
                      "무감미료 생막걸리"]),
    "프리미엄 생막걸리": C(group="막걸리", Tref=4, shelf=[45, 60, 90, 150], Q10=2.8, Tcrit=10, k_heat=0.0007, open_days=4,
                     open_p=0.04, cold=True, cold_fail=0.12, transit=(4, 36), window=40, box=[6, 12], abv=(10, 15),
                     overferm=0.012, color=0.4, gas=True, ta=True, roles={"COLD": .6, "SHOW": .35, "SHELF": .05},
                     styles=["12도 탁주", "15도 탁주", "삼양주 탁주", "이양주 탁주", "고도수 생막걸리", "잣 탁주", "쑥 탁주",
                             "흑미 탁주", "찹쌀 탁주", "드라이 탁주", "스파클링 탁주", "허브 탁주"]),
    "살균막걸리": C(group="막걸리", Tref=8, shelf=[180, 270, 365], Q10=2.0, Tcrit=25, open_days=4, open_p=0.03,
               transit=(8, 48), window=60, box=[12, 20], abv=(5, 8), color=0.4, gas=True, ta=True,
               roles={"COLD": .3, "SHOW": .3, "BEER": .2, "SHELF": .2},
               styles=["살균 막걸리", "쌀 막걸리", "단호박 막걸리", "바나나 막걸리", "잣 막걸리", "알밤 막걸리", "캔 막걸리",
                       "생강 막걸리", "인삼 막걸리", "옥수수 막걸리"]),
    "약주·청주": C(group="전통주", Tref=8, shelf=[180, 270, 365], Q10=2.2, Tcrit=25, k_heat=0.0003, open_days=14, open_p=0.08,
               light=0.3, window=100, box=[6, 12], abv=(12, 18), color=0.9, roles={"SHOW": .45, "COLD": .2, "SHELF": .25, "WARE": .1},
               styles=["약주", "청주", "국화 약주", "찹쌀 청주", "솔잎 약주", "과하주", "백일주", "연잎 약주", "오미자 약주",
                       "삼양주 약주", "감홍 약주", "쌀 청주"]),
    "증류식소주": C(group="전통주", Tref=15, shelf=[3000], Q10=1.5, Tcrit=35, k_heat=0.00005, open_days=60, open_p=0.12,
               light=0.05, window=150, box=[6, 12], abv=(22, 53), color=0.1, roles={"SHELF": .5, "BACK": .2, "WARE": .2, "SHOW": .1},
               styles=["증류식 소주 25", "증류식 소주 41", "오크숙성 소주", "쌀 소주", "보리 소주", "고구마 소주", "감자 소주",
                       "옹기숙성 소주", "53도 소주", "30도 소주"]),
    "희석식소주": C(group="소주·맥주", Tref=10, shelf=[5000], Q10=1.3, Tcrit=40, k_heat=0.0, open_days=30, open_p=0.01,
               light=0.05, window=30, box=[20], abv=(16, 17), color=0.05, roles={"BEER": .5, "SHOW": .3, "WARE": .2},
               styles=["희석식 소주 A", "희석식 소주 B", "희석식 소주 C", "희석식 소주 D", "희석식 소주 E", "과일 소주"]),
    "과실주·한국와인": C(group="전통주", Tref=12, shelf=[365, 1095, 1460], Q10=2.0, Tcrit=28, open_days=10, open_p=0.06,
                   light=0.3, window=150, box=[6, 12], abv=(8, 16), color=0.6, cork=True, tca=0.005,
                   roles={"SHOW": .4, "SHELF": .3, "CELW": .15, "WARE": .15},
                   styles=["복분자주", "사과 와인", "오미자 스파클링", "매실주", "머루 와인", "캠벨 와인", "포도 화이트", "감 와인",
                           "블루베리 와인", "배 와인", "산딸기주", "청수 화이트"]),
    "레드와인": C(group="와인", Tref=14, shelf=[1000, 1500, 2500], Q10=2.5, Tcrit=28, k_heat=0.001, open_days=4, open_p=0.08,
              light=0.1, transit=(12, 72), window=180, box=[6, 12], abv=(12.5, 15), tca=0.025, leak=0.01, color=0.5, cork=True,
              roles={"CELR": .65, "SHELF": .15, "WARE": .2},
              styles=["카베르네 소비뇽", "피노 누아", "메를로", "시라", "템프라니요", "산지오베제", "말벡", "그르나슈", "네비올로",
                      "진판델", "카르메네르", "보르도 블렌드", "론 블렌드", "투리가 나시오날", "바르베라", "가메"]),
    "화이트와인": C(group="와인", Tref=10, shelf=[500, 700, 1000], Q10=2.5, Tcrit=26, k_heat=0.001, open_days=4, open_p=0.08,
               light=0.5, transit=(12, 72), window=180, box=[6, 12], abv=(11, 13.5), tca=0.025, leak=0.01, color=1.0, cork=True,
               roles={"CELW": .6, "SHOW": .3, "WARE": .1},
               styles=["소비뇽 블랑", "샤르도네", "리슬링", "피노 그리지오", "알바리뇨", "슈냉 블랑", "게뷔르츠트라미너",
                       "비오니에", "그뤼너 펠트리너", "세미용", "샤블리 스타일", "오크 샤르도네"]),
    "스파클링·샴페인": C(group="와인", Tref=8, shelf=[400, 500, 900], Q10=2.5, Tcrit=26, k_heat=0.001, open_days=1.5,
                    open_p=0.05, light=0.5, transit=(12, 72), window=150, box=[6], abv=(10.5, 12.5), tca=0.015, color=0.7,
                    cork=True, roles={"CELW": .6, "SHOW": .3, "WARE": .1},
                    styles=["브뤼", "엑스트라 브뤼", "블랑 드 블랑", "스파클링 로제", "크레망 스타일", "프로세코 스타일",
                            "카바 스타일", "모스카토 스파클링"]),
    "내추럴와인": C(group="와인", Tref=12, shelf=[200, 300, 400], Q10=2.8, Tcrit=24, k_heat=0.0015, open_days=3, open_p=0.1,
               light=0.4, transit=(12, 72), window=150, box=[6, 12], abv=(10, 12.5), tca=0.02, leak=0.012, color=0.8,
               cork=True, roles={"CELW": .4, "CELR": .4, "WARE": .2},
               styles=["펫낫", "오렌지 와인", "내추럴 레드", "내추럴 화이트", "글루글루 레드", "스킨 컨택트", "내추럴 로제", "논필터 화이트"]),
    "로제와인": C(group="와인", Tref=10, shelf=[400, 500], Q10=2.5, Tcrit=26, k_heat=0.001, open_days=4, open_p=0.06,
              light=0.5, transit=(12, 72), window=150, box=[6, 12], abv=(11, 13), tca=0.02, color=0.9, cork=True,
              roles={"CELW": .5, "SHOW": .3, "WARE": .2},
              styles=["프로방스 스타일 로제", "그르나슈 로제", "피노 누아 로제", "산지오베제 로제", "시라 로제", "템프라니요 로제"]),
    "주정강화와인": C(group="와인", Tref=14, shelf=[2000, 3000], Q10=1.8, Tcrit=30, k_heat=0.0004, open_days=30, open_p=0.15,
                light=0.1, transit=(12, 72), window=180, box=[6], abv=(17, 20.5), tca=0.01, color=0.3, cork=True,
                roles={"CELR": .4, "BACK": .4, "SHELF": .2}, styles=["루비 포트", "토니 포트", "피노 셰리", "올로로소 셰리", "마데이라", "마르살라"]),
    "디저트와인": C(group="와인", Tref=10, shelf=[1000, 1500], Q10=2.0, Tcrit=28, k_heat=0.0006, open_days=14, open_p=0.1,
               light=0.3, transit=(12, 72), window=180, box=[6, 12], abv=(9, 14), tca=0.01, color=0.6, cork=True,
               roles={"CELW": .6, "SHOW": .2, "BACK": .2}, styles=["소테른 스타일", "아이스와인", "토카이 스타일", "레이트 하비스트", "모스카토 다스티 스타일"]),
    "사케": C(group="사케", Tref=8, shelf=[270, 365], Q10=2.5, Tcrit=25, k_heat=0.0005, open_days=7, open_p=0.12, light=0.6,
            window=90, box=[6, 12], abv=(14, 17), color=0.9, roles={"COLD": .4, "SHOW": .4, "SHELF": .2},
            styles=["준마이", "준마이 긴죠", "준마이 다이긴죠", "혼조조", "긴죠", "다이긴죠", "니고리", "야마하이 준마이",
                    "기모토", "타루자케"]),
    "생사케": C(group="사케", Tref=5, shelf=[45, 60, 90], Q10=3.0, Tcrit=12, k_heat=0.0008, open_days=4, open_p=0.08, light=0.6,
             cold=True, cold_fail=0.1, transit=(12, 60), window=45, box=[6, 12], abv=(15, 18), color=0.9,
             roles={"COLD": .7, "SHOW": .3}, styles=["나마자케", "나마 준마이", "나마 긴죠", "아라바시리", "시보리타테", "나마 니고리"]),
    "수제맥주": C(group="소주·맥주", Tref=4, shelf=[60, 90, 120], Q10=2.8, Tcrit=20, k_heat=0.0006, open_days=0.2, open_p=0.0,
              light=0.7, cold=True, cold_fail=0.1, transit=(6, 48), window=45, box=[24], abv=(4.5, 9), color=0.5,
              roles={"BEER": .7, "COLD": .2, "WARE": .1},
              styles=["IPA", "헤이지 IPA", "페일 에일", "스타우트", "포터", "세종", "바이젠", "사워 에일", "더블 IPA", "골든 에일",
                      "필스너", "고제", "벨지안 트리펠", "앰버 에일"]),
    "라거 병맥주": C(group="소주·맥주", Tref=6, shelf=[270, 365], Q10=2.0, Tcrit=30, k_heat=0.0002, open_days=0.2, open_p=0.0,
                light=0.5, transit=(8, 48), window=40, box=[24], abv=(4, 5.5), color=0.3, roles={"BEER": .7, "SHOW": .2, "WARE": .1},
                styles=["국산 라거 A", "국산 라거 B", "수입 라거 A", "수입 라거 B", "수입 라거 C", "흑맥주", "밀맥주", "라이트 라거"]),
    "위스키": C(group="증류주", Tref=18, shelf=[20000], Q10=1.2, Tcrit=40, k_heat=0.0, open_days=365, open_p=0.35, light=0.02,
             window=180, box=[6], abv=(40, 58), color=0.05, roles={"BACK": .7, "SHELF": .2, "WARE": .1},
             styles=["싱글몰트 12년", "싱글몰트 15년", "싱글몰트 18년", "블렌디드", "버번", "라이 위스키", "아이리시", "재패니즈",
                     "피티드 싱글몰트", "셰리캐스크 싱글몰트", "캐스크 스트렝스", "테네시"]),
    "진·보드카·럼": C(group="증류주", Tref=18, shelf=[20000], Q10=1.2, Tcrit=40, k_heat=0.0, open_days=365, open_p=0.3,
                  light=0.02, window=180, box=[6, 12], abv=(37.5, 47), color=0.05, roles={"BACK": .7, "SHELF": .2, "WARE": .1},
                  styles=["런던 드라이 진", "크래프트 진", "보드카", "화이트 럼", "다크 럼", "테킬라 블랑코", "테킬라 레포사도", "메스칼"]),
    "크림 리큐르": C(group="리큐르", Tref=10, shelf=[450, 540, 720], Q10=2.5, Tcrit=25, k_heat=0.0004, open_days=180,
                open_p=0.25, light=0.2, window=150, box=[6, 12], abv=(15, 17), color=0.3, roles={"BACK": .5, "SHOW": .3, "SHELF": .2},
                styles=["아이리시 크림", "커피 크림 리큐르", "초콜릿 크림 리큐르", "바닐라 크림 리큐르"]),
    "일반 리큐르": C(group="리큐르", Tref=18, shelf=[3000], Q10=1.4, Tcrit=35, k_heat=0.00005, open_days=365, open_p=0.25,
                light=0.1, window=180, box=[6, 12], abv=(15, 40), color=0.3, roles={"BACK": .6, "SHELF": .3, "WARE": .1},
                styles=["오렌지 리큐르", "허브 리큐르", "커피 리큐르", "아마레토", "복숭아 리큐르", "유자 리큐르", "매실 리큐르",
                        "멜론 리큐르", "카시스 리큐르", "베르무트 로쏘", "베르무트 비앙코", "비터"]),
}
CAT_NAMES = list(CATS)

# 보관 구역 역할 템플릿: kind, 설정온도(평균, 편차), positions: (오프셋, 문민감도)
ROLE = {
    "COLD": dict(name="막걸리·사케 전용 냉장고", kind="fridge", set=(3.5, 0.8), door=1.0, lux=0,
                 pos={"back": (0.0, .5), "middle": (0.4, 1.0), "front": (0.9, 1.5), "door": (2.0, 2.5)}),
    "SHOW": dict(name="쇼케이스 냉장고(유리문·조명)", kind="fridge", set=(5.0, 1.2), door=1.3, lux=400,
                 pos={"back": (0.0, .5), "middle": (0.5, 1.0), "front": (1.2, 1.5), "door": (2.5, 2.5)}),
    "BEER": dict(name="맥주·소주 냉장고", kind="fridge", set=(4.0, 1.0), door=1.6, lux=200,
                 pos={"back": (0.0, .5), "middle": (0.5, 1.0), "front": (1.0, 1.5), "door": (2.2, 2.5)}),
    "CELW": dict(name="와인셀러(화이트·스파클링)", kind="fridge", set=(9.0, 1.2), door=0.5, lux=0,
                 pos={"lower": (0.0, .5), "middle": (0.6, 1.0), "upper": (1.3, 1.2)}),
    "CELR": dict(name="와인셀러(레드)", kind="fridge", set=(14.0, 1.2), door=0.4, lux=0,
                 pos={"lower": (0.0, .5), "middle": (0.5, 1.0), "upper": (1.0, 1.2)}),
    "SHELF": dict(name="홀 진열선반(상온)", kind="ambient", amb="indoor", lux=500,
                  pos={"lower": (0.0, 0), "middle": (0.8, 0), "upper": (1.8, 0)}),
    "BACK": dict(name="백바 선반(조명)", kind="ambient", amb="indoor", lux=700, extra=1.5,
                 pos={"lower": (0.0, 0), "middle": (0.8, 0), "upper": (2.0, 0)}),
    "WARE": dict(name="창고(상온)", kind="ambient", amb="warehouse", lux=0,
                 pos={"floor": (-0.5, 0), "rack": (0.5, 0), "top": (1.5, 0)}),
}
FALLBACK = {"COLD": ["SHOW", "BEER"], "SHOW": ["COLD", "BEER"], "BEER": ["SHOW", "COLD"], "CELW": ["SHOW", "CELR", "COLD"],
            "CELR": ["CELW", "SHELF"], "SHELF": ["BACK", "WARE"], "BACK": ["SHELF", "WARE"], "WARE": ["SHELF", "BACK"]}

# 업종
STYPES = {
    "전집·막걸리주점": dict(p=.13, w={"생막걸리": .35, "프리미엄 생막걸리": .08, "살균막걸리": .2, "희석식소주": .15, "라거 병맥주": .1,
                                  "약주·청주": .06, "과실주·한국와인": .06}, n=(10, 25), roles=["COLD", "BEER", "SHOW", "SHELF", "WARE"], hours="dinner"),
    "생막걸리 전문점": dict(p=.12, w={"생막걸리": .4, "프리미엄 생막걸리": .25, "살균막걸리": .08, "약주·청주": .1, "증류식소주": .07,
                                "과실주·한국와인": .05, "희석식소주": .05}, n=(25, 55), roles=["COLD", "COLD", "SHOW", "SHELF", "WARE"], hours="dinner"),
    "전통주 다이닝": dict(p=.12, w={"생막걸리": .15, "프리미엄 생막걸리": .12, "약주·청주": .2, "증류식소주": .2, "과실주·한국와인": .13,
                               "살균막걸리": .05, "레드와인": .05, "화이트와인": .05, "희석식소주": .05},
                    n=(35, 70), roles=["COLD", "SHOW", "CELW", "SHELF", "WARE"], hours="lunch_dinner"),
    "캐주얼 와인바": dict(p=.14, w={"레드와인": .3, "화이트와인": .22, "스파클링·샴페인": .13, "로제와인": .08, "내추럴와인": .06,
                               "주정강화와인": .04, "디저트와인": .04, "일반 리큐르": .04, "라거 병맥주": .04, "위스키": .05},
                    n=(35, 80), roles=["CELR", "CELW", "SHOW", "BACK", "WARE"], hours="dinner"),
    "내추럴 와인바": dict(p=.08, w={"내추럴와인": .5, "레드와인": .1, "화이트와인": .1, "스파클링·샴페인": .1, "로제와인": .06,
                               "사케": .05, "수제맥주": .05, "과실주·한국와인": .04}, n=(25, 55), roles=["CELW", "CELR", "SHOW", "SHELF", "WARE"],
                    hours="dinner"),
    "이자카야": dict(p=.12, w={"사케": .3, "생사케": .1, "라거 병맥주": .15, "위스키": .12, "증류식소주": .08, "일반 리큐르": .1,
                            "희석식소주": .07, "과실주·한국와인": .08}, n=(20, 45), roles=["COLD", "SHOW", "BEER", "BACK", "WARE"], hours="dinner"),
    "수제맥주 펍": dict(p=.1, w={"수제맥주": .6, "라거 병맥주": .18, "위스키": .07, "진·보드카·럼": .05, "일반 리큐르": .05,
                              "스파클링·샴페인": .05}, n=(20, 55), roles=["BEER", "BEER", "COLD", "SHELF", "WARE"], hours="bar"),
    "위스키·칵테일바": dict(p=.09, w={"위스키": .4, "진·보드카·럼": .2, "일반 리큐르": .15, "크림 리큐르": .07, "주정강화와인": .05,
                                 "스파클링·샴페인": .05, "라거 병맥주": .04, "디저트와인": .04}, n=(40, 110), roles=["BACK", "SHOW", "BEER", "WARE"],
                      hours="bar"),
    "한식 포차": dict(p=.1, w={"희석식소주": .4, "라거 병맥주": .25, "생막걸리": .15, "살균막걸리": .12, "과실주·한국와인": .08},
                  n=(8, 18), roles=["BEER", "SHOW", "SHELF", "WARE"], hours="dinner"),
}
REGIONS = {"서울": 0.0, "경기": -0.5, "인천": -0.3, "부산": 1.0, "대구": 1.2, "광주": 0.8, "대전": 0.3, "제주": 1.5}


# ============================================================================
# 상품 카탈로그
# ============================================================================
def build_catalog(rng):
    prefixes = ["해담", "들녘", "솔내음", "달빛", "한결", "가람", "소백", "청명", "별빛", "온새미", "미리내", "늘봄", "다솜", "해오름",
                "은하수", "바람결", "산들", "보름", "노을", "윤슬", "새벽", "고운", "초록", "하늬", "여울", "도담", "아라", "마루",
                "누리", "푸름", "한빛", "단비", "이슬", "봄내", "청솔", "물결", "구름", "다온", "라온", "시나브로", "그린", "온달"]
    estates = ["Colline", "Bodega", "Weingut", "Domaine", "Tenuta", "Quinta", "Clos", "Valle", "Maison", "Cantina", "Château", "Mas"]
    words = ["Aurea", "Sereno", "Lindtal", "Belvent", "Ombra", "Claro", "Marnier", "Serra", "Ferrand", "Lumi", "Silex", "Azul",
             "Pradel", "Sonnhof", "Altamar", "Lune", "Viva", "Fiora", "Cigales", "Alto", "Aubert", "Orme", "Ridge", "Hollow"]
    jp = ["月光", "雪峰", "朝霧", "白波", "清流", "風花", "山桜", "星見", "春霞", "瑞穂", "千鳥", "秋晴"]
    en = ["Copper", "Harbor", "Oak & Ash", "Ninefold", "Blue Fern", "Iron Gate", "Driftwood", "Tall Pine", "Red Fox", "Sixpence"]
    rows, pid = [], 0
    for cat, c in CATS.items():
        for style in c["styles"]:
            for _ in range(int(rng.integers(1, 3))):          # 스타일마다 1~2개 상품
                pid += 1
                g = c["group"]
                if g == "와인":
                    name = f"{rng.choice(estates)} {rng.choice(words)} {style}"
                elif g == "사케":
                    name = f"{rng.choice(jp)} {style}"
                elif g in ("증류주", "리큐르") or cat in ("수제맥주",):
                    name = f"{rng.choice(en)} {style}"
                else:
                    name = f"{rng.choice(prefixes)} {style}"
                shelf = float(rng.choice(c["shelf"])) * float(rng.lognormal(0, 0.15))
                rows.append(dict(
                    product_id=f"G{pid:04d}", product_name=f"{name} #{pid}", category=cat, group=g,
                    abv=round(float(rng.uniform(*c["abv"])) * 2) / 2,
                    rec_temp_c=c["Tref"], shelf_life_days=round(shelf), q10=round(c["Q10"] + float(rng.normal(0, 0.15)), 2),
                    crit_temp_c=round(c["Tcrit"] + float(rng.normal(0, 1)), 1), opened_life_days=c["open_days"],
                    light_sensitivity=round(c["light"] * float(rng.uniform(0.7, 1.3)), 3),
                    defect_rate_mult=round(float(rng.lognormal(0, 0.4)), 3), cold_chain_required=c["cold"],
                    cork_closure=c["cork"], unpasteurized=c["gas"] and cat != "살균막걸리",
                    box_size=int(rng.choice(c["box"])), price_krw=int(rng.integers(3, 30) * 1000 * (3 if g in ("와인", "증류주") else 1)),
                ))
    return pd.DataFrame(rows)


# ============================================================================
# 매장 계획 (병 수를 미리 세서 목표 병 수까지 매장 추가)
# ============================================================================
def plan_store(sid, rng, catalog):
    stype = rng.choice(list(STYPES), p=np.array([v["p"] for v in STYPES.values()]) / sum(v["p"] for v in STYPES.values()))
    t = STYPES[stype]
    n_prod = int(rng.integers(t["n"][0], t["n"][1] + 1))
    cats, w = list(t["w"]), np.array(list(t["w"].values()))
    chosen = []
    for cat in rng.choice(cats, n_prod, p=w / w.sum()):
        pool = catalog[(catalog.category == cat) & (~catalog.product_id.isin(chosen))].product_id.values
        if len(pool):
            chosen.append(str(rng.choice(pool)))
    lines = []
    for pid in chosen:
        p = catalog.set_index("product_id").loc[pid]
        c = CATS[p.category]
        fast = c["window"] <= 45
        n_box = int(rng.integers(1, 4 if fast else 6) + (1 if rng.random() < 0.25 else 0))
        rem_oldest = int(rng.integers(1, p.box_size + 1))
        n_hist = 3 * max(0, ND - c["window"]) / (0.85 * c["window"])   # v3: 예전 박스 추적 병 (대략)
        lines.append(dict(product_id=pid, n_box=n_box, rem_oldest=rem_oldest,
                          n_bottles=int((n_box - 1) * p.box_size + rem_oldest + n_hist)))
    return dict(
        store_id=f"S{sid:03d}", store_type=stype, region=str(rng.choice(list(REGIONS))), hours=t["hours"],
        roles=list(t["roles"]), ac_quality=round(float(rng.uniform(0.15, 0.55)), 3),
        basement_offset=round(float(rng.uniform(-3, 3)), 2), heat_quality=round(float(rng.uniform(0.1, 0.35)), 3), fridge_quality=round(float(rng.uniform(0.6, 1.2)), 3),
        carelessness=round(float(rng.uniform(0.01, 0.12)), 3), does_qc=bool(rng.random() < 0.35),
        closed_monday=bool(rng.random() < 0.4), lines=lines, n_bottles=sum(l["n_bottles"] for l in lines),
        seed=int(rng.integers(0, 2**31 - 1)),
    )


# ============================================================================
# 매장 하나 시뮬레이션 (프로세스별로 실행)
# ============================================================================
def ar1(rng, n, sd, tau):
    a = np.exp(-1 / tau)
    e = rng.normal(0, sd * np.sqrt(1 - a * a), n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x


def load_weather():
    """실제 기온 (Open-Meteo). region -> (시간별 기온 H개, 폭염 여부 H개: 그날 최고기온 33℃ 이상)"""
    w = pd.read_csv(os.path.join(EXT, "openmeteo", "korea_hourly_temp.csv"), parse_dates=["timestamp"])
    out = {}
    for reg, g in w.groupby("region"):
        g = g.set_index("timestamp").reindex(TS)
        t = g.temp_c.interpolate(limit_direction="both").to_numpy()
        dmax = pd.Series(t, index=TS).groupby(TS.normalize()).transform("max").to_numpy()
        out[reg] = (t, dmax >= 33)
    return out


def load_fridges():
    """방콕 냉장고 실측: 냉장고별 특성 표, 냉장고별 1시간 흔들림 목록"""
    d = os.path.join(EXT, "bangkok_fridge")
    prof = pd.read_csv(os.path.join(d, "fridge_profiles.csv"), dtype={"fridge_id": str})
    res = pd.read_csv(os.path.join(d, "fridge_residuals.csv"), dtype={"fridge_id": str})
    blocks = [g.sort_values("hour_idx").resid_c.to_numpy() for _, g in res.groupby("fridge_id")]
    return prof, blocks


WEATHER = load_weather()
FRIDGE_PROF, FRIDGE_BLOCKS = load_fridges()
FR_MED = float(FRIDGE_PROF.ms_mean.median())
HOME_FRIDGE_ROLES = ("COLD", "SHOW", "BEER")   # 가정 냉장고 실측을 쓰는 구역 (와인셀러 제외)


def real_residual(rng, n):
    """실측 냉장고 흔들림 조각을 무작위로 이어 붙여 n시간 만들기"""
    parts, tot = [], 0
    while tot < n:
        b = FRIDGE_BLOCKS[int(rng.integers(len(FRIDGE_BLOCKS)))]
        parts.append(b - b.mean()); tot += len(b)
    return np.concatenate(parts)[:n]


def win_mask(s, e):
    m = np.zeros(H, bool)
    m[max(0, s):min(H, e)] = True
    return m


def base_open_hours(hours):
    """영업 시간대(난방이 제대로 도는 시간) 24칸"""
    m = np.zeros(24, bool)
    if hours == "dinner":
        m[np.r_[15:24, 0]] = True
    elif hours == "lunch_dinner":
        m[10:22] = True
    else:
        m[np.r_[16:24, 0:2]] = True
    return m


def simulate_store(args):
    plan, catalog_records, out_dir = args
    rng = np.random.default_rng(plan["seed"])
    sid = plan["store_id"]
    catalog = pd.DataFrame(catalog_records).set_index("product_id")
    outdoor, heatwave = WEATHER[plan["region"]]   # 실제 기온 (지역 대표 지점)
    ac = plan["ac_quality"]
    # v3: 1년이라 겨울 난방도 필요. 바깥이 22.5℃보다 더우면 에어컨, 21℃보다 추우면 난방 (밤·휴무엔 난방이 약해짐)
    hq = plan["heat_quality"] * np.where(base_open_hours(plan["hours"])[HOD], 1.0, 1.6)
    indoor = np.where(outdoor > 22.5, 22.5 + ac * (outdoor - 22.5), np.where(outdoor < 21, 21 + hq * (outdoor - 21), outdoor))
    indoor = indoor + 1.2 * np.sin(2 * np.pi * (HOD - 14) / 24) + rng.normal(0, 0.25, H)
    warehouse = 0.55 * outdoor + 0.45 * indoor + plan["basement_offset"] + rng.normal(0, 0.3, H)

    # 문 열림 강도
    base = np.zeros(24)
    if plan["hours"] == "dinner":
        base[[15, 16]] = 1.5; base[17], base[18] = 3, 5; base[[19, 20, 21]] = 8; base[[22, 23]] = 6; base[0] = 3
    elif plan["hours"] == "lunch_dinner":
        base[[10, 11]] = 1.5; base[[12, 13]] = 5; base[16] = 1.5; base[[18, 19, 20]] = 7; base[21] = 4
    else:
        base[[16, 17]] = 1.5; base[[19, 20]] = 4; base[[21, 22, 23]] = 8; base[[0, 1]] = 6
    lam = base[HOD] * np.where(np.isin(DOW, [4, 5]), 1.4, 1.0) * np.where((DOW == 0) & plan["closed_monday"], 0, 1)
    shop_on = base[HOD] > 0

    # ---- 구역 생성
    zones, events = [], []
    counts = {}
    for role in plan["roles"]:
        counts[role] = counts.get(role, 0) + 1
        zid = f"{sid}_Z{len(zones) + 1}"
        r = ROLE[role]
        z = dict(zone_id=zid, store_id=sid, role=role, zone_name=r["name"] + (f" {counts[role]}" if counts[role] > 1 else ""),
                 kind=r["kind"], positions=list(r["pos"]))
        if r["kind"] == "fridge":
            fq = plan["fridge_quality"] * float(rng.uniform(0.85, 1.15))
            z.update(alpha=0.42 * fq, leak=0.015 / fq, gain=0.05 * r["door"] / fq, bias=round(float(rng.normal(0, 0.4)), 2))
            if role in HOME_FRIDGE_ROLES:   # 실측 냉장고 한 대를 골라 그 특성을 씀
                fr = FRIDGE_PROF.iloc[int(rng.integers(len(FRIDGE_PROF)))]
                z.update(set=round(max(0.5, r["set"][0] + float(fr.ms_mean) - FR_MED), 2),
                         door_off=float(np.clip(fr.door_minus_ms, 0, 8)), rh_base=float(fr.rh_ms_mean), ref_fridge=f"BKK_{fr.fridge_id}")
            else:
                z.update(set=round(float(rng.normal(*r["set"])), 2), door_off=None, rh_base=62.0, ref_fridge="")
        else:
            z.update(set=np.nan, bias=round(float(rng.normal(0, 0.2)), 2))
        zones.append(z)

    def add_event(zid, s, e, typ, desc):
        events.append(dict(store_id=sid, zone_id=zid, start=TS[0] + pd.Timedelta(hours=int(s)),
                           end=TS[0] + pd.Timedelta(hours=int(min(e, H))), event_type=typ, description=desc))

    fridge_ids = [z["zone_id"] for z in zones if z["kind"] == "fridge"]
    ev_by_zone = {z: [] for z in fridge_ids}
    for zid in fridge_ids:
        for _ in range(rng.poisson(0.35 * EV_SCALE)):
            s = int(rng.integers(0, H - 48)); d = int(rng.integers(4, 30))
            ev_by_zone[zid].append(("power_off", s, s + d)); add_event(zid, s, s + d, "power_off", f"냉장 정지 {d}시간")
        for _ in range(rng.poisson(0.8 * EV_SCALE)):
            day = int(rng.integers(0, ND - 1)); s = day * 24 + 1; d = int(rng.integers(2, 9))
            ev_by_zone[zid].append(("door_ajar", s, s + d)); add_event(zid, s, s + d, "door_ajar", f"마감 후 문 덜 닫힘 {d}시간")
        for _ in range(rng.poisson(0.25 * EV_SCALE)):
            s = int(rng.integers(0, H - 48)); d = int(rng.integers(24, 120)); up = float(rng.uniform(4, 9))
            ev_by_zone[zid].append(("setpoint", s, s + d, up)); add_event(zid, s, s + d, "setpoint", f"설정온도 +{up:.1f}℃ 오류 {d // 24}일")
        if rng.random() < 1 - (1 - 0.12) ** EV_SCALE:
            s = int(rng.integers(0, H - 24 * 21)); d = int(rng.integers(24 * 14, 24 * 35))
            ev_by_zone[zid].append(("degrade", s, s + d)); add_event(zid, s, s + d, "compressor_degrade", f"컴프레서 성능 저하 {d // 24}일 후 수리")
    if rng.random() < 1 - (1 - 0.3) ** EV_SCALE and fridge_ids:
        s = int(rng.integers(0, H - 24)); d = int(rng.integers(3, 16))
        for zid in fridge_ids:
            ev_by_zone[zid].append(("power_off", s, s + d))
        add_event("ALL", s, s + d, "store_blackout", f"매장 전체 정전 {d}시간")
    hw = np.flatnonzero(np.diff(np.concatenate([[0], heatwave.astype(int), [0]])))
    for s_, e_ in zip(hw[::2], hw[1::2]):   # 실제 기온에서 찾은 폭염 구간마다 이벤트
        add_event("ALL", int(s_), int(e_), "heatwave", f"{plan['region']} 폭염(일 최고 33℃ 이상) {(e_ - s_) // 24}일")

    T_true, LUX, RH, DOORS = {}, {}, {}, {}
    for z in zones:
        r = ROLE[z["role"]]
        doors = rng.poisson(lam * r.get("door", 0))
        if z["kind"] == "fridge":
            setp = np.full(H, z["set"]); alpha = np.full(H, z["alpha"]); leak = np.full(H, z["leak"])
            for ev in ev_by_zone[z["zone_id"]]:
                m = win_mask(ev[1], ev[2])
                if ev[0] == "power_off":
                    alpha[m], leak[m] = 0.0, 0.10
                elif ev[0] == "door_ajar":
                    leak[m] = 0.25
                elif ev[0] == "setpoint":
                    setp[m] += ev[3]
                elif ev[0] == "degrade":
                    k = np.arange(ev[2] - ev[1]) / max(1, ev[2] - ev[1])
                    alpha[m] *= (1 - 0.75 * k)[: m.sum()]
            T = np.zeros(H); T[0] = z["set"]
            noise = np.zeros(H)
            g = z["gain"]
            for h in range(1, H):
                T[h] = T[h - 1] + alpha[h] * (setp[h] - T[h - 1]) + leak[h] * (indoor[h] - T[h - 1]) + g * doors[h] + noise[h]
            if z["role"] in HOME_FRIDGE_ROLES:
                T = T + real_residual(rng, H)          # 실측 냉장고 흔들림
            else:
                T = T + rng.normal(0, 0.12, H)
            rh = z["rh_base"] + ar1(rng, H, 4, 24)
        else:
            T = (indoor + r.get("extra", 0)) if r["amb"] == "indoor" else warehouse.copy()
            rh = 45 + 0.8 * (outdoor - 13) + ar1(rng, H, 5, 24)
        lux = np.where(shop_on | (HOD == 0), r["lux"], 0).astype(float)
        if z["role"] == "SHELF":
            lux = lux + np.where((HOD >= 9) & (HOD < 17), 300, 0)
        T_true[z["zone_id"]], LUX[z["zone_id"]], RH[z["zone_id"]], DOORS[z["zone_id"]] = T, lux, np.clip(rh, 15, 95), doors

    ZP, zp_zone = [], []
    for zi, z in enumerate(zones):
        for p in z["positions"]:
            ZP.append((z["zone_id"], p)); zp_zone.append(zi)
    ZP_IDX = {k: i for i, k in enumerate(ZP)}
    zp_zone = np.array(zp_zone)
    Tpos = np.zeros((len(ZP), H))
    for i, (zid, p) in enumerate(ZP):
        z = zones[[zz["zone_id"] for zz in zones].index(zid)]
        off, dm = ROLE[z["role"]]["pos"][p]
        if p == "door" and z.get("door_off") is not None:
            off = z["door_off"]                        # 실측 문칸 - 가운데칸
        Tpos[i] = T_true[zid] + off + dm * z.get("gain", 0) * 0.5 * DOORS[zid]
    zid_list = [z["zone_id"] for z in zones]
    LUX_A = np.stack([LUX[z] for z in zid_list]); RH_A = np.stack([RH[z] for z in zid_list])

    def tile(a):
        reps = int(np.ceil(FUT_H / 168))
        return np.concatenate([a, np.tile(a[..., -168:], reps)[..., :FUT_H]], axis=-1)

    Tpos_f, LUX_f, RH_f = tile(Tpos), tile(LUX_A), tile(RH_A)

    # ---- 센서 기록 (관측)
    sens = []
    for z in zones:
        zid = z["zone_id"]
        logged = T_true[zid] + rng.normal(0, 0.2, H) + z["bias"]
        miss = rng.random(H) < 0.01
        if rng.random() < 0.3:
            s = int(rng.integers(0, H - 60)); miss[s:s + int(rng.integers(6, 60))] = True
        logged[miss] = np.nan
        rh_log = RH[zid] + rng.normal(0, 1.5, H); rh_log[miss] = np.nan
        sens.append(pd.DataFrame({"store_id": sid, "zone_id": zid, "timestamp": TS, "temp_c": logged.astype("float32"),
                                  "humidity_pct": rh_log.astype("float32"),
                                  "door_open_count": (DOORS[zid] if z["kind"] == "fridge" else np.zeros(H)).astype("int16"),
                                  "light_lux": LUX[zid].astype("float32")}))
    sensor = pd.concat(sens, ignore_index=True)
    sensor["date"] = sensor.timestamp.dt.normalize()
    gz = sensor.groupby(["zone_id", "date"])
    tc = sensor.temp_c
    zone_daily = pd.DataFrame({
        "zone_temp_mean": gz.temp_c.mean(), "zone_temp_max": gz.temp_c.max(), "zone_temp_min": gz.temp_c.min(),
        "zone_temp_std": gz.temp_c.std(),
        "zone_hrs_gt_8c": (tc > 8).groupby([sensor.zone_id, sensor.date]).sum(),
        "zone_hrs_gt_12c": (tc > 12).groupby([sensor.zone_id, sensor.date]).sum(),
        "zone_hrs_gt_25c": (tc > 25).groupby([sensor.zone_id, sensor.date]).sum(),
        "zone_sensor_missing_hrs": tc.isna().groupby([sensor.zone_id, sensor.date]).sum(),
        "zone_humidity_mean": gz.humidity_pct.mean(), "zone_door_open_sum": gz.door_open_count.sum(),
        "zone_light_lux_mean": gz.light_lux.mean()}).astype("float32").reset_index()
    sensor = sensor.drop(columns="date")

    # ---- 박스·병
    boxes, transit_rows, bottles, locs, scans, insp, truth = [], [], [], [], [], [], []
    daily_parts = []
    roles_avail = {}
    for z in zones:
        roles_avail.setdefault(z["role"], []).append(z["zone_id"])

    def pick_zone(role_probs):
        roles, pr = [], []
        for role, p in role_probs.items():
            r2 = role
            if r2 not in roles_avail:
                r2 = next((f for f in FALLBACK[role] if f in roles_avail), None)
            if r2 is None:
                r2 = next(iter(roles_avail))
            roles.append(r2); pr.append(p)
        pr = np.array(pr) / sum(pr)
        role = roles[int(rng.choice(len(roles), p=pr))]
        if rng.random() < plan["carelessness"]:       # 직원 실수: 상온 구역에 둠
            amb = [r for r in ("SHELF", "WARE", "BACK") if r in roles_avail]
            if amb:
                role = str(rng.choice(amb))
        return str(rng.choice(roles_avail[role]))

    bx = 0
    bcount = 0
    open_h_list = []
    meta = []   # 병별 시뮬레이션 입력
    for line in plan["lines"]:
        p = catalog.loc[line["product_id"]]
        c = CATS[p.category]
        bs = int(p.box_size)
        cur0 = max(3, ND - 1 - c["window"])
        days = np.sort(rng.integers(cur0, ND, size=line["n_box"]))
        for i in range(1, len(days)):
            if rng.random() < 0.3:
                days[i] = days[i - 1]
        days = np.sort(days)
        # v3: 그 전 1년 동안 들어왔다 팔려 나간 박스 (박스마다 3병만 추적)
        hist, d_ = [], int(rng.integers(0, max(1, c["window"] // 2)))
        while d_ < cur0 - 1:
            hist.append(d_)
            d_ += max(2, int(c["window"] * rng.uniform(0.5, 1.2)))
        seq = [(int(d), True) for d in hist] + [(int(d), False) for d in days]
        kc = 0
        for k, (dday, is_hist) in enumerate(seq):
            bx += 1
            box_id = f"{sid}_B{bx:04d}"
            arr_h = int(dday * 24 + rng.integers(11, 17))
            if is_hist:
                n_in = min(bs, 3)
                nxt = seq[k + 1][0] if k + 1 < len(seq) else ND
                span_h = (nxt - dday + 0.3 * c["window"]) * 24
            else:
                n_in = line["rem_oldest"] if kc == 0 else bs
                kc += 1
            th = int(rng.integers(c["transit"][0], c["transit"][1] + 1))
            summer = bool(outdoor[arr_h] > 20)
            cold = c["cold"] or (c["group"] == "와인" and rng.random() < (0.5 if summer else 0.2))
            fail = cold and rng.random() < c["cold_fail"] * (1.5 if summer else 1.0)
            hs = np.arange(arr_h - th, arr_h).clip(0)
            amb = outdoor[hs] + 3.0 * ((HOD[hs] >= 10) & (HOD[hs] <= 17) & summer)
            dwell = int(th * rng.uniform(0.3, 0.6)); d0_ = int(rng.integers(0, th - dwell + 1))
            hub = np.zeros(th, bool); hub[d0_:d0_ + dwell] = True
            amb = np.where(hub, np.maximum(amb, rng.normal(21, 1.5)), amb)
            Tbox = np.zeros(th)
            if cold and not fail:
                Tbox = 4 + rng.normal(0, 0.6, th)
            else:
                k0 = int(rng.integers(0, max(1, th // 2))) if fail else 0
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
                transit_rows.append(pd.DataFrame({"store_id": sid, "box_id": box_id,
                                                  "timestamp": TS[0] + pd.to_timedelta(arr_h - th + np.arange(th), "h"),
                                                  "hours_before_arrival": (th - np.arange(th)).astype("int16"),
                                                  "temp_c": logged.astype("float32")}))
            boxes.append(dict(store_id=sid, box_id=box_id, product_id=line["product_id"], box_size=bs,
                              arrival_ts=TS[0] + pd.Timedelta(hours=arr_h), box_status="판매완료" if is_hist else "재고",
                              bottles_in_stock=0 if is_hist else n_in, bottles_sold_before=bs if is_hist else bs - n_in,
                              tracked_bottles=n_in,
                              delivery_mode="냉장배송" if cold else "상온배송", transit_hours=th, logger_available=logger,
                              logged_transit_temp_mean=float(logged.mean()) if logger else np.nan,
                              logged_transit_temp_max=float(logged.max()) if logger else np.nan, _cold_fail=fail))
            nslots = max(bs, n_in)
            cols = 4 if bs >= 12 else 3
            rows_ = int(np.ceil(nslots / cols))
            slots = np.sort(rng.choice(nslots, n_in, replace=False))
            primary = pick_zone(c["roles"])
            for s in slots:
                bcount += 1
                r_, c_ = divmod(int(s), cols)
                edge = (r_ in (0, rows_ - 1)) + (c_ in (0, cols - 1))
                expo = 1.0 if edge == 2 else 0.8 if edge == 1 else 0.55
                zid = primary if rng.random() < 0.75 else pick_zone(c["roles"])
                zrole = zones[zid_list.index(zid)]["role"]
                pos = str(rng.choice(list(ROLE[zrole]["pos"])))
                e_h = min(H - 2, arr_h + 2 + int(rng.uniform(0.05, 1.0) * span_h)) if is_hist else H - 1
                meta.append(dict(bottle_id=f"{sid}_{bcount:05d}", product_id=line["product_id"], box_id=box_id,
                                 slot=int(s) + 1, expo=expo, a=arr_h, e=e_h, sold=is_hist, Tbox=Tbox, cold=cold, fail=fail,
                                 zid=zid, pos=pos))

    # 개봉·QC·재배치 결정
    NB = len(meta)
    open_h = np.full(NB, -1); reason = np.array([""] * NB, dtype=object)
    for i, m in enumerate(meta):
        c = CATS[catalog.loc[m["product_id"], "category"]]
        left = m["e"] - m["a"]
        if left > 72 and rng.random() < c["open_p"]:
            open_h[i] = m["a"] + 24 + int(rng.integers(0, left - 48)); reason[i] = "잔술 판매"
    if plan["does_qc"]:
        arr = np.array([m["a"] for m in meta])
        ex = np.array([m["e"] for m in meta])
        perishable = np.array([CATS[catalog.loc[m["product_id"], "category"]]["window"] <= 45
                               or catalog.loc[m["product_id"], "category"] == "내추럴와인" for m in meta])
        for d in range(ND):
            if DOW[d * 24] != 1:
                continue
            h = d * 24 + 15
            idx = np.flatnonzero((arr < h) & (ex > h) & ((open_h < 0) | (open_h > h)) & perishable)
            for j in rng.choice(idx, min(2, len(idx)), replace=False) if len(idx) else []:
                open_h[j], reason[j] = h, "QC 검사"

    # ---- 병별 시간 단위 시뮬레이션
    day_cols = {k: [] for k in ["bottle_id", "date_idx", "zone_id", "position", "days_since_arrival", "is_opened",
                                "days_since_open", "moved_today", "true_bottle_temp_mean", "true_bottle_temp_max",
                                "true_quality", "true_aging_index", "true_total_acidity_pct", "true_gas_index"]}
    for i, m in enumerate(meta):
        p = catalog.loc[m["product_id"]]
        c = CATS[p.category]
        a = m["a"]
        e = m["e"]                                   # 마지막으로 매장에 있던 시각 (판매 또는 오늘)
        Tb = (4 + (m["Tbox"] - 4) * m["expo"]) if m["cold"] else (m["Tbox"].mean() + (m["Tbox"] - m["Tbox"].mean()) * m["expo"])
        th = len(Tb)
        L = H + FUT_H - a
        zp = np.full(L, ZP_IDX[(m["zid"], m["pos"])])
        locs.append((m["bottle_id"], TS[a], m["zid"], m["pos"], "입고"))
        move_h = -1
        zrole = zones[zid_list.index(m["zid"])]["role"]
        pref = max(c["roles"], key=c["roles"].get)
        if e - a > 48:
            if zrole in ("SHELF", "WARE", "BACK") and ROLE.get(pref, {}).get("kind") == "fridge" and rng.random() < 0.45:
                move_h = a + int(rng.uniform(6, min(e - a - 1, 24 * 10)))
                z2 = str(rng.choice(roles_avail.get(pref, roles_avail[next(iter(roles_avail))])))
                why = "제자리 보관"
            elif rng.random() < 0.04:
                move_h = a + int(rng.uniform(12, e - a - 1))
                z2 = pick_zone(c["roles"]); why = "재배치"
            if move_h > 0:
                p2 = str(rng.choice(list(ROLE[zones[zid_list.index(z2)]["role"]]["pos"])))
                zp[move_h - a:] = ZP_IDX[(z2, p2)]
                locs.append((m["bottle_id"], TS[move_h], z2, p2, why))
        hs = np.arange(a, H + FUT_H)
        off = rng.normal(0, 0.3)
        Ts = Tpos_f[zp, hs] + off
        zi = zp_zone[zp]
        Tall = np.concatenate([Tb, Ts])
        luxall = np.concatenate([np.zeros(th), LUX_f[zi, hs]])
        rhall = np.concatenate([np.full(th, 60.0), RH_f[zi, hs]])
        oh = open_h[i]
        opened = np.concatenate([np.zeros(th, bool), (hs >= oh) if oh >= 0 else np.zeros(L, bool)])

        dmr = float(p.defect_rate_mult)
        tca = rng.random() < c["tca"] * dmr
        leak = rng.random() < c["leak"] * dmr
        over = rng.random() < c["overferm"] * dmr
        dh_tr = float(np.maximum(0, Tb - p.crit_temp_c).sum())
        if c["gas"] and p.unpasteurized and rng.random() < 1 - np.exp(-dh_tr / 150):
            over = True
        defects = [n for n, f in (("코르크오염(TCA)", tca), ("밀봉불량(누설)", leak), ("과발효(가스팽창)", over)) if f]
        m_b = rng.lognormal(0, 0.15)
        r_day = 0.3 / p.shelf_life_days
        r_open = 0.3 / p.opened_life_days
        pre_age = rng.uniform(1, 4) * r_day if c["window"] <= 45 else rng.uniform(0, 0.02)
        q0 = 1 - rng.uniform(0, 0.04) - pre_age
        tca_loss = rng.uniform(0.3, 0.5) if tca else 0.0
        f = p.q10 ** ((Tall - p.rec_temp_c) / 10)
        dmult = (3.0 if over else 1.0) * (2.5 if leak else 1.0)
        dq = (np.where(opened, r_open, r_day) / 24 * f * m_b * dmult * (1 + p.light_sensitivity * luxall / 500)
              * np.where(p.cork_closure & (rhall < 40), 1.15, 1.0) + c["k_heat"] * np.maximum(0, Tall - p.crit_temp_c))
        q_vis = np.clip(q0 - np.cumsum(dq), 0, 1)
        q = np.clip(q_vis - tca_loss, 0, 1)
        aging = np.cumsum(f) / 24
        if c["ta"]:
            ta_r = (0.19 / 91 / 24) * 1.23 ** ((Tall - 10) / 10) * (2.5 if over else 1) * (1 if p.unpasteurized else 0.25)
            ta = (0.14 if p.unpasteurized else 0.16) + rng.normal(0, 0.012) + np.cumsum(ta_r + 0.00002 * np.maximum(0, Tall - p.crit_temp_c))
            gas = np.cumsum((0.05 if p.unpasteurized else 0.008) / 24 * 3.0 ** ((Tall - 4) / 10) * (3 if over else 1))
            if oh >= 0:
                gas[th + oh - a:] = 0
        else:
            ta = gas = None
        dh28 = np.cumsum(np.maximum(0, Tall - 28))

        now = th + (e - a)
        fut = q[now:]
        bc, bd = np.flatnonzero(fut < Q_CAUTION), np.flatnonzero(fut < Q_DANGER)
        truth.append(dict(store_id=sid, bottle_id=m["bottle_id"], true_quality_at_arrival=round(float(q[th]), 4),
                          true_state_at_arrival=str(state_of(q[th])), true_quality_now=round(float(q[now]), 4),
                          true_state_now=str(state_of(q[now])), true_eval_ts=TS[e], true_eval_point="판매 시점" if m["sold"] else "오늘",
                          true_days_to_caution=(round(bc[0] / 24, 2) if len(bc) else np.nan),
                          true_days_to_danger=(round(bd[0] / 24, 2) if len(bd) else np.nan),
                          censored_after_days=FUT_DAYS, true_defect=";".join(defects) if defects else "없음",
                          true_transit_degree_hours_over_crit=round(dh_tr, 1), true_box_slot_exposure=m["expo"],
                          true_cold_chain_failure=bool(m["fail"]), true_bottle_temp_offset_c=round(off, 3),
                          true_rate_multiplier=round(float(m_b), 3)))

        # 일 단위 (입고일 ~ 오늘), 벡터화
        d0 = a // 24
        dd = np.arange(d0, e // 24 + 1)
        endh = np.minimum(dd * 24 + 23, e)            # 그날 마지막 시각 (판매일은 판매 시각)
        ke = th + endh - a
        st = np.concatenate([[0], dd[1:] * 24 - a])           # 보관 구간(Ts) 안에서 각 날짜 시작 위치
        Tobs = Ts[: e + 1 - a]
        cnt = np.diff(np.concatenate([st, [e + 1 - a]]))
        tmean = np.add.reduceat(Tobs, st) / cnt
        tmax = np.maximum.reduceat(Tobs, st)
        zid_end = np.array([ZP[k][0] for k in zp[endh - a]])
        pos_end = np.array([ZP[k][1] for k in zp[endh - a]])
        n = len(dd)
        day_cols["bottle_id"].append(np.repeat(m["bottle_id"], n))
        day_cols["date_idx"].append(dd)
        day_cols["zone_id"].append(zid_end)
        day_cols["position"].append(pos_end)
        day_cols["days_since_arrival"].append(dd - d0)
        op = opened[ke]
        day_cols["is_opened"].append(op)
        day_cols["days_since_open"].append(np.where(op, (endh - oh) / 24, np.nan))
        day_cols["moved_today"].append((dd == move_h // 24) if move_h > 0 else np.zeros(n, bool))
        day_cols["true_bottle_temp_mean"].append(tmean)
        day_cols["true_bottle_temp_max"].append(tmax)
        day_cols["true_quality"].append(q[ke])
        day_cols["true_aging_index"].append(aging[ke])
        day_cols["true_total_acidity_pct"].append(ta[ke] if ta is not None else np.full(n, np.nan))
        day_cols["true_gas_index"].append(gas[ke] if gas is not None else np.full(n, np.nan))

        # 카메라 스캔: 입고 + 7일마다 + 오늘
        sh = np.arange(a, e + 1, 168)
        if sh[-1] != e:
            sh = np.append(sh, e)
        keep = (sh == a) | (rng.random(len(sh)) > 0.05)
        sh = sh[keep]
        k = th + sh - a
        op = opened[k]
        days_in = (sh - a) / 24
        fill = rng.normal(0, 1.2, len(sh)) - (np.minimum(25, 0.6 * days_in * rng.uniform(0.6, 1.4)) if leak else 0)
        fill = np.where(op, np.nan, fill)
        if c["gas"]:
            bulge = np.clip(1 / (1 + np.exp(-2.5 * (gas[k] - 1.8))) + rng.normal(0, 0.08, len(sh)), 0, 1)
            sed = np.clip(0.1 + 0.5 * (1 - np.exp(-days_in / 5)) + rng.normal(0, 0.05, len(sh)), 0, 1)
            bub = np.clip(0.2 + 0.3 * gas[k] + rng.normal(0, 0.1, len(sh)), 0, 1)
        else:
            bulge = np.clip(rng.normal(0.02, 0.02, len(sh)), 0, 1)
            sed = np.clip(rng.normal(0.12 if p.category == "내추럴와인" else 0.01, 0.03, len(sh)), 0, 1)
            fizzy = p.category in ("스파클링·샴페인", "수제맥주", "라거 병맥주")
            bub = np.clip((0.6 if fizzy else 0.05) + rng.normal(0, 0.08, len(sh)), 0, 1)
        color = np.maximum(0, c["color"] * (1 - q_vis[k]) * 10 + rng.normal(0, 0.8, len(sh)))
        cork = np.maximum(0, 0.02 * dh28[k] ** 0.7 + rng.normal(0, 0.3, len(sh))) if p.cork_closure else np.full(len(sh), np.nan)
        scans.append(pd.DataFrame({"store_id": sid, "bottle_id": m["bottle_id"], "scan_ts": TS[sh],
                                   "scan_type": np.where(sh == a, "입고", "정기"), "is_opened": op,
                                   "fill_level_dev_mm": fill, "cap_bulge_score": bulge, "sediment_separation": sed,
                                   "bubble_score": bub, "color_delta_e": color, "cork_protrusion_mm": cork,
                                   "image_quality": rng.uniform(0.55, 1.0, len(sh))}))
        if oh >= 0:
            kk = th + oh - a
            qq = float(q[kk])
            sensv = int(np.clip(np.round(1 + 4 * qq + rng.normal(0, 0.4)), 1, 5))
            off_fl = bool((tca and rng.random() < 0.85) or (qq < Q_DANGER and rng.random() < 0.8))
            is_qc = reason[i] == "QC 검사"
            insp.append(dict(store_id=sid, bottle_id=m["bottle_id"], inspected_ts=TS[oh], reason=reason[i],
                             inspector="점주" if is_qc else str(rng.choice(["점주", "직원"])), sensory_score_1to5=sensv,
                             off_flavor_detected=off_fl,
                             verdict="폐기" if (sensv <= 2 or off_fl) else ("주의" if sensv == 3 else "판매가능"),
                             measured_total_acidity_pct=(round(float(ta[kk]) + rng.normal(0, 0.008), 3) if (c["ta"] and is_qc) else np.nan),
                             measured_ph=(round(4.25 - 1.6 * (float(ta[kk]) - 0.14) + rng.normal(0, 0.03), 2) if (c["ta"] and is_qc) else np.nan)))
        bottles.append(dict(store_id=sid, bottle_id=m["bottle_id"], product_id=m["product_id"], category=p.category,
                            box_id=m["box_id"], box_slot=m["slot"], arrival_ts=TS[a],
                            exit_ts=TS[e] if m["sold"] else pd.NaT, status="판매완료" if m["sold"] else "재고",
                            opened_ts=TS[oh] if oh >= 0 else pd.NaT, open_reason=reason[i]))

    # ---- 저장 (매장별 파일)
    daily = pd.DataFrame({k: np.concatenate(v) for k, v in day_cols.items()})
    daily.insert(0, "store_id", sid)
    daily.insert(2, "date", DATES[daily.date_idx.values])
    daily = daily.drop(columns="date_idx")
    daily["true_state"] = state_of(daily.true_quality.values)
    bdf = pd.DataFrame(bottles)
    daily = daily.merge(bdf[["bottle_id", "product_id", "category"]], on="bottle_id")
    daily = daily.merge(zone_daily, on=["zone_id", "date"], how="left")
    first = ["store_id", "bottle_id", "product_id", "category", "date", "zone_id", "position", "days_since_arrival",
             "is_opened", "days_since_open", "moved_today"] + [c_ for c_ in zone_daily.columns if c_.startswith("zone_") and c_ != "zone_id"]
    daily = daily[first + [c_ for c_ in daily.columns if c_.startswith("true_")]]
    for c_ in daily.columns:
        if daily[c_].dtype == "float64":
            daily[c_] = daily[c_].astype("float32")
    locs_df = pd.DataFrame(locs, columns=["bottle_id", "from_ts", "zone_id", "position", "reason"])
    last = locs_df.groupby("bottle_id").last()
    bdf["current_zone"] = bdf.bottle_id.map(last.zone_id)
    bdf["current_position"] = bdf.bottle_id.map(last.position)

    def wpq(df, name):
        d = os.path.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        df.to_parquet(os.path.join(d, f"{sid}.parquet"), index=False, compression="zstd")

    wpq(daily, "bottle_daily")
    wpq(sensor, "zone_sensor_hourly")
    wpq(pd.concat(scans, ignore_index=True), "bottle_scans")
    if transit_rows:
        wpq(pd.concat(transit_rows, ignore_index=True), "transit_sensor_hourly")
    zdf = pd.DataFrame([{k: v for k, v in z.items() if k in ("zone_id", "store_id", "role", "zone_name", "kind", "set", "bias", "ref_fridge")}
                        | {"positions": ";".join(z["positions"])} for z in zones]).rename(
        columns={"set": "setpoint_c", "bias": "sensor_bias_c_hidden"})
    return dict(store_id=sid, zones=zdf, events=pd.DataFrame(events), boxes=pd.DataFrame(boxes), bottles=bdf,
                locs=locs_df, insp=pd.DataFrame(insp), truth=pd.DataFrame(truth), n_daily=len(daily))


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=150_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    catalog = build_catalog(rng)
    plans, total, sid = [], 0, 0
    while total < args.target:
        sid += 1
        pl = plan_store(sid, rng, catalog)
        plans.append(pl)
        total += pl["n_bottles"]
    # 매장 단위 분할 (업종별로 70/15/15)
    split = {}
    for st in STYPES:
        ids = [p["store_id"] for p in plans if p["store_type"] == st]
        rng.shuffle(ids)
        n = len(ids)
        for j, s in enumerate(ids):
            split[s] = "test" if j < round(n * .15) else "val" if j < round(n * .3) else "train"
    print(f"stores {len(plans)}, planned bottles {total:,}, products {len(catalog)}")
    recs = catalog.to_dict("records")
    with Pool(args.workers) as pool:
        res = []
        for k, r in enumerate(pool.imap_unordered(simulate_store, [(p, recs, OUT) for p in plans])):
            res.append(r)
            if (k + 1) % 10 == 0 or k + 1 == len(plans):
                print(f"  simulated {k + 1}/{len(plans)} stores")
    res.sort(key=lambda r: r["store_id"])

    stores = pd.DataFrame([{k: v for k, v in p.items() if k not in ("lines", "seed", "roles")} | {
        "zones": ";".join(p["roles"]), "split": split[p["store_id"]]} for p in plans]).rename(
        columns={"ac_quality": "hidden_ac_quality", "fridge_quality": "hidden_fridge_quality",
                 "carelessness": "hidden_staff_carelessness", "basement_offset": "hidden_storage_room_offset_c",
                 "heat_quality": "hidden_heating_leak"})
    cat_df = pd.DataFrame([dict(category=k, group=v["group"], rec_temp_c=v["Tref"], shelf_life_choices=str(v["shelf"]),
                                q10=v["Q10"], crit_temp_c=v["Tcrit"], opened_life_days=v["open_days"],
                                cold_chain=v["cold"], box_sizes=str(v["box"])) for k, v in CATS.items()])

    def cat(key):
        return pd.concat([r[key] for r in res if len(r[key])], ignore_index=True)

    bottles = cat("bottles").merge(stores[["store_id", "split"]], on="store_id")
    boxes = cat("boxes").drop(columns="_cold_fail")

    def save(df, name):
        df.to_csv(os.path.join(OUT, name), index=False, encoding="utf-8-sig")
        print(f"{name:34s} {len(df):>10,d} rows")

    save(stores, "stores.csv")
    save(catalog, "products.csv")
    save(cat_df, "categories.csv")
    save(cat("zones"), "storage_zones.csv")
    save(cat("events"), "storage_events.csv")
    save(boxes, "boxes.csv")
    save(bottles, "bottles.csv")
    save(cat("locs"), "bottle_location_history.csv")
    save(cat("insp"), "inspections.csv")
    save(cat("truth"), "truth_bottles.csv")
    print(f"{'bottle_daily/ (parquet)':34s} {sum(r['n_daily'] for r in res):>10,d} rows")


if __name__ == "__main__":
    main()
