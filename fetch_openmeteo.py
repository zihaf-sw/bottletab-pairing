#!/usr/bin/env python3
"""Open-Meteo 과거 날씨 API에서 한국 8개 지역의 1시간 간격 실제 기온(2m) 받기
-> external/openmeteo/korea_hourly_temp.csv (region, timestamp(KST), temp_c, humidity_pct)

출처: Open-Meteo Historical Weather API (ERA5/ERA5-Land 재분석 + ECMWF IFS), https://open-meteo.com
      비상업 무료, 'Weather data by Open-Meteo.com' 표기. 요청 사이 1초 쉼.
지역 대표 지점: 각 시·도청 소재지 좌표 (경기=수원)
"""
import os
import sys
import time

import json
import urllib.parse
import urllib.request

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "external", "openmeteo")
START, END = "2025-11-29", "2026-11-28"   # 365일 (API는 5일 늦게 갱신)
CITIES = {"서울": (37.5665, 126.9780), "경기": (37.2636, 127.0286), "인천": (37.4563, 126.7052), "부산": (35.1796, 129.0756),
          "대구": (35.8714, 128.6014), "광주": (35.1595, 126.8526), "대전": (36.3504, 127.3845), "제주": (33.4996, 126.5312)}


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for reg, (lat, lon) in CITIES.items():
        q = urllib.parse.urlencode(dict(latitude=lat, longitude=lon, start_date=START, end_date=END,
                                        hourly="temperature_2m,relative_humidity_2m", timezone="Asia/Seoul"))
        with urllib.request.urlopen("https://archive-api.open-meteo.com/v1/archive?" + q, timeout=60) as r:
            h = json.load(r)["hourly"]
        d = pd.DataFrame(dict(region=reg, timestamp=pd.to_datetime(h["time"]), temp_c=h["temperature_2m"],
                              humidity_pct=h["relative_humidity_2m"]))
        print(reg, len(d), "빈칸", int(d.temp_c.isna().sum()), "평균", round(d.temp_c.mean(), 1), "최고", d.temp_c.max(), "최저", d.temp_c.min(), flush=True)
        rows.append(d)
        time.sleep(1)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(os.path.join(OUT, "korea_hourly_temp.csv"), index=False, encoding="utf-8-sig")
    print("저장", len(out), file=sys.stderr)


if __name__ == "__main__":
    main()
