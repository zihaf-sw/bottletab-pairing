#!/usr/bin/env python3
"""③ 딥러닝용 입력 만들기: data_v3 -> dl_cache/ (병마다 '일 단위 시계열' + '고정 정보' + 정답)

예측 문제: 병의 마지막 시점(판매된 병 = 판매 시점, 재고 병 = 오늘)에 품질 상태가 정상/주의/위험 중 무엇인가 (+ 품질점수)
입력은 매장에서 실제로 볼 수 있는 것만 씀 (true_* 열, stores.csv hidden_* 열, products.defect_rate_mult 는 안 씀)

시계열 (병당 최근 L=120일, 하루 1칸)
  보관 구역 센서 일 요약: 평균/최고/최저/표준편차 온도, 8·12·25℃ 넘은 시간, 센서 빠진 시간, 습도, 문 열림, 조명
  병 상태: 입고 후 일수, 개봉 여부, 개봉 후 일수, 오늘 옮김, 구역 종류(냉장고/셀러/선반/창고...), 칸 위치
  카메라 스캔(7일마다): 액면 높이 편차, 캡 부풂, 침전, 기포, 색 변화, 코르크 밀림, 이미지 품질 (스캔 없는 날은 직전 값 + '스캔 후 지난 일수')
고정 정보: 주종, 상품 표시 정보(도수, 권장온도, 유통기한, Q10, 임계온도, 개봉 후 기한, 빛 민감도, 냉장유통 필요, 코르크, 비살균),
          배송(냉장배송 여부, 배송 시간, 온도기록계 유무와 기록 평균/최고), 120일보다 긴 병을 위한 전체 기간 요약
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "data_v3")
OUT = os.path.join(ROOT, "dl_cache")
L = 120
STATES = {"정상": 0, "주의": 1, "위험": 2}
ZONE = ["zone_temp_mean", "zone_temp_max", "zone_temp_min", "zone_temp_std", "zone_hrs_gt_8c", "zone_hrs_gt_12c",
        "zone_hrs_gt_25c", "zone_sensor_missing_hrs", "zone_humidity_mean", "zone_door_open_sum", "zone_light_lux_mean"]
SCAN = ["fill_level_dev_mm", "cap_bulge_score", "sediment_separation", "bubble_score", "color_delta_e", "cork_protrusion_mm",
        "image_quality"]
SEQ_NUM = ZONE + ["days_since_arrival", "is_opened", "days_since_open", "moved_today"] + SCAN + ["scan_age", "scan_today"]
PROD = ["abv", "rec_temp_c", "shelf_life_days", "q10", "crit_temp_c", "opened_life_days", "light_sensitivity",
        "cold_chain_required", "cork_closure", "unpasteurized"]


def main():
    os.makedirs(OUT, exist_ok=True)
    cols = ["bottle_id", "date", "zone_id", "position", "days_since_arrival", "is_opened", "days_since_open", "moved_today"] + ZONE
    d = pd.read_parquet(os.path.join(D, "bottle_daily"), columns=cols)
    print("일 데이터", len(d), flush=True)
    role = pd.read_csv(os.path.join(D, "storage_zones.csv")).set_index("zone_id").role
    d["role"] = d.zone_id.map(role)
    s = pd.read_parquet(os.path.join(D, "bottle_scans"))
    s["date"] = s.scan_ts.dt.normalize()
    s = s.groupby(["bottle_id", "date"])[SCAN].last().reset_index()
    s["scan_today"] = 1.0
    d = d.merge(s, on=["bottle_id", "date"], how="left")
    d = d.sort_values(["bottle_id", "date"]).reset_index(drop=True)
    d["scan_today"] = d.scan_today.fillna(0.0)
    last_scan = d.date.where(d.scan_today > 0)
    d["_ls"] = last_scan.groupby(d.bottle_id).ffill()
    d[SCAN] = d.groupby("bottle_id")[SCAN].ffill()
    d["scan_age"] = (d.date - d._ls).dt.days.astype("float32")
    # 센서가 빠진 날(일 요약이 빈칸)은 같은 병의 직전·직후 값으로 채움 (빠진 시간은 zone_sensor_missing_hrs 에 따로 있음)
    d[ZONE] = d.groupby("bottle_id")[ZONE].ffill()
    d[ZONE] = d.groupby("bottle_id")[ZONE].bfill()
    d[ZONE] = d[ZONE].fillna(d[ZONE].median())
    d[SCAN] = d[SCAN].fillna(0)            # 개봉 병은 액면 높이를 안 잼 -> 0 (개봉 여부는 is_opened 로 따로 들어감)
    d["scan_age"] = d.scan_age.fillna(0)
    d["days_since_open"] = d.days_since_open.fillna(0)
    d["cork_protrusion_mm"] = d.cork_protrusion_mm.fillna(0)
    for c in ["is_opened", "moved_today"]:
        d[c] = d[c].astype("float32")

    # 120일보다 긴 병: 전체 기간 요약을 고정 정보로
    g = d.groupby("bottle_id")
    summ = pd.DataFrame({"all_days": g.size(), "all_temp_mean": g.zone_temp_mean.mean(), "all_temp_max": g.zone_temp_max.max(),
                         "all_hrs_gt_8c": g.zone_hrs_gt_8c.sum(), "all_hrs_gt_12c": g.zone_hrs_gt_12c.sum(),
                         "all_hrs_gt_25c": g.zone_hrs_gt_25c.sum()})

    b = pd.read_csv(os.path.join(D, "bottles.csv"))
    t = pd.read_csv(os.path.join(D, "truth_bottles.csv"))
    p = pd.read_csv(os.path.join(D, "products.csv")).set_index("product_id")
    bx = pd.read_csv(os.path.join(D, "boxes.csv")).set_index("box_id")
    b = b.merge(t[["bottle_id", "true_state_now", "true_quality_now", "true_eval_point"]], on="bottle_id")
    b = b.set_index("bottle_id").loc[sorted(b.bottle_id)]
    st = b[PROD[:0]].copy()
    for c in PROD:
        st[c] = b.product_id.map(p[c]).astype(float)
    st["shelf_life_days"] = np.log1p(st.shelf_life_days)
    st["opened_life_days"] = np.log1p(st.opened_life_days)
    box = bx.loc[b.box_id]
    st["cold_delivery"] = (box.delivery_mode.values == "냉장배송").astype(float)
    st["transit_hours"] = box.transit_hours.values
    st["logger"] = box.logger_available.values.astype(float)
    st["logged_mean"] = np.nan_to_num(box.logged_transit_temp_mean.values.astype(float))
    st["logged_max"] = np.nan_to_num(box.logged_transit_temp_max.values.astype(float))
    st = st.join(summ)
    st["all_days"] = np.log1p(st.all_days)

    cats = sorted(p.category.unique())
    roles = sorted(role.unique())
    poss = sorted(d.position.unique())
    d["role_i"] = d.role.map({r: i + 1 for i, r in enumerate(roles)}).astype("int8")
    d["pos_i"] = d.position.map({r: i + 1 for i, r in enumerate(poss)}).astype("int8")

    # 시계열 배열 (오른쪽 채움: 앞쪽부터 실제 값, 길이 lens)
    ids = b.index.to_numpy()
    d = d[d.bottle_id.isin(set(ids))]
    d["k"] = d.groupby("bottle_id").cumcount(ascending=False)          # 끝에서 몇 번째 날
    d = d[d.k < L]
    n = len(ids)
    pos_of = pd.Series(np.arange(n), index=ids)
    bi = pos_of[d.bottle_id].to_numpy()
    lens = np.bincount(bi, minlength=n)
    step = lens[bi] - 1 - d.k.to_numpy()                                 # 0..len-1 (오래된 날부터)
    X = np.zeros((n, L, len(SEQ_NUM)), np.float16)
    X[bi, step] = d[SEQ_NUM].to_numpy(np.float32).clip(-6e4, 6e4)
    R = np.zeros((n, L), np.int8); R[bi, step] = d.role_i.to_numpy()
    P = np.zeros((n, L), np.int8); P[bi, step] = d.pos_i.to_numpy()

    split = b.split.to_numpy()
    tr = split == "train"
    S = st.to_numpy(np.float32)
    s_mu, s_sd = np.nanmean(S[tr], 0), np.nanstd(S[tr], 0) + 1e-6
    S = np.nan_to_num((S - s_mu) / s_sd)
    mask = np.arange(L)[None, :] < lens[:, None]
    Xf = X[tr].astype(np.float32)
    m = mask[tr]
    x_mu = Xf[m].mean(0); x_sd = Xf[m].std(0) + 1e-6
    X = (((X.astype(np.float32) - x_mu) / x_sd) * mask[..., None]).astype(np.float16)

    np.savez(os.path.join(OUT, "v3.npz"), X=X, R=R, P=P, S=S, lens=lens,
             C=b.category.map({c: i for i, c in enumerate(cats)}).to_numpy(np.int16),
             y=b.true_state_now.map(STATES).to_numpy(np.int8), q=b.true_quality_now.to_numpy(np.float32),
             split=split, sold=(b.true_eval_point == "판매 시점").to_numpy(), store=b.store_id.to_numpy(), ids=ids,
             cat_names=np.array(cats), seq_names=np.array(SEQ_NUM), static_names=np.array(list(st.columns)))
    print("병", n, "| 시계열", X.shape, "| 고정", S.shape, "| 분할", pd.Series(split).value_counts().to_dict(),
          "| 길이 중앙값", int(np.median(lens)))


if __name__ == "__main__":
    main()
