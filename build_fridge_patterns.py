#!/usr/bin/env python3
"""방콕 가정 냉장고 실측(123대, 5분 간격, 5.1일)에서 시뮬레이션에 쓸 '실제 냉장고 특성' 뽑기

입력: external/bangkok_fridge/Dataset of household cold-chain conditions/01_src/*.txt
      (Recherche Data Gouv, doi:10.57745/TMWYBQ, 사용자가 직접 내려받음. 여기 있는 R 스크립트는 실행하지 않음)
출력: external/bangkok_fridge/fridge_profiles.csv  냉장고별 1줄
        fridge_id, type, ms_mean(가운데칸 평균), door_minus_ms(문칸-가운데칸), top_minus_ms, vd_minus_ms,
        rh_ms_mean, amb_mean, resid_std
      external/bangkok_fridge/fridge_residuals.csv  냉장고별 1시간 평균 '흔들림' (가운데칸 1시간 평균 - 그 냉장고 평균)
        fridge_id, hour_idx, resid_c   (냉장고당 약 122시간)
"""
import glob
import os

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "external", "bangkok_fridge")
SRC = os.path.join(D, "Dataset of household cold-chain conditions", "01_src")


def main():
    prof, res = [], []
    for f in sorted(glob.glob(os.path.join(SRC, "*.txt"))):
        fid, typ = os.path.basename(f)[:-4].split("_")
        d = pd.read_csv(f, sep="\t").apply(pd.to_numeric, errors="coerce")
        hr = d.groupby(d.Time // 60).T_MS.mean()
        r = hr - d.T_MS.mean()
        prof.append(dict(fridge_id=fid, type=typ, ms_mean=d.T_MS.mean(), door_minus_ms=(d.T_DS - d.T_MS).mean(),
                         top_minus_ms=(d.T_TS - d.T_MS).mean(), vd_minus_ms=(d.T_VD - d.T_MS).mean(),
                         rh_ms_mean=d.RH_MS.mean(), amb_mean=d.T_AMB.mean(), resid_std=r.std()))
        res.append(pd.DataFrame(dict(fridge_id=fid, hour_idx=range(len(r)), resid_c=r.values)))
    p = pd.DataFrame(prof).round(3)
    p.to_csv(os.path.join(D, "fridge_profiles.csv"), index=False)
    pd.concat(res).round(3).to_csv(os.path.join(D, "fridge_residuals.csv"), index=False)
    print(p.describe().round(2).T[["mean", "std", "min", "50%", "max"]])
    print("가운데칸 평균 > 8도 냉장고 비율", round((p.ms_mean > 8).mean(), 3), "| < 0도", round((p.ms_mean < 0).mean(), 3))


if __name__ == "__main__":
    main()
