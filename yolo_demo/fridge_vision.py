#!/usr/bin/env python3
"""냉장고 사진 -> 병 찾기(YOLO) -> 칸 번호·병 아이디 부여 -> 칸 센서 온도로 병별 온도 추정  (시연용)

  python3 yolo_demo/fridge_vision.py   # yolo_demo/data/fridge_images/*.jpg 전부 -> yolo_demo/web/fridge/ (표시한 사진 + fridge.json)

※ 참고용 별도 데모: 추천(④)·품질 예측(③)·직원/손님 화면, data_v3 와 연결하지 않음

1) 병 찾기: YOLOv8n(COCO 사전학습, 'bottle' 클래스). 겹친 상자 정리:
   - 같은 병이 두 번 잡힌 상자(겹침 IoU 0.45 이상)와, 큰 상자 안에 70% 이상 들어간 작은 상자(뒷줄 병목 등)는 뺌
2) 칸 번호: 병은 선반 위에 서 있으니 '상자 아래쪽 y'로 단을 나눔 (간격이 병 높이 중앙값의 35%보다 크면 새 단).
   단 안에서는 왼쪽부터 1, 2, 3… -> 칸 번호 "2단-03"
3) 병 아이디: 처음 본 병에 BT-0001… 을 붙이고 bottle_registry.json 에 저장.
   다음 사진에서는 같은 냉장고의 이전 위치와 가장 가까운 병(사진 크기 대비 6% 이내)에 같은 아이디를 이어 줌.
   시연: 원본 사진(오전 10시)과, 카메라가 살짝 흔들린 같은 냉장고 사진(오후 6시, 2% 이동)을 두 장 넣어 아이디가 유지되는지 보여 줌
   ※ 실제 운영에선 입고 때 병목 QR 스티커로 아이디를 확정하는 게 가장 확실 (같은 상품 병은 생김새가 같아서 사진만으론 구별 한계)
4) 온도: 사진으로는 온도를 못 잼. 냉장고 위·가운데·아래 단에 무선 온도 센서가 있다고 가정.
   - 센서 기록: 이 데모 안에서 만든 가짜 72시간 기록 (냉장고마다 설정 온도 + 압축기 켜짐/꺼짐 출렁임 + 영업시간 문 열림).
     4번 냉장고는 '문이 덜 닫힌 날'을 넣어 경고가 뜨는 모습을 보여 줌. 위 단 +0.9℃, 아래 단 -0.5℃
   - 병 온도 = 그 단 공기 온도를 액체가 천천히 따라가는 1차 지연 (시간상수 2.5시간, 750ml 유리병 기준)
   - 맨 앞줄(사진에서 가장 큰 병)은 문 열림 영향으로 +0.3℃
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "data", "fridge_images")
OUT = os.path.join(HERE, "web", "fridge")
REG = os.path.join(OUT, "bottle_registry.json")
TAU_H = 2.5
SHELF_OFF = {"top": 0.9, "middle": 0.0, "bottom": -0.5}


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return inter / (area(a) + area(b) - inter + 1e-9), inter / (min(area(a), area(b)) + 1e-9)


def detect(model, path):
    r = model(path, conf=0.2, iou=0.45, classes=[39], verbose=False)[0]
    boxes = sorted([(b.tolist(), float(c)) for b, c in zip(r.boxes.xyxy, r.boxes.conf)], key=lambda x: -(x[0][2] - x[0][0]) * (x[0][3] - x[0][1]))
    keep = []
    for b, c in boxes:   # 큰 상자부터: 겹치거나 안에 들어간 작은 상자는 버림
        if all(iou(b, k)[0] < 0.45 and iou(b, k)[1] < 0.7 for k, _ in keep):
            keep.append((b, c))
    return keep, r.orig_shape


def assign_slots(dets):
    """칸 번호 매기기.
    - 뒷줄 병: 더 큰 병 상자 안쪽 높이에 바닥이 걸린 작은 상자(앞 병에 가려 병목만 보임) -> 같은 단의 '뒤'
    - 문: 앞줄 병의 가로 중심 간격이 병 너비 중앙값의 2배보다 크게 벌어지면 다른 문(유리문 여러 개짜리 냉장고)
    - 단: 문마다 앞줄 병 바닥 높이 간격이 병 높이 중앙값의 절반보다 크면 다음 단 (원근 때문에 문마다 따로 나눔)
    """
    items = [dict(box=b, conf=c) for b, c in dets]
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
    for d in items:
        x1, y1, x2, y2 = d["box"]; cx = (x1 + x2) / 2
        d["cover"] = None
        for a in items:
            A = a["box"]
            if a is d or area(A) < 1.5 * area(d["box"]):
                continue
            if A[0] - 0.3 * (A[2] - A[0]) <= cx <= A[2] + 0.3 * (A[2] - A[0]) and A[1] <= y2 <= A[3] - 0.2 * (A[3] - A[1]):
                d["cover"] = a
                break
        d["back"] = d["cover"] is not None
    front = [d for d in items if not d["back"]] or items
    wmed = np.median([d["box"][2] - d["box"][0] for d in front])
    hmed = np.median([d["box"][3] - d["box"][1] for d in front])
    front.sort(key=lambda d: (d["box"][0] + d["box"][2]) / 2)
    door, prev = 1, None
    for d in front:
        cx = (d["box"][0] + d["box"][2]) / 2
        if prev is not None and cx - prev > 2.0 * wmed:
            door += 1
        d["door"], prev = door, cx
    n_door = door
    for k in range(1, n_door + 1):
        col = sorted([d for d in front if d["door"] == k], key=lambda d: d["box"][3])
        sh, last = 1, None
        for d in col:
            if last is not None and d["box"][3] - last > 0.5 * hmed:
                sh += 1
            d["shelf"], last = sh, d["box"][3]
        for d in col:
            d["n_sh"] = sh
    for d in items:
        if d["back"]:
            c = d["cover"]
            while c.get("back") and c.get("cover") is not None and "door" not in c:
                c = c["cover"]
            src = c if "door" in c else min(front, key=lambda f: abs((f["box"][0] + f["box"][2]) / 2 - (d["box"][0] + d["box"][2]) / 2))
            d["door"], d["shelf"], d["n_sh"] = src["door"], src["shelf"], src["n_sh"]
    for k in range(1, n_door + 1):
        for sh in {d["shelf"] for d in items if d["door"] == k}:
            for back in (False, True):
                row = sorted([d for d in items if d["door"] == k and d["shelf"] == sh and d["back"] == back],
                             key=lambda d: (d["box"][0] + d["box"][2]) / 2)
                for j, d in enumerate(row, 1):
                    d["slot"] = j
                    d["front"] = not back
                    n = d["n_sh"]
                    d["level"] = "top" if (n >= 2 and sh == 1) else "bottom" if (n >= 2 and sh == n) else "middle"
                    pre = f"{k}문 " if n_door > 1 else ""
                    d["slot_name"] = f"{pre}{sh}단-{'뒤' if back else ''}{j:02d}"
    return items, max(d["n_sh"] for d in items)


SETPOINT = {"fridge_1": 3.5, "fridge_2": 4.0, "fridge_3": 2.5, "fridge_4": 4.5}   # 가짜 설정 온도


def sensor_feed(fridge, seed):
    """가운데 단 센서 가짜 기록 72시간 (이 데모 전용, 다른 데이터와 연결 안 함)"""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2026-11-26 00:00", periods=72, freq="h")
    x = SETPOINT[fridge] + 0.6 * np.sin(np.arange(72) * 2 * np.pi / 1.7)          # 압축기 켜짐/꺼짐
    open_h = (t.hour >= 11) & (t.hour <= 22)
    x = x + open_h * rng.uniform(0.3, 1.2, 72)                                       # 영업시간 문 열림
    if fridge == "fridge_4":                                                         # 둘째 날 오후 문이 덜 닫힘
        x = x + np.where((np.arange(72) >= 38) & (np.arange(72) < 50), np.linspace(1, 5, 72)[38:50].mean() + 2.0, 0)
    x = x + rng.normal(0, 0.15, 72)
    return t.strftime("%m-%d %H시").tolist(), x.round(2)


def lag(air, t0):
    out, x = [], t0
    k = 1 - np.exp(-1 / TAU_H)
    for a in air:
        x = x + k * (a - x)
        out.append(round(float(x), 2))
    return out


def draw(path, items, out_path):
    im = Image.open(path).convert("RGB")
    W = im.width
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", max(14, W // 70))
    except OSError:
        font = ImageFont.load_default()
    for d in items:
        x1, y1, x2, y2 = d["box"]
        dr.rectangle([x1, y1, x2, y2], outline=(201, 164, 92), width=max(2, W // 400))
        label = d["slot_name"]
        tw = dr.textlength(label, font=font)
        dr.rectangle([x1, y1, x1 + tw + 8, y1 + font.size + 6], fill=(15, 42, 32))
        dr.text((x1 + 4, y1 + 2), label, fill=(246, 241, 231), font=font)
    im.save(out_path, quality=85)
    return im.width, im.height


def main():
    from ultralytics import YOLO
    os.makedirs(OUT, exist_ok=True)
    model = YOLO(os.path.join(HERE, "models", "yolov8n.pt"))
    src = pd.read_csv(os.path.join(IMG, "SOURCES.csv")).set_index("file")
    rng = np.random.default_rng(3)
    air_of = {}
    for i, fr in enumerate(sorted(SETPOINT)):
        times, mid = sensor_feed(fr, i)
        air_of[fr] = {lv: (mid + off + rng.normal(0, 0.15, len(mid))).round(2) for lv, off in SHELF_OFF.items()}
    reg = {"next": 1, "fridges": {}}
    frames = []
    photos = sorted(glob.glob(os.path.join(IMG, "fridge_*.jpg")))
    # 시연용 두 번째 장면: 1번 사진을 2% 옮겨 자른 것 (카메라 흔들림) -> 아이디 유지 확인
    shot2 = os.path.join(OUT, "fridge_1_pm.jpg")
    im = Image.open(photos[0]); dx = int(im.width * 0.02)
    im.crop((dx, 0, im.width, im.height)).save(shot2, quality=90)
    plan = [(p, os.path.basename(p)[:-4], "오전 10시") for p in photos] + [(shot2, "fridge_1", "오후 6시 (카메라 2% 흔들림)")]
    for path, fridge, when in plan:
        dets, (H, W) = detect(model, path)
        items, n_sh = assign_slots(dets)
        prev = reg["fridges"].get(fridge, [])
        used = set()
        for d in items:   # 이전 사진과 위치로 아이디 이어 주기 (사진 크기 대비 정규화한 중심 거리)
            cx, cy = (d["box"][0] + d["box"][2]) / 2 / W, (d["box"][1] + d["box"][3]) / 2 / H
            if "pm" in os.path.basename(path):   # 왼쪽 2%를 잘라 낸 만큼 원래 좌표로 되돌려 비교 (실제론 냉장고 테두리로 정렬)
                cx = cx * 0.98 + 0.02
            best, bd = None, 0.06
            for p in prev:
                dist = np.hypot(p["cx"] - cx, p["cy"] - cy)
                if dist < bd and p["id"] not in used:
                    best, bd = p, dist
            if best:
                d["id"], d["matched"] = best["id"], True
            else:
                d["id"], d["matched"] = f"BT-{reg['next']:04d}", False
                reg["next"] += 1
            used.add(d["id"])
            d["cx"], d["cy"] = cx, cy
        if not prev:
            reg["fridges"][fridge] = [dict(id=d["id"], cx=d["cx"], cy=d["cy"], slot=d["slot_name"]) for d in items]
        out_name = os.path.basename(path).replace(".jpg", "_boxes.jpg")
        if os.path.dirname(path) != OUT:   # 화면은 원본 사진 위에 상자를 그리므로 원본도 같이 둠
            Image.open(path).save(os.path.join(OUT, os.path.basename(path)), quality=88)
        w, h = draw(path, items, os.path.join(OUT, out_name))
        bottles = []
        shelf_air = air_of[fridge]
        for d in items:
            air = shelf_air[d["level"]] + (0.3 if d["front"] else 0)
            bt = lag(air, float(air[0]) + rng.normal(0, 0.3))
            x1, y1, x2, y2 = d["box"]
            bottles.append(dict(id=d["id"], slot=d["slot_name"], door=d["door"], shelf=d["shelf"], level=d["level"], front=bool(d["front"]),
                                conf=round(d["conf"], 2), matched=d["matched"],
                                box=[round(x1 / W, 4), round(y1 / H, 4), round(x2 / W, 4), round(y2 / H, 4)],
                                temp_now=bt[-1], temp_max72=max(bt), temp=bt))
        meta = src.loc[os.path.basename(photos[0]) if "pm" in path else os.path.basename(path)]
        frames.append(dict(fridge=fridge, when=when, image=out_name, raw=os.path.basename(path), w=w, h=h, n_shelves=n_sh,
                           shelf_air={k: v.tolist() for k, v in shelf_air.items()},
                           n_bottles=len(bottles), n_matched=sum(b["matched"] for b in bottles), bottles=bottles,
                           credit=f"{meta.title.replace('File:', '')} · {meta.artist} · {meta.license} (Wikimedia Commons)",
                           credit_url=meta.page))
        print(fridge, when, "병", len(bottles), "단", n_sh, "아이디 이어짐", sum(b["matched"] for b in bottles))
    json.dump(reg, open(REG, "w"), ensure_ascii=False, indent=1)
    json.dump(dict(times=times, sensor="가짜 72시간 기록 (이 데모 전용)", tau_h=TAU_H,
                   frames=frames), open(os.path.join(OUT, "fridge.json"), "w"), ensure_ascii=False)
    print("저장", OUT)


if __name__ == "__main__":
    main()
