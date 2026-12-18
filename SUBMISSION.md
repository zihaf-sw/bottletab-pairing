# BottleTab 음식-술 페어링 추천 (머신러닝 과제) 제출 파일

- 제작: 지하프 · 문의: zihaf.sw@gmail.com
- 보고서: https://claude.ai/artifact/2pAgaqt4LG8bbfSCbgKMCu

## 손님 화면 열기
```
python3 -m http.server 8765 --directory web
```
브라우저에서 http://localhost:8765 접속.

## 들어 있는 것
| 폴더/파일 | 내용 |
|---|---|
| `*.py` | 수집·전처리·학습·평가·화면 데이터 생성 코드 (README.md 참고) |
| `web/` | 손님 화면 (index.html + 미리 계산한 추천 recs.json) |
| `data_pairing/` | 학습용 술-음식 페어링 데이터, 실제 판매가 카탈로그, 상품 사진 주소 |
| `models/` | 학습된 모델(joblib), 성능 지표(metrics*.json), 튜닝·라벨 비교 기록 |
| `external/` | 외부 출처에서 정리한 CSV (KATI, 술담화, 키햐, 데일리샷, X-Wines, beerdic, craftbeer, 만개의레시피 등) |
| `data/` | 메뉴 목록(dishes.csv) 및 가게 재고 시뮬레이션 데이터(재고 모드·기존 평가용) |
| `outputs/` | 추천 결과 예시 |

## 크기 때문에 뺀 것 (코드로 다시 만들 수 있음)
- `external/*/raw/`, `external/dailyshot/raw_reviews/` : 쇼핑몰·사이트 원본 페이지 저장본 (약 1.9GB)
- `data_pairing/liquor_food_pairs_all.csv` (176MB) : `python3 build_traditional_pairing.py` 로 재생성
- `models/oof.csv` (160MB) : `pairing_recommender.py` 학습 시 재생성
- `external/xwines_full/XWines_Full_100K_wines.zip` : 같은 폴더 CSV와 중복
- `data_v2/` : 딥러닝 과제(③ 품질 예측)용 시뮬레이션 데이터, 이번 과제와 무관
