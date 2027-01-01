# 이커머스 고객 구매 분석

거래 4,743건과 상품 이미지 3,584장을 결합해 고객 200명의 구매 패턴을 분석했다. VIP 44명이 전체 구매금액의 약 59%를 차지했다.

## 실행 결과

[전체 실행 기록](notebooks/results/run.txt) · [코드와 출력이 저장된 보고서](notebooks/analysis_report.ipynb) · [차트 생성 코드](notebooks/analysis_report.ipynb#거래-분포와-상관관계)

거래 원본은 4,743행 × 10열이다. 수치형(price, sales_channel_id), 범주형(category, product_type_name), 날짜형(order_date), 텍스트(product_name, detail_desc), 이미지 배열(product_images.npz의 3,584 × 32 × 32 × 3)을 사용했다. 앞자리 0을 보존하기 위해 article_id를 문자열로 읽었다.

![가격 히스토그램, IQR 보정 전후 박스플롯, 범주별 막대그래프, 월별 구매금액 라인차트, 산점도, 상관계수 히트맵](notebooks/results/eda.png)

가격 평균은 0.027135, 중앙값은 0.025407, 표준편차는 0.017071이다. 상위 가격이 평균을 끌어올리므로 대표 가격을 비교할 때 중앙값을 함께 본다.

| 피어슨 상관계수 | 해석과 활용 |
|---|---|
| 가격 × 이미지 평균 −0.160 | 픽셀 평균이 높을수록 가격이 낮은 경향은 약하다. 촬영 배경과 상품 유형을 통제한 뒤 가격과의 관계를 다시 확인한다. |
| 가격 × 상품명 단어 수 0.029 | 선형 관계가 거의 없어 단어 수만으로 가격대를 예측하기 어렵다. 소재와 상품 유형의 추가 설명력을 비교한다. |

같은 상품이 반복될수록 상관계수에 더 큰 영향을 준다. 상품별로 한 번씩만 집계하면 결과가 달라질 수 있다.

<details>
<summary>필수 차트 6종 생성 코드 · 노트북 실행 순서 9</summary>

~~~python
sns.set_theme(style='whitegrid')
fig, axes = plt.subplots(3, 2, figsize=(13, 12), layout='constrained')
hist, box, bar, line, scatter, heat = axes.flat
sns.histplot(data=clean, x='price', bins=40, ax=hist)
sns.boxplot(data=metrics[['price', 'price_clipped']], orient='h', ax=box)
categories = clean.category.value_counts().head(8)
categories.sort_values().plot.barh(ax=bar, color='teal', xlabel='Items')
monthly = clean.resample('MS', on='order_date').amount.sum()
monthly.plot(ax=line, ylabel='Monthly amount', marker='o')
sns.scatterplot(data=clean, x='image_mean', y='price', alpha=.25, ax=scatter)
sns.heatmap(metrics.corr(), annot=True, fmt='.2f', center=0, cmap='vlag', ax=heat)
hist.set(title='Price distribution', xlabel='Price', ylabel='Items')
box.set(title='IQR adjustment', xlabel='Price', ylabel='Processing stage')
bar.set(title='Top categories', ylabel='Category', xlabel='Items')
line.set(title='Monthly purchases', xlabel='Month', ylabel='Amount')
scatter.set(title='Brightness and price', xlabel='Mean pixel value', ylabel='Price')
heat.set(title='Pearson correlations', xlabel='Feature', ylabel='Feature')
assert all(ax.get_title() and ax.get_xlabel() and ax.get_ylabel() for ax in axes.flat)
plt.show()
~~~
</details>

## 실행 방법

1. Windows에서 Python 3.13으로 프로젝트 루트에서 아래 명령을 실행한다.

   ```powershell
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

2. Kaggle의 H&M Personalized Fashion Recommendations 데이터셋에서 추출 및 가공한 orders.csv와 product_images.npz를 data 폴더에 넣는다. 데이터 재배포 제한을 고려하여 해당 파일은 Git에서 제외했다.
3. VS Code에서 [분석 보고서](notebooks/analysis_report.ipynb)를 열고 .venv 커널로 Run All을 실행한다. 한글 그래프는 맑은 고딕을 사용한다.

## 분석 기준

### DataAnalyzer의 설계

| 메서드 | 책임과 분리 이유 |
|---|---|
| load_data | 거래 날짜와 ID 형식을 고정해 이미지 없이도 원본을 탐색한다. |
| extract_features | 상품명 단어 수와 이미지 평균·표준편차를 상품 ID로 연결한다. 같은 상품이 여러 번 팔려도 이미지는 한 번만 계산한다. |
| handle_missing / handle_missing_values | 두 과제 표기 모두 같은 대치 로직을 호출한다. group_col과 strategy를 인자로 받아 상품 유형별 중앙값과 범주별 평균을 비교할 수 있다. |
| detect_outliers | column과 threshold로 탐지 대상을 바꾸고 원본과 보정값을 함께 보존해 임계값에 따른 차이를 확인한다. |
| clean_data | 대치 후 이상치를 검사하는 순서를 재사용한다. 보고서에서는 단계별 변화를 측정하려고 두 메서드를 따로 호출한다. |
| summarize | 선택한 열의 기술통계를 계산해 원가격과 보정 가격에 같은 기준을 적용한다. |
| calculate_rfm | 고객·날짜·금액 열 이름을 받아 이미지 처리와 독립적으로 고객별 집계와 등급 산정을 수행한다. |

### 결측치와 이상치 판단

상품 설명 19건은 유형별 최빈값으로 채워 실제로 쓰인 문구를 유지한다. 이미지 누락 26건은 유형별 중앙값으로 채워 극단적인 밝기의 영향을 줄인다. 해당 유형에 관측값이 없으면 전체 중앙값 또는 설명용 Unknown을 쓴다. 반복 구매가 많은 상품이 대치 기준에 더 많이 반영된다. 이미지 평균의 표준편차가 32.40에서 32.34로 감소했다. 대치가 그룹 차이를 과장하거나 분산을 줄일 수 있어 결측 행을 제외한 상관계수와 비교할 필요가 있다.

Q1 0.015237과 Q3 0.033881의 차이인 IQR에 1.5를 곱해 양쪽 경계를 정했다. 정규분포를 가정하는 평균 ± 3표준편차 방식에 비해 극단값이 기준을 덜 움직인다. 가격처럼 오른쪽 꼬리가 긴 분포에서는 정상 고가 상품까지 탐지할 수 있다. 박스플롯에서 최대값이 0.174305에서 0.061847로 줄고 평균도 0.027135에서 0.026376으로 내려간다. 실제 구매력을 과소평가할 수 있어 보정값은 분포 비교에 쓴다.

### 이미지 연산과 규모 확장

image_mean은 전체 밝기, image_std는 픽셀값의 변동, word_count는 상품명에 담긴 정보량을 근사한다. NumPy의 mean과 std가 높이·너비·채널 축을 한 번에 집계하면 픽셀마다 Python 루프를 호출하는 비용이 줄어든다. 연속 메모리를 순서대로 읽으면 캐시 활용에 유리하고 환경에 따라 SIMD로 여러 값을 동시에 처리할 수 있다.

이미지가 늘면 압축 해제와 표준편차 계산용 임시 배열이 메모리를 많이 쓴다. 배열을 여러 파일로 나누고 배치별로 상품 ID와 통계만 저장한다. 독립된 파일을 여러 프로세스로 처리하되 메모리와 디스크 처리량을 측정해 동시 작업 수를 제한한다. 탐색 단계에서는 상품 유형별로 비례 표본을 뽑고 최종 집계에는 전체 거래를 사용한다.

### 고객군과 실험 우선순위

![고객군별 인원](notebooks/results/rfm.png)

최근 구매일이 가까울수록 R이 높고 구매일 수와 누적금액이 클수록 F와 M이 높다. 5분위 점수는 구매 주기와 금액 단위가 달라도 상위 40%에 유지 예산을 배정하고 중간 20%를 일반 관리 대상으로 두기 위해 택했다. 동점은 평균 순위를 공유하므로 그룹 크기가 달라진다. 아래 순서대로 먼저 해당하는 조건을 적용한다.

| 조건 | 고객군 | 우선순위와 평가 지표 |
|---|---|---|
| R, F, M 모두 4 이상 | VIP 44명 | 1순위, 고객당 순구매금액 |
| R ≤ 2, M ≥ 4 | 이탈 위험 고액 13명 | 2순위, 30일 재구매율 |
| 나머지 R ≤ 2 | 휴면 67명 | 5순위, 복귀 고객당 비용 |
| 나머지 R ≥ 4 | 최근 구매 37명 | 3순위, 추가 구매일 수 |
| R = 3 | 일반 39명 | 4순위, 30일 구매 전환율 |

VIP는 구매금액 비중이 커 먼저 검증한다. 이탈 위험 고액 고객의 누적 구매금액은 18.53으로 휴면 전체의 7.17보다 커 복귀 실험을 먼저 배정한다. 기존 안내를 받는 대조군과 고객 단위로 1:1 배정하고 30일 후 차이와 신뢰구간을 보고한다. 할인 비용과 반품을 차감한 이익이 감소하면 확대를 보류한다.

### 이탈 예측으로 확장

분석일 이전 180일간 거래한 고객 중 이후 60일간 구매가 없으면 이탈 후보로 정의한다. 최근 구매 경과일, 구매일 수, 누적금액, 평균 구매 간격, 상품 범주 수와 채널 비중을 기준일 이전 기록으로 계산한다. 60일의 추적 기간이 확보된 과거 기준일만 사용하고 학습 기간과 평가 기간이 겹치지 않게 나눈다. 고객 200명으로는 추정 오차가 클 수 있어 추가 고객을 확보한 뒤 상위 위험 고객 10%의 실제 미구매 비율을 기존 R 점수 기준과 비교한다.

### 데이터 출처 및 구성

- 데이터셋: H&M Personalized Fashion Recommendations
- 출처: [Kaggle](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data)

원본 데이터셋에서 고객 200명의 거래 기록을 추출하고 상품 정보를 결합하여 분석용 데이터셋을 구성했다.

- orders.csv: 거래 데이터 4,743행, 10개 컬럼
- product_images.npz: 상품 이미지 3,584장의 NumPy 배열 (3584, 32, 32, 3)

상품 이미지는 32×32 RGB 배열로 가공하고 article_id를 기준으로 거래 데이터와 결합했다.

## 고객군별 실행 제안

각 실험은 고객군 내에서 무작위로 대조군을 두고 30일간 비교한다.

| 대상과 근거 | 실행과 기대 효과 | 검증에 필요한 데이터 |
|---|---|---|
| VIP 44명이 구매금액의 59%를 차지한다. | 신상품을 먼저 공개해 고객당 구매금액 증가를 기대한다. | 반품 내역을 반영해 순구매금액 차이가 유지되는지 확인한다. |
| 이탈 위험 고액 고객 13명은 마지막 구매 후 평균 305일이 지났다. | 선호 유형의 재입고 알림으로 재구매율을 높인다. | 알림 도달 기록과 후속 거래가 필요하다. 표본이 작아 여러 기간에 반복한다. |
| 최근 구매 그룹은 평균 구매일 수가 3.22일로 VIP의 17.84일보다 적다. | 마지막 구매와 어울리는 상품을 추천해 추가 구매일 수를 늘린다. | 추천 노출 기록을 수집하고 대조군과 구매일 수가 같으면 효과 가설을 기각한다. |

## 전처리와 고객 분류

[DataAnalyzer](src/pipeline.py)가 상품 ID로 이미지 통계를 연결하고 상품 유형별로 결측치를 채운다. 가격 이상치 182건은 보정 전후를 비교하고 구매금액에는 원가격을 반영한다.

2020년 9월 23일 기준으로 마지막 구매 후 경과일, 서로 다른 구매일 수, 누적 구매금액을 계산한다. 보고서에 고객군별 요약과 마케팅 실험 제안을 정리했다.
