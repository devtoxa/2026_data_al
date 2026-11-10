> 이 문서는 `notebooks/05_EDA_그룹비교.ipynb`의 설명과 코드를 옮긴 것입니다. 그래프는 노트북에서 확인하세요.

# 5차시. 탐색적 분석: 그룹 비교와 시각화

**학습 목표**
- groupby와 pivot_table로 집단을 비교한다.
- 교차표로 범주형 변수의 관계를 본다.
- 표본 수와 클래스 불균형을 함께 점검한다.

**오늘의 현장 질문**: 어느 권역과 품목의 정시율을 먼저 개선할까?

**사용 데이터**: 가상 배송 데이터, 실제 데이터: 부산항만공사 외내항 컨테이너 통합 집계(2025년, 공공데이터포털)

**수업 흐름(50분)**: 강의 15분 → 가상 데이터 실습 20분 → 실제 데이터 실습 15분

### 예제 5-1. 실습 환경 준비

**목적** 모든 차시에서 같은 라이브러리와 그래프 설정을 사용합니다. 이 셀을 가장 먼저 실행하세요.

**코드 설명**
- `import ...`: 필요한 라이브러리를 불러옵니다. `as pd`처럼 별칭을 붙이면 이후 코드를 짧게 쓸 수 있습니다.
- `plt.rcParams["font.family"] = font`: 운영체제에 맞는 한글 글꼴을 지정합니다. 코랩·리눅스에서는 나눔글꼴을 먼저 설치해야 합니다.
- `pd.set_option("display.float_format", ...)`: 실수 출력 형식을 통일합니다. 값 자체는 바뀌지 않고 화면 표시만 바뀝니다.
- `DATA = Path("../data") ...`: 실행 위치가 달라도 데이터 폴더를 찾도록 경로를 고릅니다.
- `sys.version_info[:2] != (3, 12)`: 파이썬 주 버전과 부 버전을 확인해, 3.12가 아니면 커널을 바꾸라고 안내합니다.

```python
# ── 분석 라이브러리 불러오기 ─────────────────────────────
import platform                      # 운영체제를 확인해 한글 글꼴을 고르기 위해 사용
import sys                           # 현재 실행 중인 파이썬 버전을 확인하기 위해 사용
from pathlib import Path             # 운영체제에 상관없이 파일 경로를 다루는 도구

import numpy as np                   # 수치 계산
import pandas as pd                  # 표 형태 데이터 처리
import matplotlib.pyplot as plt      # 기본 그래프
import seaborn as sns                # 통계 그래프

# ── 그래프 기본 설정 ─────────────────────────────────────
sns.set_theme(style="whitegrid")     # 격자가 있는 깔끔한 배경 (글꼴을 초기화하므로 글꼴 설정보다 먼저 호출)
font = {"Windows": "Malgun Gothic", "Darwin": "AppleGothic"}.get(platform.system(), "NanumGothic")
plt.rcParams["font.family"] = font   # 한글이 네모로 깨지지 않도록 글꼴 지정
plt.rcParams["axes.unicode_minus"] = False   # 축의 마이너스 기호 깨짐 방지
plt.rcParams["figure.figsize"] = (9, 4)      # 그래프 기본 크기(가로, 세로 인치)
pd.set_option("display.max_columns", 30)     # 표를 출력할 때 열을 30개까지 표시
pd.set_option("display.float_format", "{:,.3f}".format)  # 실수는 천 단위 쉼표와 소수 셋째 자리로 표시

# ── 데이터 폴더 찾기 ─────────────────────────────────────
# notebooks 폴더에서 실행하면 ../data, 과정 폴더에서 실행하면 data를 사용합니다.
DATA = Path("../data") if Path("../data").exists() else Path("data")
REAL = DATA / "real"                 # 실제 물류 데이터가 있는 하위 폴더
print("데이터 폴더:", DATA)

# ── 실습 환경 확인 ───────────────────────────────────────
print("Python 버전:", sys.version.split()[0])   # 3.12.x가 나와야 합니다.
if sys.version_info[:2] != (3, 12):              # 다른 버전이면 안내 문구 출력
    print("주의: 커널을 .venv(Python 3.12)로 바꾸세요.")
```

실행 결과:

```text
데이터 폴더: ..\data
Python 버전: 3.12.10
```

**결과 읽는 법** 데이터 폴더 경로와 `Python 버전: 3.12.x`가 출력되면 정상입니다. `ModuleNotFoundError`가 나면 오른쪽 위 커널을 `.venv`로 바꾸고, 데이터 파일을 찾지 못하면 노트북 위치를 확인하세요.

---
## A. 가상 데이터: 운영 KPI 비교

### 예제 5-2. 집단별 KPI 표

**목적** 명명 집계를 쓰면 보고서에 바로 쓸 수 있는 표가 나옵니다.

**코드 설명**
- `새이름=("열", "함수")`: 명명 집계입니다. 어떤 열을 어떻게 집계할지와 결과 이름을 함께 정합니다.
- `정시율=("on_time", "mean")`: 이진 변수의 평균은 1의 비율입니다.

```python
ship = pd.read_csv(DATA / "shipments_clean.csv", parse_dates=["order_datetime"])
kpi = ship.groupby("region_type").agg(                # 지역 유형별 집계
    건수=("shipment_id", "count"),                    # 표본 수는 항상 함께 표시
    평균배송=("delivery_min", "mean"),
    중앙값배송=("delivery_min", "median"),
    정시율=("on_time", "mean"),                       # 0/1의 평균 = 비율
    평균평점=("customer_rating", "mean"),
    평균비용=("delivery_cost_krw", "mean"),
).sort_values("정시율")
kpi.round(2)
```

실행 결과:

```text
건수    평균배송   중앙값배송   정시율  평균평점       평균비용
region_type                                             
도서산간          407 206.240 188.400 0.500 3.430 43,653.860
도심           3297  62.190  60.400 0.690 4.200 12,474.460
교외           2296  93.060  87.900 0.710 4.040 19,490.940
```

**결과 읽는 법** 도서산간의 정시율이 가장 낮고 평점도 가장 낮습니다. 다만 건수가 적으므로 전체 영향도는 따로 따져야 합니다.

### 예제 5-3. 피벗 히트맵: 어디가 문제인가

**목적** 두 범주의 조합을 보면 숨은 약점이 드러납니다.

**코드 설명**
- `pivot_table(index, columns, values, aggfunc)`: 행과 열 기준으로 값을 집계해 표를 만듭니다.
- `annot=True, fmt=".1%"`: 칸에 값을 백분율로 씁니다.
- `aggfunc="count"`: 같은 틀에 표본 수를 계산합니다. 작은 칸의 차이는 우연일 수 있습니다.

```python
pv = ship.pivot_table(index="center", columns="region_type",
                      values="on_time", aggfunc="mean")   # 센터×지역 정시율
sns.heatmap(pv, annot=True, fmt=".1%", cmap="RdYlGn", vmin=0.4, vmax=0.8)  # 값을 표시한 색상 표
plt.title("센터 × 지역 유형 정시율"); plt.xlabel(""); plt.ylabel(""); plt.show()
print(ship.pivot_table(index="center", columns="region_type", values="on_time", aggfunc="count"))  # 조합별 표본 수
```

실행 결과:

```text
region_type    교외  도서산간    도심
center                       
수도권HUB       1070   199  1478
영남HUB         465    79   698
충청HUB         479    75   670
호남HUB         278    54   448
```

**결과 읽는 법** 센터 차이보다 지역 유형 차이가 훨씬 큽니다. 도서산간 칸은 표본이 적어 흔들림이 큽니다.

### 예제 5-4. 교차표와 비율

**목적** 범주형끼리의 관계는 개수가 아니라 비율로 비교합니다.

**코드 설명**
- `pd.crosstab(a, b, normalize="index")`: 행(품목)마다 합이 1이 되도록 정규화합니다. `columns`, `all`도 쓸 수 있습니다.

```python
ct = pd.crosstab(ship["category"], ship["customer_rating"], normalize="index")  # 행 기준 비율
ct.round(3)
```

실행 결과:

```text
customer_rating  1.000  2.000  3.000  4.000  5.000
category                                          
가전               0.031  0.071  0.130  0.439  0.329
생활용품             0.028  0.044  0.104  0.445  0.378
식품(냉장)           0.028  0.043  0.111  0.441  0.379
의약품              0.019  0.037  0.088  0.478  0.378
패션               0.028  0.049  0.105  0.442  0.375
```

**결과 읽는 법** 품목 간 평점 분포가 비슷합니다. 평점이 품목보다 다른 요인과 더 관련이 있을 수 있다는 단서입니다.

### 예제 5-5. 거리 구간별 정시율

**목적** 연속형을 구간으로 나누면 집단 비교가 쉬워집니다.

**코드 설명**
- `pd.qcut(열, 5)`: 분위수 기준으로 건수가 같은 5개 구간으로 나눕니다. 폭이 같은 구간은 `pd.cut`을 씁니다.
- `observed=True`: 실제로 있는 구간만 집계합니다.

```python
ship["dist_group"] = pd.qcut(ship["distance_km"], 5)    # 거리를 건수가 같은 5개 구간으로 분할
rate = ship.groupby("dist_group", observed=True)["on_time"].mean()  # 구간별 정시율
rate.plot(kind="bar", color="#4C78A8"); plt.ylim(0, 1)
plt.title("거리 5분위별 정시율"); plt.ylabel("정시율"); plt.xlabel("거리 구간(km)"); plt.xticks(rotation=30); plt.show()
rate.round(3)
```

실행 결과:

```text
dist_group
(2.599, 11.4]   0.914
(11.4, 16.3]    0.793
(16.3, 23.3]    0.688
(23.3, 36.7]    0.689
(36.7, 262.5]   0.338
Name: on_time, dtype: float64
```

**결과 읽는 법** 약속 시간이 지역 유형별로 고정되어 있어 먼 배송일수록 정시율이 떨어집니다. 10차시 개선안의 근거입니다.

### 예제 5-6. 클래스 불균형 점검

**목적** 분류 모델을 만들기 전 타깃 비율을 꼭 봅니다.

**코드 설명**
- `1 - 평균`: 다수 클래스만 예측하는 모델의 정확도입니다.

```python
print(ship["damage_flag"].value_counts())                 # 파손 건수
print("파손 비율:", round(ship["damage_flag"].mean(), 4))
print("전부 '정상'으로 찍을 때 정확도:", round(1 - ship["damage_flag"].mean(), 4))
```

실행 결과:

```text
damage_flag
0    5893
1     107
Name: count, dtype: int64
파손 비율: 0.0178
전부 '정상'으로 찍을 때 정확도: 0.9822
```

**결과 읽는 법** 파손 모델은 아무것도 학습하지 않아도 정확도가 98%에 이릅니다. 그래서 재현율, F1 같은 지표가 필요합니다.

---
## B. 실제 데이터: 부산항 물동량 구조 분석

### 예제 5-7. 부두 순위와 점유율

**목적** 실제 데이터로 파레토 관점의 비교를 해 봅니다.

**코드 설명**
- `.cumsum()`: 누적 합을 계산합니다. 상위 몇 개 부두가 전체의 몇 %인지 볼 수 있습니다.

```python
busan = pd.read_csv(REAL / "busan_container_2025.csv", encoding="utf-8-sig")  # 공공데이터포털 원본 CSV 읽기
busan = busan.rename(columns={          # 다루기 쉬운 영어 열 이름으로 변경 (원본 파일은 그대로 유지)
    "연도": "year", "월": "month", "분기": "quarter", "청코드": "port_area",
    "외내항구분": "route", "수출입구분": "flow", "시설코드": "terminal_code",
    "시설명": "terminal", "부두구분명": "berth_type", "아외국구분": "ship_nation",
    "적공구분": "load_state", "컨테이너수(10피트)": "c10", "컨테이너수(20피트)": "c20",
    "컨테이너수(40피트)": "c40", "컨테이너수(기타)": "c_etc",
    "전체개수": "boxes", "전체물동량": "teu"})
t = busan.groupby("terminal")["teu"].sum().sort_values(ascending=False)  # 부두별 총량 순위
share = pd.DataFrame({"TEU": t, "점유율": t / t.sum(), "누적점유율": (t / t.sum()).cumsum()})
share.round(3)
```

실행 결과:

```text
TEU   점유율  누적점유율
terminal                      
신항2부두     4986485 0.200  0.200
신항1부두     3044969 0.122  0.323
신항3부두     2813785 0.113  0.436
신선대 부두    2782891 0.112  0.548
신항4부두     2510958 0.101  0.649
신항5부두     2438252 0.098  0.747
감만부두      1990828 0.080  0.827
신항6부두     1715749 0.069  0.896
신감만부두     1213876 0.049  0.944
신항7부두     1093271 0.044  0.988
7 부두       150047 0.006  0.994
국제여객터미널     94872 0.004  0.998
신항다목적부두     34651 0.001  1.000
자성대 부두       5011 0.000  1.000
제일제당부두       2298 0.000  1.000
한진해운부두       1495 0.000  1.000
동양해운부두       1132 0.000  1.000
동성실업부두       1024 0.000  1.000
도양물류부두        335 0.000  1.000
감천동원부두        211 0.000  1.000
한일물류부두        176 0.000  1.000
동부고속부두        102 0.000  1.000
남외항 박지         29 0.000  1.000
기타             18 0.000  1.000
북항크루즈터미널       14 0.000  1.000
감천중앙부두          2 0.000  1.000
```

**결과 읽는 법** 상위 부두 몇 곳에 물량이 집중되어 있습니다. 평균 부두라는 표현은 의미가 약합니다.

### 예제 5-8. 권역 × 물동 유형 비교

**목적** 북항과 신항의 역할 차이를 봅니다.

**코드 설명**
- `fill_value=0`: 조합에 값이 없으면 0으로 채웁니다.
- `pv.div(pv.sum(axis=1), axis=0)`: 각 행을 행 합계로 나눠 비율로 만듭니다.
- `kind="barh", stacked=True`: 가로 누적 막대입니다.

```python
pv = busan.pivot_table(index="port_area", columns="flow", values="teu", aggfunc="sum", fill_value=0)  # 권역×유형 합계
print((pv.div(pv.sum(axis=1), axis=0)).round(3))    # 행 기준 비율 표
pv.plot(kind="barh", stacked=True, figsize=(9, 3.2), colormap="tab20c")  # 누적 가로 막대
plt.title("권역별 물동 유형 구성 (TEU)"); plt.xlabel("TEU"); plt.ylabel(""); plt.show()
```

실행 결과:

```text
flow         수입  수입환적    수출  수출환적
port_area                        
감천        0.262 0.455 0.258 0.025
북항        0.332 0.176 0.317 0.174
신항        0.176 0.320 0.185 0.319
```

**결과 읽는 법** 신항은 환적이 약 64%, 북항은 수출입이 약 65%입니다. 권역마다 역할이 다릅니다. 물동량이 매우 적은 감천의 비율은 절대량과 함께 읽어야 합니다.

### 예제 5-9. 적컨·공컨의 월별 추이

**목적** 두 집단의 시점별 변화를 나란히 봅니다.

**코드 설명**
- `m["공컨비율"] = ...`: 두 열로 비율을 계산해 새 열로 넣습니다.
- `m[["적컨", "공컨"]]`: 대괄호 두 겹으로 여러 열을 선택합니다.

```python
m = busan.pivot_table(index="month", columns="load_state", values="teu", aggfunc="sum")  # 월×적공 합계
m["공컨비율"] = m["공컨"] / (m["공컨"] + m["적컨"])     # 공컨 비율 파생
print(m.round(3))
ax = m[["적컨", "공컨"]].plot(marker="o"); ax.set_title("적컨·공컨 월별 TEU"); ax.set_ylabel("TEU"); plt.show()
```

실행 결과:

```text
load_state      공컨       적컨  공컨비율
month                            
1           362117  1763969 0.170
2           351425  1618701 0.178
3           408337  1758098 0.188
4           378725  1755350 0.177
5           472226  1758268 0.212
6           358069  1704901 0.174
7           356003  1757375 0.168
8           324613  1622663 0.167
9           374737  1654670 0.185
10          358438  1628588 0.180
11          357469  1671181 0.176
12          365878  1720680 0.175
```

**결과 읽는 법** 5월의 공컨 비율(21.2%)이 다른 달보다 높습니다. 실제 데이터에는 원인이 적혀 있지 않으므로, 변화를 발견한 뒤 현업 정보로 원인을 확인해야 합니다.

---
## 연습문제 (정답은 `11_연습문제_정답.ipynb`)

**문제 1.** 가상 데이터에서 `category`별 정시율과 평균 평점, 건수를 구하고 정시율 낮은 순으로 정렬하세요.

**문제 2.** `rain_mm > 0`인 날과 아닌 날의 정시율을 비교하세요.

**문제 3.** 부산항 데이터에서 부두별 공컨 TEU 비율을 구해, 총 TEU 10만 이상인 부두만 공컨 비율이 높은 순으로 보여 주세요.

---
## 정리

- 집단 비교표에는 표본 수를 함께 씁니다.
- 범주형 비교는 개수보다 비율로 합니다.
- 분류 문제는 클래스 비율을 먼저 확인합니다.

**다음 수업·AI 모델링과의 연결**: 집단 차이가 큰 범주는 유력한 피처 후보이고, 불균형은 평가지표 선택을 좌우합니다.
