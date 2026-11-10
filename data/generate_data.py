# -*- coding: utf-8 -*-
"""
스마트물류 실습 데이터 생성 스크립트 (교육용 합성 데이터)

실제 기업 데이터가 아니라, 수업 목표에 맞는 패턴을 일부러 심어 만든 가상 데이터입니다.
같은 시드를 쓰므로 몇 번을 실행해도 똑같은 파일이 만들어집니다.

생성 파일
  shipments_raw.csv    : 배송 건 단위 원본 (품질 문제 포함)
  shipments_clean.csv  : 2차시 정제 규칙을 적용한 파일 (3차시 이후 사용)
  center_daily.csv     : 물류센터 일별 운영 지표 (8~10차시 사용)

실행: python generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
HERE = Path(__file__).resolve().parent
CENTERS = ["수도권HUB", "충청HUB", "영남HUB", "호남HUB"]


def seasonal_temperature(dates, rng):
    """날짜별 외기온(℃): 8월 초에 가장 덥고 1월 말에 가장 추운 사인 곡선 + 잡음"""
    day = dates.day_of_year.to_numpy()
    return 13 + 14 * np.sin(2 * np.pi * (day - 110) / 365) + rng.normal(0, 2.5, len(day))


def make_shipments(n=6000, seed=SEED):
    """배송 건 단위 원본 데이터를 만든다."""
    rng = np.random.default_rng(seed)
    all_days = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    temp_by_day = pd.Series(seasonal_temperature(all_days, rng), index=all_days)
    rain_by_day = pd.Series(
        np.where(rng.random(len(all_days)) < 0.25, rng.gamma(1.2, 9, len(all_days)), 0.0),
        index=all_days,
    )

    # 주문일: 11~12월 성수기에 더 많이 뽑히도록 가중치를 준다.
    w = np.where(all_days.month.isin([11, 12]), 1.5, 1.0)
    days = rng.choice(all_days, size=n, p=w / w.sum())
    days = pd.DatetimeIndex(days)
    # 오전 8시~오후 8시 사이 주문
    order_dt = days + pd.to_timedelta(rng.integers(8 * 60, 20 * 60, n), unit="min")

    center = rng.choice(CENTERS, n, p=[0.45, 0.20, 0.22, 0.13])
    region = rng.choice(["도심", "교외", "도서산간"], n, p=[0.55, 0.38, 0.07])
    category = rng.choice(["생활용품", "식품(냉장)", "가전", "패션", "의약품"],
                          n, p=[0.32, 0.25, 0.13, 0.22, 0.08])

    # 거리: 오른쪽 꼬리가 긴 로그정규분포. 지역 유형에 따라 평균이 달라진다.
    loc = pd.Series(region).map({"도심": 2.6, "교외": 3.4, "도서산간": 4.5}).to_numpy()
    distance = np.round(rng.lognormal(loc, 0.45), 1)

    # 무게: 품목에 따라 다른 로그정규분포
    wloc = pd.Series(category).map(
        {"생활용품": 3.2, "식품(냉장)": 3.0, "가전": 4.7, "패션": 2.3, "의약품": 1.9}).to_numpy()
    weight = np.round(rng.lognormal(wloc, 0.6), 1)
    parcels = 1 + rng.poisson(np.sqrt(weight) * 1.1)

    vehicle = np.select([weight < 40, weight < 150], ["1톤", "2.5톤"], default="5톤")

    # 교통지수(0~100): 평일 출퇴근 시간대에 높다.
    hour = order_dt.hour.to_numpy()
    rush = np.isin(hour, [8, 9, 17, 18, 19])
    traffic = np.clip(rng.normal(45, 13, n) + rush * 20
                      + (pd.Series(region) == "도심").to_numpy() * 8, 0, 100).round(1)

    temp = temp_by_day.reindex(days.normalize()).to_numpy().round(1)
    rain = rain_by_day.reindex(days.normalize()).to_numpy().round(1)

    # 피킹 시간: 박스 수에 비례 + 잡음
    picking = np.round(3 + 0.9 * parcels + rng.gamma(2, 1.5, n), 1)

    # 배송 시간: 거리 × 혼잡 효과 + 피킹 + 비 + 잡음. 교통지수가 높을수록 거리당 시간이 늘어난다.
    delivery = (20 + picking + distance * (1.0 + traffic / 70)
                + rain * 0.6 + rng.normal(0, 14, n))
    # 차량 고장 같은 실제 극단값: 약 0.7%는 2~4시간 추가
    breakdown = rng.random(n) < 0.007
    delivery = delivery + breakdown * rng.uniform(120, 240, n)
    delivery = np.round(np.clip(delivery, 12, None), 1)

    # 약속 시간과 지연
    promised = pd.Series(region).map({"도심": 70, "교외": 105, "도서산간": 190}).to_numpy()
    delay = delivery - promised
    on_time = (delay <= 0).astype(int)

    # 배송비: 거리·무게 기본료 + 잡음
    cost = np.round((3500 + 380 * distance + 95 * weight
                     + rng.normal(0, 1500, n)).clip(2500), -1)

    # 고객 평점(1~5): 지연이 커지면 비선형으로 떨어진다(순서형 변수).
    score = 4.6 - 3.2 / (1 + np.exp(-(delay - 25) / 12)) + rng.normal(0, 0.55, n)
    rating = np.clip(np.round(score), 1, 5).astype(int)

    # 파손 여부: 무게와 비의 영향을 조금 받는 이진 변수
    p_dmg = 0.012 + 0.00012 * weight + 0.0009 * rain
    damage = (rng.random(n) < p_dmg).astype(int)

    # 콜드체인 온도 이탈: 냉장 식품·의약품에만 존재한다(그 외 품목은 구조적 결측).
    cold = np.isin(category, ["식품(냉장)", "의약품"])
    temp_dev = np.where(
        cold,
        np.round(np.clip(0.25 + 0.012 * delivery + 0.05 * np.maximum(temp, 0)
                         + rng.normal(0, 0.5, n), 0, None), 2),
        np.nan,
    )

    df = pd.DataFrame({
        "shipment_id": [f"S{i:06d}" for i in range(1, n + 1)],
        "order_datetime": order_dt,
        "center": center,
        "region_type": region,
        "category": category,
        "vehicle_type": vehicle,
        "distance_km": distance,
        "weight_kg": weight,
        "parcel_count": parcels,
        "picking_min": picking,
        "traffic_index": traffic,
        "temperature_c": temp,
        "rain_mm": rain,
        "promised_min": promised,
        "delivery_min": delivery,
        "on_time": on_time,
        "delivery_cost_krw": cost.astype(int),
        "customer_rating": rating,
        "damage_flag": damage,
        "cold_temp_dev_c": temp_dev,
    }).sort_values("order_datetime").reset_index(drop=True)

    # ---- 수업에서 찾아낼 품질 문제를 일부러 심는다 --------------------------------
    # 1) 무작위 결측: 교통 API 장애(3%), 계량기 미기록(2%), 평점 미응답(8%)
    df.loc[rng.random(n) < 0.03, "traffic_index"] = np.nan
    df.loc[rng.random(n) < 0.02, "weight_kg"] = np.nan
    df["customer_rating"] = df["customer_rating"].astype("Float64")
    df.loc[rng.random(n) < 0.08, "customer_rating"] = pd.NA
    # 2) 센서 오류값: 계량기 9999, GPS 거리 -1, 배송시간 0
    df.loc[rng.choice(n, 12, replace=False), "weight_kg"] = 9999.0
    df.loc[rng.choice(n, 9, replace=False), "distance_km"] = -1.0
    df.loc[rng.choice(n, 7, replace=False), "delivery_min"] = 0.0
    # 3) 표기 불일치: 센터명에 공백이 섞인 행
    idx = rng.choice(n, 40, replace=False)
    df.loc[idx, "center"] = df.loc[idx, "center"].str.replace("HUB", " HUB")
    # 4) 시스템 중복 전송: 25행 중복 후 섞어 넣기
    dup = df.sample(25, random_state=seed)
    df = pd.concat([df, dup]).sort_values("order_datetime", kind="stable").reset_index(drop=True)
    return df


def clean_shipments(raw):
    """2차시에서 배우는 정제 규칙. 2차시 노트북이 같은 결과를 내는지 검증한다."""
    df = raw.copy()
    df["order_datetime"] = pd.to_datetime(df["order_datetime"])
    df["center"] = df["center"].str.replace(" ", "", regex=False)   # 표기 통일
    df = df.drop_duplicates(subset="shipment_id", keep="first")     # 중복 제거
    # 물리적으로 불가능한 값은 삭제하지 않고 결측으로 바꾼다.
    df.loc[df["weight_kg"] >= 9000, "weight_kg"] = np.nan
    df.loc[df["distance_km"] <= 0, "distance_km"] = np.nan
    df.loc[df["delivery_min"] <= 0, "delivery_min"] = np.nan
    # 배송시간이 오류였던 행은 정시 여부도 믿을 수 없으므로 결측 처리한다.
    df["on_time"] = df["on_time"].astype("Float64")
    df.loc[df["delivery_min"].isna(), "on_time"] = pd.NA
    # 분석에 자주 쓰는 파생변수
    df["delay_min"] = (df["delivery_min"] - df["promised_min"]).round(1)
    df["month"] = df["order_datetime"].dt.month
    return df.reset_index(drop=True)


def make_center_daily(seed=SEED + 1):
    """물류센터 일별 운영 지표를 만든다."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")  # 시계열 실습을 위해 3년치
    temp = seasonal_temperature(dates, rng).round(1)
    # 연간 8% 성장 + 월별 계절성(2월 비수기, 11~12월 성수기): 추세·계절성 분해 실습용
    growth = 1.08 ** (np.arange(len(dates)) / 365)
    month_factor = np.array([0.97, 0.90, 0.97, 0.99, 1.02, 0.98, 0.96, 0.95, 1.04, 1.00, 1.14, 1.12])[dates.month - 1]

    # 프로모션 강도: 자기상관이 있는 값 + 성수기. 주문은 이틀 뒤에 반응한다(시차 상관 실습).
    promo = np.zeros(len(dates))
    shock = rng.normal(0, 8, len(dates))
    for t in range(1, len(dates)):
        promo[t] = 0.35 * promo[t - 1] + shock[t]
    promo = np.clip(promo + 30 + 18 * dates.month.isin([11, 12]), 0, None).round(1)
    promo_lag2 = pd.Series(promo).shift(2).bfill().to_numpy()

    # 전체 공통 추세 지표: 서로 무관하지만 둘 다 1년 동안 증가한다(허위 상관 실습).
    t = np.arange(len(dates))
    ev_share = np.round(8 + 0.018 * t + rng.normal(0, 0.9, len(dates)), 2)
    return_rate = np.round(3.0 + 0.003 * t + rng.normal(0, 0.16, len(dates)), 3)

    params = {  # 규모, 작업자, AGV 수, AGV 가동률, 기준 오류율, 기준 UPH
        "수도권HUB": (5200, 210, 120, 82, 8.2, 112),
        "충청HUB": (2600, 120, 60, 68, 5.9, 104),
        "영남HUB": (2900, 135, 55, 56, 4.0, 98),
        "호남HUB": (1600, 85, 20, 42, 2.2, 90),
    }
    wd_factor = np.array([1.18, 1.08, 1.02, 1.0, 1.05, 0.82, 0.62])  # 월~일

    rows = []
    for c, (scale, workers, agv, util0, err0, uph0) in params.items():
        wf = wd_factor[dates.day_of_week]
        orders = (scale * wf * growth * month_factor * (1 + (promo_lag2 - 30) * 0.012)
                  * rng.lognormal(0, 0.06, len(dates)))
        orders = np.round(orders).astype(int)
        worker = np.round(workers * (0.65 + 0.35 * orders / orders.mean())
                          + rng.normal(0, workers * 0.03, len(dates))).astype(int)
        # 물량이 많으면 AGV 가동률이 오른다.
        util = np.clip(util0 + 11 * (orders / orders.mean() - 1) + rng.normal(0, 5, len(dates)), 5, 99).round(1)
        # 심슨의 역설: 센터 안에서는 가동률↑ → 오류율↓,
        # 그러나 복잡한 물량을 다루는 대형 센터일수록 가동률과 기준 오류율이 함께 높다.
        err_rate = np.clip(err0 - 0.09 * (util - util0) + rng.normal(0, 0.55, len(dates)), 0.1, None).round(2)
        # 오류 건수와 초과근무는 둘 다 '주문량'이 만든다(교란변수·부분상관 실습).
        err_cnt = rng.poisson(orders * 0.0052 + 2)
        overtime = np.clip(0.0105 * orders - 0.55 * worker * 0.1 + rng.normal(0, scale * 0.0026, len(dates)), 0, None).round(1)
        # 기온과 생산성: 쾌적한 기온(약 13℃)에서 최고인 역U자형(비선형 실습)
        uph = np.round(uph0 - 0.085 * (temp - 13) ** 2 + 0.02 * (util - util0) + rng.normal(0, 3.5, len(dates)), 1)
        # 재고 수준과 품절: 재고가 낮을수록 품절 증가
        inv = np.round(scale * 6 * rng.lognormal(0, 0.22, len(dates))).astype(int)
        stockout = rng.poisson(1.5 * (orders / scale) * (scale * 6 / inv) ** 3)
        rows.append(pd.DataFrame({
            "date": dates, "center": c, "weekday": dates.day_of_week,
            "order_count": orders, "worker_count": worker, "agv_count": agv,
            "agv_util_pct": util, "uph": uph, "overtime_hours": overtime,
            "error_rate_pct": err_rate, "error_count": err_cnt,
            "inventory_units": inv, "stockout_count": stockout,
            "outside_temp_c": temp, "promo_index": promo,
            "ev_share_pct": ev_share, "return_rate_pct": return_rate,
        }))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    raw = make_shipments()
    raw.to_csv(HERE / "shipments_raw.csv", index=False, encoding="utf-8-sig")
    clean = clean_shipments(raw)
    clean.to_csv(HERE / "shipments_clean.csv", index=False, encoding="utf-8-sig")
    daily = make_center_daily()
    daily.to_csv(HERE / "center_daily.csv", index=False, encoding="utf-8-sig")
    print("raw", raw.shape, "clean", clean.shape, "daily", daily.shape)
