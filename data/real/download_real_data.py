# -*- coding: utf-8 -*-
"""
실제 물류 데이터 내려받기 스크립트 (선택 사항)

수업은 이 폴더에 이미 저장된 CSV 스냅샷으로 진행하므로, 이 스크립트를 실행하지 않아도 됩니다.
최신 자료로 바꾸고 싶을 때만 실행하세요. 공개 자료가 갱신되면 강의 자료의 수치와 달라질 수 있습니다.

실행: python download_real_data.py   (필요 패키지: pandas)
"""
import io
import json
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "Mozilla/5.0"}


def fetch(url):
    """URL의 내용을 바이트로 받아 온다."""
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as res:
        return res.read()


def busan_container():
    """공공데이터포털: 부산항만공사_외내항컨테이너통합집계정보 (식별자 15147941)"""
    query = urllib.parse.urlencode({
        "publicDataPk": "15147941",
        "publicDataDetailPk": "uddi:fffa862a-06db-4359-aa9d-9e53acdb1429",
        "fileDetailSn": "1",
    })
    info = json.loads(fetch("https://www.data.go.kr/tcs/dss/selectFileDataDownload.do?" + query))
    atch = info["atchFileId"]
    raw = fetch(f"https://www.data.go.kr/cmm/cmm/fileDownload.do?atchFileId={atch}&fileDetailSn=1")
    (HERE / "busan_container_2025.csv").write_bytes(raw)


def uci_daily_orders():
    """UCI Machine Learning Repository: Daily Demand Forecasting Orders (id 409, CC BY 4.0)"""
    raw = fetch("https://archive.ics.uci.edu/static/public/409/daily+demand+forecasting+orders.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        (HERE / "uci_daily_orders.csv").write_bytes(z.read("Daily_Demand_Forecasting_Orders.csv"))


def bts_monthly_freight():
    """미국 교통통계국(BTS): Monthly Transportation Statistics 중 화물 지표만 골라 저장"""
    columns = {
        "system_use_freight_rail": "rail_carloads",
        "system_use_freight_rail_1": "rail_intermodal_units",
        "truck_tonnage_index": "truck_tonnage_index",
        "u_s_mexico_incoming_truck_crossings": "us_mexico_truck_crossings",
        "u_s_air_carrier_cargo_millions_of_revenue_ton_miles_domestic": "air_cargo_domestic_rtm",
        "u_s_waterway_tonnage": "waterway_tonnage",
        "highway_fuel_prices_on_highway": "diesel_price_usd_gal",
    }
    raw = fetch("https://data.bts.gov/resource/crem-w557.csv?$limit=5000")
    df = pd.read_csv(io.BytesIO(raw), parse_dates=["date"])
    df = df[(df["date"] >= "2005-01-01") & (df["date"] <= "2025-12-31")]
    df = df[["date"] + list(columns)].rename(columns=columns).sort_values("date")
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df.to_csv(HERE / "bts_monthly_freight.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    busan_container()
    uci_daily_orders()
    bts_monthly_freight()
    print("완료:", [p.name for p in HERE.glob("*.csv")])
