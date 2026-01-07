"""
간단한 시계열 데이터 분석 예제
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
import yfinance as yf


def generate_random_walk():
    """랜덤 워크 데이터 생성"""
    np.random.seed(42)
    steps = np.random.standard_normal(1000)
    steps[0] = 0
    random_walk = np.cumsum(steps)
    return random_walk


def analyze_timeseries_stationarity(timeseries_data, ax=None, title=""):
    """시계열 데이터의 정상성 분석

    Args:
        timeseries_data: 분석할 시계열 데이터
        ax: matplotlib axis 객체 (None이면 새로운 figure 생성)
        title: 그래프 제목

    Returns:
        ADF 테스트 결과
    """
    diff_timeseries_data = np.diff(timeseries_data, n=1)
    ADF_result = adfuller(diff_timeseries_data)

    print(f"{title} - ADF Statistic: {ADF_result[0]:.4f}, p-value: {ADF_result[1]:.4f}")

    # ax가 제공되면 해당 ax에 그리기, 아니면 새로운 figure 생성
    if ax is None:
        plot_acf(diff_timeseries_data, lags=20)
        plt.show()
    else:
        plot_acf(diff_timeseries_data, lags=20, ax=ax)
        ax.set_title(f"{title}\nADF: {ADF_result[0]:.2f}, p-value: {ADF_result[1]:.4f}")

    return ADF_result


def main():
    """이더리움 종가 데이터 정상성 분석"""
    print("\n이더리움 데이터 분석 중...")

    try:
        # 이더리움 종가 데이터 가져오기
        eth_data = get_day_price("ETH-USD")

        # 정상성 분석 및 ACF 플롯
        analyze_timeseries_stationarity(eth_data, title="Ethereum (ETH-USD)")
    except Exception as e:
        print(f"이더리움 분석 실패: {e}")


def get_day_price(ticker="ETH-USD"):
    """주식/암호화폐 종가 데이터 가져오기

    Args:
        ticker: 티커 심볼 (기본값: "ETH-USD")
                주식: "AAPL", "GOOGL" 등
                암호화폐: "BTC-USD", "ETH-USD" 등

    Returns:
        종가 값 배열
    """
    asset = yf.Ticker(ticker)

    # 최근 6개월 데이터 다운로드
    df = asset.history(period="6mo")

    # 종가 값만 반환 (날짜 인덱스 제외)
    print(df["Close"])
    return df["Close"].values


def plot_top_stocks():
    """시가총액 상위 10개 종목 그래프 출력"""
    # 시가총액 상위 10개 종목 (2024년 기준)
    top_tickers = [
        "AAPL",  # Apple
        "MSFT",  # Microsoft
        "GOOGL",  # Alphabet (Google)
        "AMZN",  # Amazon
        "NVDA",  # NVIDIA
        "TSLA",  # Tesla
        "META",  # Meta (Facebook)
        "BRK-B",  # Berkshire Hathaway
        "TSM",  # Taiwan Semiconductor
        "V",  # Visa
    ]

    # 5x2 서브플롯 생성
    fig, axes = plt.subplots(5, 2, figsize=(15, 20))
    axes = axes.flatten()

    for idx, ticker in enumerate(top_tickers):
        print(f"데이터 가져오는 중: {ticker}...")
        try:
            close_prices = get_day_price(ticker)

            # 그래프 그리기
            axes[idx].plot(close_prices, linewidth=1.5)
            axes[idx].set_title(
                f"{ticker} - 최근 3개월 종가", fontsize=12, fontweight="bold"
            )
            axes[idx].set_xlabel("일수")
            axes[idx].set_ylabel("종가 (USD)")
            axes[idx].grid(True, alpha=0.3)
        except Exception as e:
            print(f"{ticker} 데이터 가져오기 실패: {e}")
            axes[idx].text(
                0.5,
                0.5,
                f"{ticker}\n데이터 없음",
                ha="center",
                va="center",
                transform=axes[idx].transAxes,
            )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()  # 이더리움 종가 데이터 정상성 분석
