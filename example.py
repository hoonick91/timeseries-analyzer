"""
간단한 시계열 데이터 분석 예제
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.graphics.tsaplots import plot_acf
import yfinance as yf


def generate_random_walk():
    """랜덤 워크 데이터 생성"""
    np.random.seed(42)
    steps = np.random.standard_normal(1000)
    steps[0] = 0
    random_walk = np.cumsum(steps)
    return random_walk


def analyze_timeseries_stationarity(timeseries_data, ax=None, title="", plot=True):
    """시계열 데이터의 정상성 분석

    Args:
        timeseries_data: 분석할 시계열 데이터
        ax: matplotlib axis 객체 (None이면 새로운 figure 생성)
        title: 그래프 제목
        plot: 그래프를 그릴지 여부 (기본값: True)

    Returns:
        (is_stationary, has_autocorr, ADF_result): 정상성 여부, 자기상관 여부, ADF 테스트 결과
    """
    diff_timeseries_data = np.diff(timeseries_data, n=1)
    ADF_result = adfuller(diff_timeseries_data)

    # 정상성 판단: p-value < 0.05
    is_stationary = ADF_result[1] < 0.05

    # 자기상관 계산
    acf_values = acf(diff_timeseries_data, nlags=20, fft=False)

    # 신뢰구간 계산 (95% 신뢰구간: ±1.96/sqrt(n))
    n = len(diff_timeseries_data)
    confidence_interval = 1.96 / np.sqrt(n)

    # lag 1 이후에 신뢰구간을 벗어나는 자기상관이 있는지 확인
    has_autocorr = np.any(np.abs(acf_values[1:]) > confidence_interval)

    print(f"{title} - 정상성: {is_stationary}, 자기상관: {has_autocorr}, ADF p-value: {ADF_result[1]:.4f}")

    # plot이 True일 때만 그래프 그리기
    if plot:
        # ax가 제공되면 해당 ax에 그리기, 아니면 새로운 figure 생성
        if ax is None:
            plot_acf(diff_timeseries_data, lags=20)
        else:
            plot_acf(diff_timeseries_data, lags=20, ax=ax)
            status = "정상" if is_stationary else "비정상"
            ax.set_title(f'{title} ({status})\nADF p-val: {ADF_result[1]:.4f}', fontsize=9)

    return is_stationary, has_autocorr, ADF_result


def main():
    """시가총액 상위 50개 종목 중 자기상관이 있는 종목 분석"""
    # 시가총액 상위 50개 종목
    top_tickers = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
        "TSLA", "META", "BRK-B", "TSM", "V",
        "LLY", "UNH", "NVO", "JPM", "XOM",
        "WMT", "MA", "JNJ", "AVGO", "PG",
        "ORCL", "HD", "COST", "CVX", "ABBV",
        "MRK", "ASML", "BAC", "CRM", "KO",
        "NFLX", "PEP", "AMD", "TMO", "ADBE",
        "ACN", "MCD", "CSCO", "AZN", "LIN",
        "NKE", "ABT", "TXN", "WFC", "INTC",
        "DHR", "PM", "DIS", "VZ", "GE"
    ]

    # 필터링된 종목을 저장할 리스트
    filtered_results = []

    print("=" * 80)
    print("정상성이 True이고 자기상관이 있는 종목 검색 중...")
    print("=" * 80)

    for ticker in top_tickers:
        try:
            timeseries_data = get_day_price(ticker)
            is_stationary, has_autocorr, adf_result = analyze_timeseries_stationarity(
                timeseries_data, ax=None, title=ticker, plot=False
            )

            # 정상성이 True이고 자기상관이 있는 경우만 저장
            if is_stationary and has_autocorr:
                filtered_results.append({
                    'ticker': ticker,
                    'data': timeseries_data,
                    'adf_result': adf_result,
                    'is_stationary': is_stationary
                })
                print(f"✓ {ticker} - 정상성: True, 자기상관: True")
        except Exception as e:
            print(f"✗ {ticker} - 분석 실패: {e}")

    print("\n" + "=" * 80)
    print(f"필터링 완료 - {len(filtered_results)}개 종목 발견 (정상성: True, 자기상관: True)")
    print("=" * 80)

    if len(filtered_results) == 0:
        print("정상성이 True이고 자기상관이 있는 종목이 없습니다.")
        return

    # 필터링된 종목들만 시각화
    n_stocks = len(filtered_results)
    n_cols = 5
    n_rows = (n_stocks + n_cols - 1) // n_cols  # 올림 계산

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(25, n_rows * 4))
    if n_stocks == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    print("\n정상성이 True이고 자기상관이 있는 종목 목록:")
    for idx, result in enumerate(filtered_results):
        ticker = result['ticker']
        is_stationary = result['is_stationary']
        status = "정상적" if is_stationary else "비정상적"
        print(f"  {idx+1}. {ticker} ({status})")

        analyze_timeseries_stationarity(
            result['data'],
            ax=axes[idx],
            title=ticker
        )

    # 빈 서브플롯 제거
    for idx in range(n_stocks, len(axes)):
        fig.delaxes(axes[idx])

    plt.tight_layout()
    plt.show()


def get_day_price(ticker="GOOGL"):
    """주식 종가 데이터 가져오기

    Args:
        ticker: 주식 티커 심볼 (기본값: "GOOGL")

    Returns:
        종가 값 배열
    """
    stock = yf.Ticker(ticker)

    # 최근 6개월 주봉 데이터 다운로드(일봉: 1d, 주봉: 1wk)
    df = stock.history(period="6mo", interval="1d")

    # 종가 값만 반환 (날짜 인덱스 제외)
    return df['Close'].values


def plot_top_stocks():
    """시가총액 상위 50개 종목 그래프 출력"""
    # 시가총액 상위 50개 종목
    top_tickers = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
        "TSLA", "META", "BRK-B", "TSM", "V",
        "LLY", "UNH", "NVO", "JPM", "XOM",
        "WMT", "MA", "JNJ", "AVGO", "PG",
        "ORCL", "HD", "COST", "CVX", "ABBV",
        "MRK", "ASML", "BAC", "CRM", "KO",
        "NFLX", "PEP", "AMD", "TMO", "ADBE",
        "ACN", "MCD", "CSCO", "AZN", "LIN",
        "NKE", "ABT", "TXN", "WFC", "INTC",
        "DHR", "PM", "DIS", "VZ", "GE"
    ]

    # 10x5 서브플롯 생성
    fig, axes = plt.subplots(10, 5, figsize=(25, 40))
    axes = axes.flatten()

    for idx, ticker in enumerate(top_tickers):
        print(f"데이터 가져오는 중: {ticker}...")
        try:
            close_prices = get_day_price(ticker)

            # 그래프 그리기
            axes[idx].plot(close_prices, linewidth=1.5)
            axes[idx].set_title(f'{ticker} - 최근 6개월 주봉', fontsize=10, fontweight='bold')
            axes[idx].set_xlabel('주')
            axes[idx].set_ylabel('종가 (USD)')
            axes[idx].grid(True, alpha=0.3)
        except Exception as e:
            print(f"{ticker} 데이터 가져오기 실패: {e}")
            axes[idx].text(0.5, 0.5, f'{ticker}\n데이터 없음',
                          ha='center', va='center', transform=axes[idx].transAxes)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()  # 시가총액 상위 10개 종목 정상성 분석
    # plot_top_stocks()  # 시가총액 상위 10개 종목 그래프
