"""
SPY (S&P 500 ETF) 변동성 분석
"""

import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
import yfinance as yf


def get_day_price(ticker="SPY", period="1y"):
    """주식/ETF 종가 데이터 가져오기

    Args:
        ticker: 티커 심볼 (기본값: "SPY")
        period: 데이터 기간 (기본값: "1y")

    Returns:
        종가 값 배열
    """
    asset = yf.Ticker(ticker)
    df = asset.history(period=period)
    return df['Close'].values


def analyze_timeseries_stationarity(timeseries_data, title=""):
    """시계열 데이터의 정상성 분석

    Args:
        timeseries_data: 분석할 시계열 데이터
        title: 그래프 제목

    Returns:
        ADF 테스트 결과
    """
    ADF_result = adfuller(timeseries_data)

    print(f"\n{title}")
    print("=" * 50)
    print(f"ADF Statistic: {ADF_result[0]:.4f}")
    print(f"p-value: {ADF_result[1]:.4f}")
    print(f"Critical Values:")
    for key, value in ADF_result[4].items():
        print(f"  {key}: {value:.4f}")

    if ADF_result[1] < 0.05:
        print("결과: 정상적(Stationary) ✅")
    else:
        print("결과: 비정상적(Non-stationary) ❌")

    # ACF 플롯
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_acf(timeseries_data, lags=40, ax=ax)
    ax.set_title(f'{title}\nADF: {ADF_result[0]:.2f}, p-value: {ADF_result[1]:.4f}')
    plt.tight_layout()
    plt.show()

    return ADF_result


def analyze_spy_volatility():
    """SPY 변동성 분석"""
    print("\nSPY 데이터 가져오는 중...")

    # SPY 종가 데이터 가져오기
    prices = get_day_price("SPY", period="1y")

    print(f"데이터 개수: {len(prices)}일")

    # 1. 원본 가격 분석
    print("\n" + "="*70)
    print("1. 원본 가격 데이터 분석")
    print("="*70)
    analyze_timeseries_stationarity(prices, title="SPY 원본 가격")

    # 2. 수익률 계산 및 분석
    returns = np.diff(prices) / prices[:-1] * 100  # 퍼센트 수익률
    print("\n" + "="*70)
    print("2. 수익률 데이터 분석")
    print("="*70)
    print(f"평균 수익률: {returns.mean():.4f}%")
    print(f"수익률 표준편차: {returns.std():.4f}%")
    analyze_timeseries_stationarity(returns, title="SPY 일별 수익률 (%)")

    # 3. 변동성 (수익률의 절댓값) 분석
    volatility = np.abs(returns)
    print("\n" + "="*70)
    print("3. 변동성 데이터 분석 (수익률 절댓값)")
    print("="*70)
    print(f"평균 변동성: {volatility.mean():.4f}%")
    print(f"변동성 표준편차: {volatility.std():.4f}%")
    analyze_timeseries_stationarity(volatility, title="SPY 변동성 (|수익률|)")

    # 4. 변동성 제곱 분석
    volatility_squared = returns ** 2
    print("\n" + "="*70)
    print("4. 변동성 제곱 데이터 분석")
    print("="*70)
    analyze_timeseries_stationarity(volatility_squared, title="SPY 변동성 제곱 (수익률²)")


def compare_assets():
    """여러 자산의 변동성 비교"""
    assets = {
        "SPY": "S&P 500 ETF",
        "QQQ": "NASDAQ-100 ETF",
        "^VIX": "변동성 지수 (VIX)",
    }

    fig, axes = plt.subplots(len(assets), 1, figsize=(12, 4*len(assets)))

    for idx, (ticker, name) in enumerate(assets.items()):
        print(f"\n{name} ({ticker}) 분석 중...")
        try:
            prices = get_day_price(ticker, period="1y")

            if ticker == "^VIX":
                # VIX는 이미 변동성 지수이므로 그대로 사용
                data = prices
                title = f"{name} - 원본"
            else:
                # 수익률의 절댓값 (변동성)
                returns = np.diff(prices) / prices[:-1] * 100
                data = np.abs(returns)
                title = f"{name} - 변동성"

            # ACF 플롯
            plot_acf(data, lags=40, ax=axes[idx])
            axes[idx].set_title(title, fontweight='bold')
            axes[idx].set_xlabel('Lag')
            axes[idx].set_ylabel('ACF')

            # ADF 테스트
            adf_result = adfuller(data)
            print(f"  ADF p-value: {adf_result[1]:.4f} - {'정상적 ✅' if adf_result[1] < 0.05 else '비정상적 ❌'}")

        except Exception as e:
            print(f"  {ticker} 분석 실패: {e}")
            axes[idx].text(0.5, 0.5, f'{ticker}\n분석 실패',
                          ha='center', va='center', transform=axes[idx].transAxes)

    plt.tight_layout()
    plt.show()


def main():
    """메인 함수"""
    print("="*70)
    print("SPY (S&P 500 ETF) 변동성 분석 시작")
    print("="*70)

    # SPY 변동성 분석
    analyze_spy_volatility()

    # 여러 자산 비교 (선택사항)
    print("\n\n" + "="*70)
    print("여러 자산 변동성 비교")
    print("="*70)
    compare_assets()


if __name__ == "__main__":
    main()
