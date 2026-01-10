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


class TimeSeriesAnalyzer:
    """시계열 데이터 분석 클래스"""

    def __init__(self, tickers=None):
        """TimeSeriesAnalyzer 초기화

        Args:
            tickers: 분석할 주식 티커 심볼 리스트 (기본값: None)
        """
        if tickers is None:
            # 시가총액 상위 50개 종목
            self.tickers = [
                "AAPL",
                "MSFT",
                "GOOGL",
                "AMZN",
                "NVDA",
                "TSLA",
                "META",
                "BRK-B",
                "TSM",
                "V",
                # "LLY", "UNH", "NVO", "JPM", "XOM",
                # "WMT", "MA", "JNJ", "AVGO", "PG",
                # "ORCL", "HD", "COST", "CVX", "ABBV",
                # "MRK", "ASML", "BAC", "CRM", "KO",
                # "NFLX", "PEP", "AMD", "TMO", "ADBE",
                # "ACN", "MCD", "CSCO", "AZN", "LIN",
                # "NKE", "ABT", "TXN", "WFC", "INTC",
                # "DHR", "PM", "DIS", "VZ", "GE"
            ]
        else:
            self.tickers = tickers

    def analyze_timeseries_stationarity(
        self, timeseries_data, ax=None, title="", plot=True
    ):
        """시계열 데이터의 정상성 분석

        Args:
            timeseries_data: 분석할 시계열 데이터
            ax: matplotlib axis 객체 (None이면 새로운 figure 생성)
            title: 그래프 제목
            plot: 그래프를 그릴지 여부 (기본값: True)

        Returns:
            (is_stationary, has_autocorr, ma_order, ADF_result): 정상성 여부, 자기상관 여부, MA 차수, ADF 테스트 결과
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

        # MA 차수 계산: 신뢰구간을 벗어나는 마지막 유의미한 lag 찾기
        ma_order = 0
        for lag in range(1, len(acf_values)):
            if np.abs(acf_values[lag]) > confidence_interval:
                ma_order = lag

        print(
            f"{title} - 정상성: {is_stationary}, 자기상관: {has_autocorr}, ADF p-value: {ADF_result[1]:.4f}"
        )

        # plot이 True일 때만 그래프 그리기
        if plot:
            # ax가 제공되면 해당 ax에 그리기, 아니면 새로운 figure 생성
            if ax is None:
                plot_acf(diff_timeseries_data, lags=20)
            else:
                plot_acf(diff_timeseries_data, lags=20, ax=ax)
                status = "정상" if is_stationary else "비정상"
                ax.set_title(
                    f"{title} ({status})\nADF p-val: {ADF_result[1]:.4f}", fontsize=9
                )

        return is_stationary, has_autocorr, ma_order, ADF_result

    def get_day_price(self, ticker="GOOGL"):
        """주식 종가 데이터 가져오기

        Args:
            ticker: 주식 티커 심볼 (기본값: "GOOGL")

        Returns:
            종가 값 배열
        """
        stock = yf.Ticker(ticker)
        df = stock.history(period="1y", interval="1d")
        # 종가 값만 반환 (날짜 인덱스 제외)
        return df["Close"].values

    def get_filtered_dataframe(self):
        """정상성이 True이고 자기상관관계가 있고 q가 0보다 큰 데이터를 DataFrame으로 반환

        Returns:
            pd.DataFrame: 필터링된 시계열 데이터 (ticker, is_stationary, has_autocorr, ma_order, adf_pvalue, timeseries_data 컬럼)
        """
        filtered_results = []

        print("=" * 80)
        print("정상성이 True이고 자기상관이 있고 q > 0인 종목 검색 중...")
        print("=" * 80)

        for ticker in self.tickers:
            try:
                timeseries_data = self.get_day_price(ticker)
                is_stationary, has_autocorr, ma_order, adf_result = (
                    self.analyze_timeseries_stationarity(
                        timeseries_data, ax=None, title=ticker, plot=False
                    )
                )

                # 정상성이 True이고 자기상관이 있고 q > 0인 경우만 저장
                if is_stationary and has_autocorr and ma_order > 0:
                    filtered_results.append(
                        {
                            "ticker": ticker,
                            "is_stationary": is_stationary,
                            "has_autocorr": has_autocorr,
                            "ma_order": ma_order,
                            "adf_pvalue": adf_result[1],
                            "timeseries_data": timeseries_data,
                        }
                    )
                    print(f"✓ {ticker} - 정상성: True, 자기상관: True, q: {ma_order}")
            except Exception as e:
                print(f"✗ {ticker} - 분석 실패: {e}")

        print("\n" + "=" * 80)
        print(
            f"필터링 완료 - {len(filtered_results)}개 종목 발견 (정상성: True, 자기상관: True, q > 0)"
        )
        print("=" * 80)

        # DataFrame으로 변환
        df = pd.DataFrame(filtered_results)
        return df

    def run_analysis(self):
        """시가총액 상위 50개 종목 중 자기상관이 있는 종목 분석"""
        # 필터링된 종목을 저장할 리스트
        filtered_results = []

        print("=" * 80)
        print("정상성이 True이고 자기상관이 있는 종목 검색 중...")
        print("=" * 80)

        for ticker in self.tickers:
            try:
                timeseries_data = self.get_day_price(ticker)
                is_stationary, has_autocorr, ma_order, adf_result = (
                    self.analyze_timeseries_stationarity(
                        timeseries_data, ax=None, title=ticker, plot=False
                    )
                )

                # 정상성이 True이고 자기상관이 있는 경우만 저장
                if is_stationary and has_autocorr:
                    filtered_results.append(
                        {
                            "ticker": ticker,
                            "data": timeseries_data,
                            "adf_result": adf_result,
                            "is_stationary": is_stationary,
                            "ma_order": ma_order,
                        }
                    )
                    print(f"✓ {ticker} - 정상성: True, 자기상관: True, q: {ma_order}")
            except Exception as e:
                print(f"✗ {ticker} - 분석 실패: {e}")

        print("\n" + "=" * 80)
        print(
            f"필터링 완료 - {len(filtered_results)}개 종목 발견 (정상성: True, 자기상관: True)"
        )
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
            ticker = result["ticker"]
            is_stationary = result["is_stationary"]
            ma_order = result["ma_order"]
            status = "정상적" if is_stationary else "비정상적"
            print(f"  {idx+1}. {ticker} ({status}) - MA 차수(q): {ma_order}")

            self.analyze_timeseries_stationarity(
                result["data"], ax=axes[idx], title=ticker
            )

        # 빈 서브플롯 제거
        for idx in range(n_stocks, len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()
        plt.show()


def main():
    """메인 실행 함수"""
    analyzer = TimeSeriesAnalyzer()
    df = analyzer.get_filtered_dataframe()
    print(df)


if __name__ == "__main__":
    main()  # 시가총액 상위 10개 종목 정상성 분석
    # plot_top_stocks()  # 시가총액 상위 10개 종목 그래프
