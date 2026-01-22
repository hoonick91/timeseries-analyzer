"""
간단한 시계열 데이터 분석 예제
"""

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.graphics.tsaplots import plot_acf
from StockDataCollector import StockDataCollector


class BaseTimeSeriesAnalyzer:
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

        # StockDataCollector 인스턴스 생성
        self.data_collector = StockDataCollector()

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
            (is_stationary, has_autocorr, acf_values, confidence_interval, ADF_result):
            정상성 여부, 자기상관 여부, ACF 값, 신뢰구간, ADF 테스트 결과
        """
        diff_timeseries_data = np.diff(timeseries_data, n=1)
        ADF_result = adfuller(diff_timeseries_data)

        # 정상성 판단: p-value < 0.05
        is_stationary = ADF_result[1] < 0.05

        # nlags 동적 계산: 데이터 길이의 1/4, 최대 40
        n = len(diff_timeseries_data)
        nlags = min(n // 4, 40)

        # 자기상관 계산
        acf_values = acf(diff_timeseries_data, nlags=nlags, fft=False)

        # 신뢰구간 계산 (95% 신뢰구간: ±1.96/sqrt(n))
        confidence_interval = 1.96 / np.sqrt(n)

        # lag 1 이후에 신뢰구간을 벗어나는 자기상관이 있는지 확인
        has_autocorr = np.any(np.abs(acf_values[1:]) > confidence_interval)

        print(
            f"{title} - 정상성: {is_stationary}, 자기상관: {has_autocorr}, ADF p-value: {ADF_result[1]:.4f}"
        )

        # plot이 True일 때만 그래프 그리기
        if plot:
            # ax가 제공되면 해당 ax에 그리기, 아니면 새로운 figure 생성
            if ax is None:
                plot_acf(diff_timeseries_data, lags=nlags)
            else:
                plot_acf(diff_timeseries_data, lags=nlags, ax=ax)
                status = "정상" if is_stationary else "비정상"
                ax.set_title(
                    f"{title} ({status})\nADF p-val: {ADF_result[1]:.4f}", fontsize=9
                )

        return is_stationary, has_autocorr, acf_values, confidence_interval, ADF_result

    def get_filtered_dataframe(self, data_df):
        """정상성이 True이고 자기상관관계가 있는 데이터를 DataFrame으로 반환

        Args:
            data_df: 분석할 데이터가 담긴 DataFrame (ticker, timeseries_data, dates 컬럼 필요)

        Returns:
            pd.DataFrame: 필터링된 시계열 데이터 (ticker, is_stationary, has_autocorr, acf_values, confidence_interval, adf_pvalue, timeseries_data, dates 컬럼)
        """
        filtered_results = []

        print("=" * 80)
        print("정상성이 True이고 자기상관이 있는 종목 검색 중...")
        print("=" * 80)

        # DataFrame의 각 행을 순회하며 분석
        for _, row in data_df.iterrows():
            ticker = row["ticker"]
            timeseries_data = row["timeseries_data"]
            dates = row["dates"]

            try:
                is_stationary, has_autocorr, acf_values, confidence_interval, adf_result = (
                    self.analyze_timeseries_stationarity(
                        timeseries_data, ax=None, title=ticker, plot=False
                    )
                )

                # 정상성이 True이고 자기상관이 있는 경우만 저장
                if is_stationary and has_autocorr:
                    filtered_results.append(
                        {
                            "ticker": ticker,
                            "is_stationary": is_stationary,
                            "has_autocorr": has_autocorr,
                            "acf_values": acf_values,
                            "confidence_interval": confidence_interval,
                            "adf_pvalue": adf_result[1],
                            "timeseries_data": timeseries_data,
                            "dates": dates,
                        }
                    )
                    print(f"✓ {ticker} - 정상성: True, 자기상관: True")
            except Exception as e:
                print(f"✗ {ticker} - 분석 실패: {e}")

        print("\n" + "=" * 80)
        print(
            f"필터링 완료 - {len(filtered_results)}개 종목 발견 (정상성: True, 자기상관: True)"
        )
        print("=" * 80)

        # DataFrame으로 변환
        df = pd.DataFrame(filtered_results)
        return df


def main():
    """메인 실행 함수"""
    # TODO 기존 테스트 데이터 넣어서 책과 같이 결과가 나오는지 확인
    analyzer = BaseTimeSeriesAnalyzer()

    print("데이터 수집 중...")
    data_df = analyzer.data_collector.get_multiple_tickers_data(analyzer.tickers)

    # 필터링된 데이터 가져오기
    filtered_df = analyzer.get_filtered_dataframe(data_df)
    print("\n최종 결과:")
    print(filtered_df)


if __name__ == "__main__":
    main()
