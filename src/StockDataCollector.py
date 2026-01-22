"""
주식 데이터 수집 클래스
"""

import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


class StockDataCollector:
    """주식 데이터를 수집하는 클래스"""

    def __init__(self):
        """StockDataCollector 초기화"""
        pass

    def get_day_price(self, ticker="GOOGL", return_dates=False):
        """주식 종가 데이터 가져오기

        Args:
            ticker: 주식 티커 심볼 (기본값: "GOOGL")
            return_dates: 날짜 정보도 함께 반환할지 여부 (기본값: False)

        Returns:
            return_dates=False: 종가 값 배열
            return_dates=True: (종가 값 배열, 날짜 인덱스)
        """
        stock = yf.Ticker(ticker)
        df = stock.history(period="5y", interval="1wk")

        if return_dates:
            return df["Close"].values, df.index
        else:
            # 종가 값만 반환 (날짜 인덱스 제외)
            return df["Close"].values

    def get_multiple_tickers_data(self, tickers):
        """여러 종목의 일봉 데이터를 DataFrame으로 반환

        Args:
            tickers: 주식 티커 심볼 리스트

        Returns:
            pd.DataFrame: 각 종목의 데이터를 담은 DataFrame
                        컬럼: ticker, timeseries_data, dates
        """
        results = []

        for ticker in tickers:
            try:
                timeseries_data, dates = self.get_day_price(ticker, return_dates=True)
                results.append(
                    {
                        "ticker": ticker,
                        "timeseries_data": timeseries_data,
                        "dates": dates,
                    }
                )
                print(f"✓ {ticker} - 데이터 수집 완료")
            except Exception as e:
                print(f"✗ {ticker} - 데이터 수집 실패: {e}")

        # DataFrame으로 변환
        df = pd.DataFrame(results)
        return df

    def plot_day_prices(self, tickers):
        """여러 종목의 일봉 데이터를 한번에 그래프로 출력

        Args:
            tickers: 주식 티커 심볼 리스트
        """
        # 데이터 수집
        data_df = self.get_multiple_tickers_data(tickers)

        n_stocks = len(data_df)
        if n_stocks == 0:
            print("그래프를 그릴 데이터가 없습니다.")
            return

        # 서브플롯 레이아웃 계산 (5열 기준)
        n_cols = 5
        n_rows = (n_stocks + n_cols - 1) // n_cols

        # 서브플롯 생성
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(25, n_rows * 4))

        # axes를 1차원 배열로 변환
        if n_stocks == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        # 각 종목별 그래프 그리기
        for idx, (_, row) in enumerate(data_df.iterrows()):
            ticker = row["ticker"]
            timeseries_data = row["timeseries_data"]
            dates = row["dates"]

            try:
                # 날짜를 x축으로 사용
                axes[idx].plot(dates, timeseries_data, linewidth=1.5)
                axes[idx].set_title(
                    f"{ticker} - closing price", fontsize=12, fontweight="bold"
                )
                axes[idx].set_xlabel("date")
                axes[idx].set_ylabel("closing price (USD)")
                axes[idx].grid(True, alpha=0.3)
                axes[idx].tick_params(axis='x', rotation=45)
            except Exception as e:
                print(f"✗ {ticker} - 그래프 그리기 실패: {e}")
                axes[idx].text(
                    0.5,
                    0.5,
                    f"{ticker}\n그래프 생성 실패",
                    ha="center",
                    va="center",
                    transform=axes[idx].transAxes,
                )

        # 빈 서브플롯 제거
        for idx in range(n_stocks, len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()
        plt.show()
