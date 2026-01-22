from BaseTimeSeriesAnalyzer import BaseTimeSeriesAnalyzer
from StockDataCollector import StockDataCollector
from MaAnalyzer import MaAnalyzer
import pandas as pd


def main():
    tickers = [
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
    collector = StockDataCollector()
    analyzer = BaseTimeSeriesAnalyzer()
    maAnalyzer = MaAnalyzer()

    stock_data = collector.get_multiple_tickers_data(tickers=tickers)
    base_analyzed_data = analyzer.get_filtered_dataframe(data_df=stock_data)

    print(base_analyzed_data)

    # base_analyzed_data의 각 행을 순회하면서 MA 분석 수행
    print("\n" + "=" * 80)
    print("각 종목별 MA 분석 및 예측:")
    print("=" * 80)

    # window 설정: rolling forecast에서 한 번에 예측할 시점의 개수
    # window=1: 매 시점마다 모델을 재학습하여 1-step ahead 예측 (가장 정확)
    window = 1

    ma_results = []
    for idx, row in base_analyzed_data.iterrows():
        # ma_order 먼저 계산하여 0보다 큰 경우만 분석 진행
        ma_order = maAnalyzer.calculate_ma_order(
            acf_values=row["acf_values"],
            confidence_interval=row["confidence_interval"]
        )

        # ma_order가 0보다 큰 경우만 분석 진행
        if ma_order > 0:
            print(f"\n{'='*80}")
            print(f"{row['ticker']} - MA 차수: {ma_order}, 분석 진행 중...")
            print(f"{'='*80}")

            # maAnalyzer에서 예측 및 차트 생성
            result = maAnalyzer.get_filtered_dataframe(
                ticker=row["ticker"],
                timeseries_data=row["timeseries_data"],
                dates=row["dates"],
                ma_order=ma_order,
                window=window,
            )

            if result is not None:
                ma_results.append(result)
                # 결과를 즉시 출력
                print(f"\n✓ {result['ticker']} 분석 완료:")
                print(f"  - MA 차수: {result['ma_order']}")
                print(f"  - MSE (MA): {result['mse_MA']:.4f}")
                print(f"  - MAE: {result['mae_MA_undiff']:.4f}")
        else:
            print(f"\n✗ {row['ticker']} - MA 차수: 0, 분석 건너뜀")

    # 최종 요약
    print("\n" + "=" * 80)
    print(f"전체 분석 완료 - 총 {len(ma_results)}개 종목 분석됨")
    print("=" * 80)


if __name__ == "__main__":
    main()
