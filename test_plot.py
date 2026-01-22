"""
StockDataCollector 그래프 그리기 테스트
"""

from src.StockDataCollector import StockDataCollector

# 데이터 수집 및 그래프 그리기
collector = StockDataCollector()
tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "BRK-B", "TSM", "V"]

# tickers를 직접 전달하여 그래프 그리기
collector.plot_day_prices(tickers)
