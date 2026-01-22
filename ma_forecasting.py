# from statsmodels.tsa.statespace.sarimax import SARIMAX
# from statsmodels.tsa.arima_process import ArmaProcess
# from statsmodels.graphics.tsaplots import plot_acf
# from statsmodels.tsa.stattools import adfuller
# from sklearn.metrics import mean_squared_error
# from sklearn.metrics import mean_absolute_error
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd

# import warnings

# warnings.filterwarnings("ignore")


# def rolling_forecast(
#     df: pd.DataFrame, train_len: int, horizon: int, window: int, method: str
# ) -> list:

#     total_len = train_len + horizon

#     if method == "mean":
#         pred_mean = []

#         for i in range(train_len, total_len, window):
#             mean = np.mean(df[:i].values)
#             pred_mean.extend(mean for _ in range(window))

#         return pred_mean

#     elif method == "last":
#         pred_last_value = []

#         for i in range(train_len, total_len, window):
#             last_value = df[:i].iloc[-1].values[0]
#             pred_last_value.extend(last_value for _ in range(window))

#         return pred_last_value

#     elif method == "MA":
#         pred_MA = []

#         for i in range(train_len, total_len, window):
#             model = SARIMAX(df[:i], order=(0, 0, 2))
#             res = model.fit(disp=False)
#             predictions = res.get_prediction(0, i + window - 1)
#             oos_pred = predictions.predicted_mean.iloc[-window:]
#             pred_MA.extend(oos_pred)

#         return pred_MA


# def plot_rolling_forecast_chart(df_diff: pd.DataFrame, pred_df: pd.DataFrame) -> None:
#     """rolling_forecast로 actual, mean, last, ma에 대해 차트 만들기"""
#     fig, ax = plt.subplots()

#     ax.plot(df_diff["widget_sales_diff"])
#     ax.plot(pred_df["widget_sales_diff"], "b-", label="actual")
#     ax.plot(pred_df["pred_mean"], "g:", label="mean")
#     ax.plot(pred_df["pred_last_value"], "r-.", label="last")
#     ax.plot(pred_df["pred_MA"], "k--", label="MA(2)")

#     ax.legend(loc=2)

#     ax.set_xlabel("Time")
#     ax.set_ylabel("Widget sales - diff (k$)")

#     ax.axvspan(449, 498, color="#808080", alpha=0.2)

#     ax.set_xlim(430, 500)

#     plt.xticks([439, 468, 498], ["Apr", "May", "Jun"])

#     fig.autofmt_xdate()
#     plt.tight_layout()

#     plt.savefig("figures/CH04_F08_peixeiro.png", dpi=300)


# def calculate_and_plot_mse(pred_df: pd.DataFrame) -> tuple[float, float, float]:
#     """MSE 계산해서 차트 만들기"""
#     mse_mean = mean_squared_error(pred_df["widget_sales_diff"], pred_df["pred_mean"])
#     mse_last = mean_squared_error(
#         pred_df["widget_sales_diff"], pred_df["pred_last_value"]
#     )
#     mse_MA = mean_squared_error(pred_df["widget_sales_diff"], pred_df["pred_MA"])

#     print(mse_mean, mse_last, mse_MA)

#     fig, ax = plt.subplots()

#     x = ["mean", "last_value", "MA(2)"]
#     y = [mse_mean, mse_last, mse_MA]

#     ax.bar(x, y, width=0.4)
#     ax.set_xlabel("Methods")
#     ax.set_ylabel("MSE")
#     ax.set_ylim(0, 5)

#     for index, value in enumerate(y):
#         plt.text(x=index, y=value + 0.25, s=str(round(value, 2)), ha="center")

#     plt.tight_layout()

#     plt.savefig("figures/CH04_F09_peixeiro.png", dpi=300)

#     return mse_mean, mse_last, mse_MA


# def inverse_diff_and_plot(df: pd.DataFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
#     """차분된 예측값을 원래 스케일로 되돌리기"""
#     # 차분된 예측값을 원래 스케일로 되돌리기 (역차분)
#     df["pred_widget_sales"] = pd.Series()  # 빈 컬럼 생성
#     df["pred_widget_sales"][450:] = (
#         df["widget_sales"].iloc[450] + pred_df["pred_MA"].cumsum()
#         # 시작점(450번째 실제값) + 차분 예측값의 누적합 = 원래 스케일의 예측값
#     )

#     # 원래 스케일로 되돌린 예측 결과 시각화
#     fig, ax = plt.subplots()  # 그래프 생성

#     # 데이터 플롯
#     ax.plot(df["widget_sales"], "b-", label="actual")  # 실제값: 파란색 실선
#     ax.plot(df["pred_widget_sales"], "k--", label="MA(2)")  # 예측값: 검은색 점선

#     ax.legend(loc=2)  # 범례 표시 (위치: 왼쪽 위)

#     # 축 레이블 설정
#     ax.set_xlabel("Time")  # x축: 시간
#     ax.set_ylabel("Widget sales (K$)")  # y축: 판매량 (천 달러)

#     # 예측 구간을 회색 음영으로 표시 (450~500)
#     ax.axvspan(450, 500, color="#808080", alpha=0.2)

#     ax.set_xlim(400, 500)  # x축 범위를 400~500으로 제한 (최근 데이터만 표시)

#     # x축 눈금을 월 이름으로 표시
#     plt.xticks([409, 439, 468, 498], ["Mar", "Apr", "May", "Jun"])

#     fig.autofmt_xdate()  # x축 날짜 레이블 자동 포맷팅 (겹침 방지)
#     plt.tight_layout()  # 그래프 레이아웃 자동 조정

#     plt.savefig("figures/CH04_F11_peixeiro.png", dpi=300)  # 고해상도로 저장

#     return df


# def calculate_mae(df: pd.DataFrame) -> float:
#     """표준절대오차를 측정하기"""
#     mae_MA_undiff = mean_absolute_error(
#         df["widget_sales"].iloc[450:], df["pred_widget_sales"].iloc[450:]
#     )
#     print(mae_MA_undiff)
#     return mae_MA_undiff


# def prepare_and_forecast_data(
#     csv_file_path: str = "data/widget_sales.csv",
#     train_ratio: float = 0.9,
#     window: int = 2,
# ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
#     """데이터를 읽고 차분 후 train/test 분할하여 예측 수행"""

#     df = pd.read_csv(csv_file_path)
#     widget_sales_diff = np.diff(df["widget_sales"], n=1)

#     ADF_result = adfuller(widget_sales_diff)
#     print(f"ADF Statistic: {ADF_result[0]}")
#     print(f"p-value: {ADF_result[1]}")

#     df_diff = pd.DataFrame({"widget_sales_diff": widget_sales_diff})

#     # 데이터를 train(90%)과 test(10%)로 분할
#     train = df_diff[
#         : int(train_ratio * len(df_diff))
#     ]  # 전체 데이터의 처음부터 90%까지 → 훈련 데이터
#     test = df_diff[
#         int(train_ratio * len(df_diff)) :
#     ]  # 전체 데이터의 90% 이후부터 끝까지 → 테스트 데이터

#     pred_df = test.copy()

#     TRAIN_LEN = len(train)
#     HORIZON = len(test)
#     WINDOW = window

#     pred_mean = rolling_forecast(df_diff, TRAIN_LEN, HORIZON, WINDOW, "mean")
#     pred_last_value = rolling_forecast(df_diff, TRAIN_LEN, HORIZON, WINDOW, "last")
#     pred_MA = rolling_forecast(df_diff, TRAIN_LEN, HORIZON, WINDOW, "MA")

#     pred_df["pred_mean"] = pred_mean
#     pred_df["pred_last_value"] = pred_last_value
#     pred_df["pred_MA"] = pred_MA

#     print(pred_df.head())

#     return df, df_diff, pred_df


# def main():

#     df, df_diff, pred_df = prepare_and_forecast_data()

#     # rolling_forecast로 actual, mean, last, ma에 대해 차트 만들기
#     plot_rolling_forecast_chart(df_diff, pred_df)

#     # MSE 계산해서 차트 만들기
#     mse_mean, mse_last, mse_MA = calculate_and_plot_mse(pred_df)

#     # 차분된 예측값을 원래 스케일로 되돌리기
#     df = inverse_diff_and_plot(df, pred_df)

#     # 표준절대오차를 측정하기
#     mae_MA_undiff = calculate_mae(df)


# if __name__ == "__main__":
#     main()
