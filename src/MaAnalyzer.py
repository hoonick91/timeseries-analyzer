from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import warnings

from BaseTimeSeriesAnalyzer import BaseTimeSeriesAnalyzer

warnings.filterwarnings("ignore")


class MaAnalyzer:
    """MA 모델을 사용한 시계열 예측 분석 클래스"""

    def prepare_and_forecast_data(
        self,
        timeseries_data: np.ndarray,
        dates: pd.DatetimeIndex,
        ticker: str = "value",
        train_ratio: float = 0.9,
        window: int = 2,
        ma_order: int = 2,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
        """데이터를 읽고 차분 후 train/test 분할하여 예측 수행

        Args:
            timeseries_data: numpy array 형태의 시계열 데이터
            dates: 날짜 인덱스 (필수)
            ticker: 티커 심볼 또는 컬럼 이름 (기본값: "value")
            train_ratio: 훈련 데이터 비율 (기본값: 0.9)
            window: rolling forecast window 크기 (기본값: 2)
            ma_order: MA 모델의 차수 (기본값: 2)

        Returns:
            (df, df_diff, pred_df, train_len): 원본 데이터, 차분 데이터, 예측 결과, 훈련 데이터 길이
        """
        # 날짜 인덱스 사용
        df = pd.DataFrame({ticker: timeseries_data}, index=dates)

        # 차분 수행
        diff_data = np.diff(df[ticker], n=1)

        # 차분 데이터는 원본보다 1개 짧으므로 날짜 인덱스도 조정
        df_diff = pd.DataFrame({f"{ticker}_diff": diff_data}, index=dates[1:])

        # 데이터를 train(90%)과 test(10%)로 분할
        train = df_diff[
            : int(train_ratio * len(df_diff))
        ]  # 전체 데이터의 처음부터 90%까지 → 훈련 데이터
        test = df_diff[
            int(train_ratio * len(df_diff)) :
        ]  # 전체 데이터의 90% 이후부터 끝까지 → 테스트 데이터

        pred_df = test.copy()

        TRAIN_LEN = len(train)
        HORIZON = len(test)
        WINDOW = window

        print(f"\n데이터 분석 결과:")
        print(f"- 전체 데이터 길이: {len(df_diff)}")
        print(f"- 훈련 데이터 길이: {TRAIN_LEN}")
        print(f"- 테스트 데이터 길이: {HORIZON}")
        print(f"- MA 차수: {ma_order}")
        print(f"- Window 크기: {WINDOW}\n")

        pred_mean = self.rolling_forecast(
            df_diff, TRAIN_LEN, HORIZON, WINDOW, "mean", ma_order
        )
        pred_last_value = self.rolling_forecast(
            df_diff, TRAIN_LEN, HORIZON, WINDOW, "last", ma_order
        )
        pred_MA = self.rolling_forecast(
            df_diff, TRAIN_LEN, HORIZON, WINDOW, "MA", ma_order
        )

        pred_df["pred_mean"] = pred_mean
        pred_df["pred_last_value"] = pred_last_value
        pred_df["pred_MA"] = pred_MA

        print("예측 결과 미리보기:")
        print(pred_df.head())

        return df, df_diff, pred_df, TRAIN_LEN

    def plot_rolling_forecast_chart(
        self,
        df_diff: pd.DataFrame,
        pred_df: pd.DataFrame,
        train_len: int,
        ma_order: int = 2,
        save_path: str = "figures/CH04_F08_peixeiro.png",
    ) -> None:
        """rolling_forecast로 actual, mean, last, ma에 대해 차트 만들기

        Args:
            df_diff: 차분된 데이터프레임
            pred_df: 예측 결과 데이터프레임
            train_len: 훈련 데이터 길이
            ma_order: MA 모델의 차수 (기본값: 2)
            save_path: 차트를 저장할 경로 (기본값: "figures/CH04_F08_peixeiro.png")
        """
        # 동적으로 생성된 컬럼명 사용 (예: "value_diff", "widget_sales_diff" 등)
        diff_col = df_diff.columns[0]

        fig, ax = plt.subplots()

        ax.plot(df_diff[diff_col])
        ax.plot(pred_df[diff_col], "b-", label="actual")
        ax.plot(pred_df["pred_mean"], "g:", label="mean")
        ax.plot(pred_df["pred_last_value"], "r-.", label="last")
        ax.plot(pred_df["pred_MA"], "k--", label=f"MA({ma_order})")

        ax.legend(loc=2)

        ax.set_xlabel("Time")
        ax.set_ylabel(f"{diff_col} (k$)")

        # 예측 구간을 회색 음영으로 표시
        test_start = train_len
        test_end = len(df_diff)
        test_start_date = df_diff.index[test_start]
        test_end_date = df_diff.index[-1]
        ax.axvspan(test_start_date, test_end_date, color="#808080", alpha=0.2)

        # x축 범위 설정 (예측 구간 전후 일부만 표시)
        margin = min(50, int(train_len * 0.1))
        margin_start_idx = max(0, test_start - margin)
        ax.set_xlim(df_diff.index[margin_start_idx], df_diff.index[-1])

        fig.autofmt_xdate()
        plt.tight_layout()

        plt.savefig(save_path, dpi=300)
        plt.close(fig)

    def calculate_and_plot_mse(
        self,
        pred_df: pd.DataFrame,
        ma_order: int = 2,
        save_path: str = "figures/CH04_F09_peixeiro.png",
    ) -> tuple[float, float, float]:
        """MSE 계산해서 차트 만들기

        Args:
            pred_df: 예측 결과 데이터프레임
            ma_order: MA 모델의 차수 (기본값: 2)
            save_path: 차트를 저장할 경로 (기본값: "figures/CH04_F09_peixeiro.png")
        """
        # 동적으로 생성된 컬럼명 사용 (pred_df의 첫 번째 컬럼이 실제값)
        actual_col = pred_df.columns[0]

        mse_mean = mean_squared_error(pred_df[actual_col], pred_df["pred_mean"])
        mse_last = mean_squared_error(pred_df[actual_col], pred_df["pred_last_value"])
        mse_MA = mean_squared_error(pred_df[actual_col], pred_df["pred_MA"])

        print(mse_mean, mse_last, mse_MA)

        fig, ax = plt.subplots()

        x = ["mean", "last_value", f"MA({ma_order})"]
        y = [mse_mean, mse_last, mse_MA]

        ax.bar(x, y, width=0.4)
        ax.set_xlabel("Methods")
        ax.set_ylabel("MSE")
        # y축 범위를 데이터에 맞춰 동적 설정 (최대값의 1.2배)
        max_mse = max(y)
        ax.set_ylim(0, max_mse * 1.2)

        for index, value in enumerate(y):
            # 텍스트 위치를 동적으로 계산 (최대값의 2.5%)
            offset = max_mse * 0.025
            plt.text(x=index, y=value + offset, s=str(round(value, 2)), ha="center")

        plt.tight_layout()

        plt.savefig(save_path, dpi=300)
        plt.close(fig)

        return mse_mean, mse_last, mse_MA

    def inverse_diff_and_plot(
        self,
        df: pd.DataFrame,
        pred_df: pd.DataFrame,
        train_len: int,
        ma_order: int = 2,
        save_path: str = "figures/CH04_F11_peixeiro.png",
    ) -> pd.DataFrame:
        """차분된 예측값을 원래 스케일로 되돌리기

        Args:
            df: 원본 데이터프레임
            pred_df: 예측 결과 데이터프레임
            train_len: 훈련 데이터 길이 (차분 후 기준)
            ma_order: MA 모델의 차수 (기본값: 2)
            save_path: 차트를 저장할 경로 (기본값: "figures/CH04_F11_peixeiro.png")
        """
        # 동적으로 생성된 컬럼명 사용
        original_col = df.columns[0]
        pred_col = f"pred_{original_col}"

        # 차분된 예측값을 원래 스케일로 되돌리기 (역차분)
        # 차분은 원본 데이터 길이를 1 줄이므로, 원본 데이터에서는 train_len+1부터 시작
        # 예: df_diff[train_len]은 df[train_len+1] - df[train_len]이므로
        #     역차분 시작점은 df[train_len], 할당 위치는 df[train_len+1:]
        df[pred_col] = np.nan  # NaN으로 초기화

        # 역차분: 시작점 + 차분 예측값의 누적합
        base_value = df[original_col].iloc[train_len]
        pred_values = base_value + pred_df["pred_MA"].cumsum().values

        # 날짜 인덱스를 사용하여 할당 (iloc로 위치 기반 할당)
        start_idx = train_len + 1
        end_idx = start_idx + len(pred_values)
        df.iloc[start_idx:end_idx, df.columns.get_loc(pred_col)] = pred_values

        # 원래 스케일로 되돌린 예측 결과 시각화
        fig, ax = plt.subplots()  # 그래프 생성

        # 데이터 플롯 (DataFrame에 날짜 인덱스가 있으면 자동으로 x축에 날짜 표시)
        ax.plot(df.index, df[original_col], "b-", label="actual")  # 실제값: 파란색 실선
        ax.plot(
            df.index, df[pred_col], "k--", label=f"MA({ma_order})"
        )  # 예측값: 검은색 점선

        ax.legend(loc=2)  # 범례 표시 (위치: 왼쪽 위)

        # 축 레이블 설정
        ax.set_xlabel("Date")  # x축: 날짜
        ax.set_ylabel(f"{original_col} (K$)")  # y축: 가격

        # 예측 구간을 회색 음영으로 표시
        # 원본 데이터 기준이므로 train_len+1부터 시작
        test_start_idx = train_len + 1
        test_end_idx = len(df) - 1

        # 날짜로 예측 구간 표시
        test_start_date = df.index[test_start_idx]
        test_end_date = df.index[test_end_idx]
        ax.axvspan(test_start_date, test_end_date, color="#808080", alpha=0.2)

        # x축 범위 설정 (예측 구간 전후 일부만 표시)
        margin = min(50, int(train_len * 0.1))
        margin_start_idx = max(0, test_start_idx - margin)
        ax.set_xlim(df.index[margin_start_idx], df.index[test_end_idx])

        fig.autofmt_xdate()  # x축 날짜 레이블 자동 포맷팅 (겹침 방지)
        plt.tight_layout()  # 그래프 레이아웃 자동 조정

        plt.savefig(save_path, dpi=300)  # 고해상도로 저장
        plt.close(fig)

        return df

    def calculate_mae(self, df: pd.DataFrame, train_len: int) -> float:
        """표준절대오차를 측정하기

        Args:
            df: 원본 데이터프레임
            train_len: 훈련 데이터 길이 (차분 후 기준)
        """
        # 동적으로 생성된 컬럼명 사용
        original_col = df.columns[0]
        pred_col = f"pred_{original_col}"

        # 원본 데이터 기준이므로 train_len+1부터 시작
        mae_MA_undiff = mean_absolute_error(
            df[original_col].iloc[train_len + 1 :], df[pred_col].iloc[train_len + 1 :]
        )
        print(mae_MA_undiff)
        return mae_MA_undiff

    def calculate_ma_order(
        self, acf_values: np.ndarray, confidence_interval: float
    ) -> int:
        """ACF 값으로부터 MA 차수 계산

        Args:
            acf_values: 자기상관 함수 값
            confidence_interval: 신뢰구간

        Returns:
            int: MA 차수 (0 이상)
        """
        ma_order = 0
        max_ma_order = 10  # 실무적 제한

        for lag in range(1, min(len(acf_values), max_ma_order + 1)):
            if np.abs(acf_values[lag]) > confidence_interval:
                ma_order = lag
            else:
                break

        return ma_order

    def get_filtered_dataframe(
        self,
        ticker: str,
        timeseries_data: np.ndarray,
        dates: pd.DatetimeIndex,
        ma_order: int,
        window: int = 1,
    ) -> dict:
        """단일 종목에 대해 예측 및 차트 생성

        Args:
            ticker: 종목 티커
            timeseries_data: 시계열 데이터
            dates: 날짜 인덱스
            ma_order: MA 차수 (TimeSeriesAnalyzer에서 미리 계산됨)
            window: rolling forecast window 크기 (기본값: 1)

        Returns:
            dict: ma_order 및 분석 결과가 담긴 딕셔너리
        """
        try:

            # 예측 수행
            result_df, df_diff, pred_df, train_len = self.prepare_and_forecast_data(
                timeseries_data=timeseries_data,
                dates=dates,
                ticker=ticker,
                ma_order=ma_order,
                window=window,
            )

            # rolling_forecast로 actual, mean, last, ma에 대해 차트 만들기
            self.plot_rolling_forecast_chart(
                df_diff, pred_df, train_len, ma_order=ma_order, save_path=f"figures/{ticker}_ma_diff.png"
            )

            # MSE 계산해서 차트 만들기
            mse_mean, mse_last, mse_MA = self.calculate_and_plot_mse(
                pred_df, ma_order=ma_order, save_path=f"figures/{ticker}_ma_mse.png"
            )

            # 차분된 예측값을 원래 스케일로 되돌리기
            result_df = self.inverse_diff_and_plot(
                result_df, pred_df, train_len, ma_order=ma_order, save_path=f"figures/{ticker}_ma_result.png"
            )

            # 표준절대오차를 측정하기
            mae_MA_undiff = self.calculate_mae(result_df, train_len)

            return {
                "ticker": ticker,
                "ma_order": ma_order,
                "timeseries_data": timeseries_data,
                "dates": dates,
                "mse_mean": mse_mean,
                "mse_last": mse_last,
                "mse_MA": mse_MA,
                "mae_MA_undiff": mae_MA_undiff,
            }

        except Exception as e:
            print(f"✗ {ticker} - 분석 실패: {e}")
            return None

    def rolling_forecast(
        self,
        df: pd.DataFrame,
        train_len: int,
        horizon: int,
        window: int,
        method: str,
        ma_order: int = 2,
    ) -> list:

        total_len = train_len + horizon

        if method == "mean":
            pred_mean = []

            for i in range(train_len, total_len, window):
                mean = np.mean(df[:i].values)
                pred_mean.extend(mean for _ in range(window))

            # range(train_len, total_len, window)가 window 단위로 증가하므로
            # 반복 횟수는 ceil(horizon/window)가 되어 horizon보다 많은 예측값 생성 가능
            # 예: horizon=25, window=2일 때 13회 반복 → 26개 생성
            # 따라서 정확히 horizon 길이만큼만 반환
            return pred_mean[:horizon]

        elif method == "last":
            pred_last_value = []

            for i in range(train_len, total_len, window):
                last_value = df[:i].iloc[-1].values[0]
                pred_last_value.extend(last_value for _ in range(window))

            # window 단위 반복으로 horizon보다 많은 예측값이 생성될 수 있으므로 슬라이싱
            return pred_last_value[:horizon]

        elif method == "MA":
            pred_MA = []

            for i in range(train_len, total_len, window):
                # ma_order 파라미터를 사용하여 MA 차수 동적 설정
                model = SARIMAX(df[:i], order=(0, 0, ma_order))
                res = model.fit(disp=False)
                predictions = res.get_prediction(0, i + window - 1)
                oos_pred = predictions.predicted_mean.iloc[-window:]
                pred_MA.extend(oos_pred)

            # window 단위 반복으로 horizon보다 많은 예측값이 생성될 수 있으므로 슬라이싱
            return pred_MA[:horizon]


def main():

    # df, df_diff, pred_df, train_len = prepare_and_forecast_data()
    data = BaseTimeSeriesAnalyzer().get_filtered_dataframe()

    # data에서 파라미터 가져오기
    # ma_order = data['ma_order'].iloc[0]

    # window 설정: rolling forecast에서 한 번에 예측할 시점의 개수
    # window=1: 매 시점마다 모델을 재학습하여 1-step ahead 예측 (가장 정확)
    # window = 1

    # df, df_diff, pred_df, train_len = prepare_and_forecast_data(
    #     timeseries_data=data['timeseries_data'].iloc[0],
    #     dates=data['dates'].iloc[0],
    #     ticker=data['ticker'].iloc[0],
    #     ma_order=ma_order,
    #     window=window
    # )

    # rolling_forecast로 actual, mean, last, ma에 대해 차트 만들기
    # plot_rolling_forecast_chart(df_diff, pred_df, train_len, ma_order=ma_order)

    # MSE 계산해서 차트 만들기
    # mse_mean, mse_last, mse_MA = calculate_and_plot_mse(pred_df, ma_order=ma_order)

    # 차분된 예측값을 원래 스케일로 되돌리기
    # df = inverse_diff_and_plot(df, pred_df, train_len, ma_order=ma_order)

    # 표준절대오차를 측정하기
    # mae_MA_undiff = calculate_mae(df, train_len)


if __name__ == "__main__":
    main()
