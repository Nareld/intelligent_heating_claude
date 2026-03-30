"""
简化的预测模型（不依赖 TensorFlow）
基于历史平均和温度相关性的预测方法
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class SimplePredictor:
    """简化的热负荷预测器"""

    def __init__(self, lookback=24, forecast_horizon=24):
        self.lookback = lookback
        self.forecast_horizon = forecast_horizon
        self.temp_coef = -8.0  # 温度系数
        self.base_load = 425.0  # 基础负荷

    def train(self, df):
        """训练模型（计算历史统计特征）"""
        # 计算每小时的平均负荷
        self.hourly_avg = df.groupby('hour')['heat_load'].mean().to_dict()

        # 计算温度-负荷相关性
        temp_load_corr = np.corrcoef(df['outdoor_temp'], df['heat_load'])[0, 1]
        print(f"温度-负荷相关系数: {temp_load_corr:.3f}")

        # 计算工作日/周末差异
        self.weekday_avg = df[df['is_weekend']==0]['heat_load'].mean()
        self.weekend_avg = df[df['is_weekend']==1]['heat_load'].mean()

        return self

    def predict(self, df_test, future_temp):
        """
        预测未来热负荷

        Args:
            df_test: 测试数据
            future_temp: 未来24小时的温度预测
        """
        predictions = []

        for i in range(len(future_temp)):
            hour = (df_test.iloc[-1]['hour'] + i + 1) % 24
            is_weekend = df_test.iloc[-1]['is_weekend']

            # 基于温度的预测
            temp_effect = self.temp_coef * future_temp[i]

            # 基于时段的预测
            hour_effect = self.hourly_avg.get(hour, 0) - self.base_load

            # 工作日/周末调整
            weekend_effect = -20 if is_weekend else 0

            pred = self.base_load + temp_effect + hour_effect + weekend_effect
            predictions.append(np.clip(pred, 300, 550))

        return np.array(predictions)

    def evaluate(self, y_true, y_pred):
        """评估预测效果"""
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        rmse = np.sqrt(np.mean((y_true - y_pred)**2))

        return {'MAPE': mape, 'RMSE': rmse}
