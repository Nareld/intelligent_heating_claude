"""
LSTM 热负荷预测模型
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

try:
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("警告: TensorFlow 未安装，将使用简化的预测模型")


class LSTMPredictor:
    """基于 LSTM 的热负荷预测器"""

    def __init__(self, lookback=24, forecast_horizon=24):
        """
        初始化预测器

        Args:
            lookback: 回看窗口（小时）
            forecast_horizon: 预测时长（小时）
        """
        self.lookback = lookback
        self.forecast_horizon = forecast_horizon
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def prepare_data(self, df, features=['outdoor_temp', 'hour', 'day_of_week', 'is_weekend']):
        """准备训练数据"""
        X, y = [], []

        for i in range(len(df) - self.lookback - self.forecast_horizon + 1):
            X.append(df[features].iloc[i:i+self.lookback].values)
            y.append(df['heat_load'].iloc[i+self.lookback:i+self.lookback+self.forecast_horizon].values)

        return np.array(X), np.array(y)
