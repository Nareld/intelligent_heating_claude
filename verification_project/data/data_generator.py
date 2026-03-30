"""
数据生成模块：生成模拟的供热系统运行数据
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


class HeatLoadDataGenerator:
    """热负荷数据生成器"""

    def __init__(self, days=180, seed=42):
        """
        初始化数据生成器

        Args:
            days: 生成数据的天数（默认一个供暖季180天）
            seed: 随机种子
        """
        self.days = days
        np.random.seed(seed)

    def generate_outdoor_temperature(self):
        """生成室外温度数据（模拟冬季温度变化）"""
        hours = self.days * 24
        t = np.arange(hours)

        # 基础温度趋势（从初冬到深冬再到初春）
        base_temp = -5 + 10 * np.sin(2 * np.pi * t / (self.days * 24) - np.pi/2)

        # 日温差（白天暖，夜间冷）
        daily_variation = 5 * np.sin(2 * np.pi * t / 24)

        # 随机波动
        noise = np.random.normal(0, 2, hours)

        outdoor_temp = base_temp + daily_variation + noise
        return outdoor_temp

    def generate_heat_load(self, outdoor_temp):
        """
        根据室外温度生成热负荷数据
        热负荷与室外温度呈负相关关系
        """
        base_load = 425
        temp_coefficient = -8
        hours = len(outdoor_temp)
        t = np.arange(hours)
        hour_of_day = t % 24

        # 早晚高峰
        time_factor = np.zeros(hours)
        time_factor += 30 * np.exp(-((hour_of_day - 7)**2) / 8)
        time_factor += 40 * np.exp(-((hour_of_day - 20)**2) / 8)

        # 工作日/周末差异
        day_of_week = (t // 24) % 7
        weekend_factor = np.where((day_of_week == 5) | (day_of_week == 6), -20, 0)

        noise = np.random.normal(0, 10, hours)

        heat_load = (base_load + temp_coefficient * outdoor_temp +
                    time_factor + weekend_factor + noise)
        heat_load = np.clip(heat_load, 300, 550)
        return heat_load

    def generate_dataset(self):
        """生成完整的数据集"""
        start_date = datetime(2025, 11, 1)
        hours = self.days * 24
        timestamps = [start_date + timedelta(hours=i) for i in range(hours)]

        outdoor_temp = self.generate_outdoor_temperature()
        heat_load = self.generate_heat_load(outdoor_temp)

        df = pd.DataFrame({
            'timestamp': timestamps,
            'outdoor_temp': outdoor_temp,
            'heat_load': heat_load,
            'hour': [t.hour for t in timestamps],
            'day_of_week': [t.weekday() for t in timestamps],
            'is_weekend': [1 if t.weekday() >= 5 else 0 for t in timestamps]
        })
        return df

    def generate_heat_load(self, outdoor_temp):
        """
        根据室外温度生成热负荷数据

        热负荷与室外温度呈负相关关系
        """
        # 基础负荷（300-550 MW）
        base_load = 425

        # 温度影响系数（温度越低，负荷越高）
        temp_coefficient = -8

        # 时段影响（早晚高峰）
        hours = len(outdoor_temp)
        t = np.arange(hours)
        hour_of_day = t % 24

        # 早高峰（6-9点）和晚高峰（18-22点）
        time_factor = np.zeros(hours)
        time_factor += 30 * np.exp(-((hour_of_day - 7)**2) / 8)  # 早高峰
        time_factor += 40 * np.exp(-((hour_of_day - 20)**2) / 8)  # 晚高峰

        # 工作日/周末差异
        day_of_week = (t // 24) % 7
        weekend_factor = np.where((day_of_week == 5) | (day_of_week == 6), -20, 0)

        # 随机波动
        noise = np.random.normal(0, 10, hours)

        heat_load = (base_load +
                    temp_coefficient * outdoor_temp +
                    time_factor +
                    weekend_factor +
                    noise)

        # 限制在合理范围内
        heat_load = np.clip(heat_load, 300, 550)

        return heat_load

    def generate_dataset(self):
        """生成完整的数据集"""
        # 生成时间序列
        start_date = datetime(2025, 11, 1)
        hours = self.days * 24
        timestamps = [start_date + timedelta(hours=i) for i in range(hours)]

        # 生成特征数据
        outdoor_temp = self.generate_outdoor_temperature()
        heat_load = self.generate_heat_load(outdoor_temp)

        # 创建 DataFrame
        df = pd.DataFrame({
            'timestamp': timestamps,
            'outdoor_temp': outdoor_temp,
            'heat_load': heat_load,
            'hour': [t.hour for t in timestamps],
            'day_of_week': [t.weekday() for t in timestamps],
            'is_weekend': [1 if t.weekday() >= 5 else 0 for t in timestamps]
        })

        return df


if __name__ == '__main__':
    # 测试数据生成
    generator = HeatLoadDataGenerator(days=180)
    df = generator.generate_dataset()

    print("数据集生成完成！")
    print(f"数据形状: {df.shape}")
    print(f"\n前5行数据:")
    print(df.head())
    print(f"\n数据统计:")
    print(df.describe())

    # 保存数据
    df.to_csv('heating_data.csv', index=False)
    print("\n数据已保存到 heating_data.csv")
