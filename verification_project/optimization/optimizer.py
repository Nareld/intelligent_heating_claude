"""
优化调度算法
基于预测结果进行多目标优化
"""
import numpy as np
from scipy.optimize import minimize


class HeatOptimizer:
    """供热系统优化调度器"""

    def __init__(self, coal_price=800, emission_factor=0.3):
        """
        初始化优化器

        Args:
            coal_price: 煤价（元/吨标煤）
            emission_factor: 排放系数
        """
        self.coal_price = coal_price
        self.emission_factor = emission_factor

        # 系统参数
        self.boiler_efficiency = 0.85  # 锅炉效率
        self.min_supply_temp = 65  # 最低供水温度
        self.max_supply_temp = 85  # 最高供水温度
        self.min_flow_rate = 0.7  # 最小流量比例
        self.max_flow_rate = 1.2  # 最大流量比例

    def calculate_coal_consumption(self, heat_load, supply_temp, flow_rate):
        """
        计算燃煤消耗

        Args:
            heat_load: 热负荷 (MW)
            supply_temp: 供水温度 (°C)
            flow_rate: 循环流量比例
        """
        # 简化模型：煤耗与热负荷成正比，与效率成反比
        # 温度越高，效率略有下降
        temp_penalty = 1 + 0.002 * (supply_temp - 75)
        flow_penalty = 1 + 0.05 * abs(flow_rate - 1.0)

        # 标煤消耗 (吨/小时)
        coal_consumption = (heat_load * temp_penalty * flow_penalty) / \
                          (self.boiler_efficiency * 29.3)  # 29.3 MJ/kg标煤

        return coal_consumption

    def calculate_comfort_penalty(self, supply_temp, outdoor_temp, heat_load):
        """
        计算舒适度惩罚

        Args:
            supply_temp: 供水温度
            outdoor_temp: 室外温度
            heat_load: 热负荷
        """
        # 理想供水温度（根据室外温度）
        ideal_temp = 75 - 0.5 * outdoor_temp

        # 温度偏差惩罚
        temp_deviation = abs(supply_temp - ideal_temp)
        comfort_penalty = temp_deviation ** 2

        return comfort_penalty

    def optimize_single_hour(self, heat_load, outdoor_temp, alpha=0.5, beta=0.3, gamma=0.2):
        """
        单小时优化

        Args:
            heat_load: 预测热负荷
            outdoor_temp: 室外温度
            alpha: 燃煤成本权重
            beta: 排放成本权重
            gamma: 舒适度权重
        """
        def objective(x):
            supply_temp, flow_rate = x

            # 燃煤成本
            coal_cons = self.calculate_coal_consumption(heat_load, supply_temp, flow_rate)
            coal_cost = coal_cons * self.coal_price

            # 排放成本
            emission_cost = coal_cons * self.emission_factor * 100

            # 舒适度惩罚
            comfort_penalty = self.calculate_comfort_penalty(supply_temp, outdoor_temp, heat_load)

            # 多目标函数
            total_cost = alpha * coal_cost + beta * emission_cost + gamma * comfort_penalty

            return total_cost

        # 约束条件
        bounds = [
            (self.min_supply_temp, self.max_supply_temp),  # 供水温度
            (self.min_flow_rate, self.max_flow_rate)       # 流量比例
        ]

        # 初始猜测
        x0 = [75, 1.0]

        # 求解
        result = minimize(objective, x0, bounds=bounds, method='L-BFGS-B')

        if result.success:
            optimal_temp, optimal_flow = result.x
            optimal_cost = result.fun
            coal_cons = self.calculate_coal_consumption(heat_load, optimal_temp, optimal_flow)

            return {
                'supply_temp': optimal_temp,
                'flow_rate': optimal_flow,
                'coal_consumption': coal_cons,
                'total_cost': optimal_cost
            }
        else:
            # 如果优化失败，返回默认值
            return {
                'supply_temp': 75,
                'flow_rate': 1.0,
                'coal_consumption': self.calculate_coal_consumption(heat_load, 75, 1.0),
                'total_cost': 0
            }

    def optimize_schedule(self, heat_loads, outdoor_temps, alpha=0.5, beta=0.3, gamma=0.2):
        """
        优化整个时段的调度方案

        Args:
            heat_loads: 预测热负荷数组
            outdoor_temps: 室外温度数组
            alpha, beta, gamma: 目标函数权重
        """
        results = []

        for i in range(len(heat_loads)):
            result = self.optimize_single_hour(
                heat_loads[i],
                outdoor_temps[i],
                alpha, beta, gamma
            )
            results.append(result)

        return results

    def baseline_strategy(self, heat_loads):
        """
        基准策略（传统人工调节）

        固定供水温度80°C，固定流量比例1.0
        """
        results = []

        for heat_load in heat_loads:
            coal_cons = self.calculate_coal_consumption(heat_load, 80, 1.0)
            results.append({
                'supply_temp': 80,
                'flow_rate': 1.0,
                'coal_consumption': coal_cons,
                'total_cost': coal_cons * self.coal_price
            })

        return results
