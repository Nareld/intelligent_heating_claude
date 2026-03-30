"""
场景2：夜间低谷调节（背压式热电联产）

背景说明：
背压式热电联产机组存在刚性热电耦合约束：
    P_e = α × Q_h   （α 为热电比，背压机组约 0.3-0.5）

这意味着：
- 不能独立调节电功率和热功率
- 夜间热负荷低 → 机组出力低 → 发电量也低
- 夜间电价低，此时增加出力发电收益反而下降，不经济

正确的优化逻辑：
- 利用管网蓄热能力，夜间少供热（机组低出力），白天多供热（机组高出力）
- 白天电价高，高出力时发电收益更高
- MPC目标：在满足用户热需求的前提下，把供热高峰移到电价高的时段
- 节省来源：白天高电价时段多发电的收益 > 夜间低出力的燃料节省
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

from mpc.mpc_controller import MPCController


class NightValleyScenario:
    """夜间低谷调节场景（背压式热电联产）"""

    def __init__(self):
        self.scenario_name = "场景2：夜间低谷调节（背压热电联产）"
        self.duration = 48
        self.alpha = 0.35        # 热电比：P_e = alpha × Q_h
        self.coal_price = 800    # 元/吨标煤
        self.coal_heat = 29.3    # MJ/kg

    def generate_scenario_data(self):
        """生成场景数据"""
        hours = self.duration
        t = np.arange(hours)
        hour_of_day = t % 24

        outdoor_temp = -8 + 3 * np.sin(2 * np.pi * t / 24)

        # 热负荷：昼夜差异明显
        base_load = 425
        heat_demand = base_load + (-8) * outdoor_temp
        day_factor = np.where((hour_of_day >= 6) & (hour_of_day <= 22), 40, -40)
        peak_factor = (40 * np.exp(-((hour_of_day - 7)**2) / 8) +
                      50 * np.exp(-((hour_of_day - 20)**2) / 8))
        heat_demand += day_factor + peak_factor
        heat_demand = np.clip(heat_demand, 300, 600)

        # 分时电价：白天高，夜间低
        electricity_price = np.where(
            (hour_of_day >= 22) | (hour_of_day < 6), 0.3,   # 夜间低谷
            np.where((hour_of_day >= 8) & (hour_of_day <= 22), 0.8, 0.5)  # 白天高峰/平时
        )

        return outdoor_temp, heat_demand, electricity_price

    def _calc_revenue(self, Q, electricity_price):
        """
        计算热电联产综合收益

        收益 = 发电收益 - 燃料成本
        发电收益 = P_e × electricity_price = alpha × Q × electricity_price
        燃料成本 = Q / (boiler_eff × coal_heat) × coal_price
        """
        boiler_eff = 0.85
        power_revenue = self.alpha * Q * electricity_price * 1000  # kW→MW换算
        fuel_cost = Q / (boiler_eff * self.coal_heat) * self.coal_price
        net_revenue = power_revenue - fuel_cost
        return net_revenue, power_revenue, fuel_cost

    def baseline_control(self, heat_demand, electricity_price):
        """基准控制：按需供热，不考虑电价时段"""
        Q = heat_demand.copy()
        net_revenue, power_revenue, fuel_cost = self._calc_revenue(Q, electricity_price)
        return {
            'Q': Q,
            'T_supply': np.full(len(Q), 75.0),
            'flow': np.ones(len(Q)),
            'power_output': self.alpha * Q,
            'fuel_cost': np.sum(fuel_cost),
            'power_revenue': np.sum(power_revenue),
            'net_revenue': np.sum(net_revenue),
            'total_cost': np.sum(fuel_cost) - np.sum(power_revenue),
        }

    def mpc_control(self, heat_demand, outdoor_temp, electricity_price):
        """
        MPC控制：利用管网蓄热，把供热高峰移到电价高的时段

        优化逻辑：
        - 夜间电价低：适当降低出力，减少低收益发电，管网放热补充用户需求
        - 白天电价高：适当提高出力，增加高收益发电，同时向管网充热
        """
        mpc = MPCController(prediction_horizon=12, control_horizon=6)
        x_current = np.array([75.0, 55.0])
        E_stored = 200.0   # 初始蓄热量 (MWh)，模拟管网有一定蓄热
        E_max = 500.0

        T_supply_history = [x_current[0]]
        Q_history = []
        flow_history = []

        for k in range(len(heat_demand)):
            forecast_horizon = min(mpc.N, len(heat_demand) - k)
            heat_forecast = heat_demand[k:k+forecast_horizon]
            temp_forecast = outdoor_temp[k:k+forecast_horizon]
            price_forecast = electricity_price[k:k+forecast_horizon]

            if len(heat_forecast) < mpc.N:
                heat_forecast = np.pad(heat_forecast, (0, mpc.N - len(heat_forecast)), mode='edge')
                temp_forecast = np.pad(temp_forecast, (0, mpc.N - len(temp_forecast)), mode='edge')
                price_forecast = np.pad(price_forecast, (0, mpc.N - len(price_forecast)), mode='edge')

            storage_ratio = E_stored / E_max

            if price_forecast[0] < 0.5:  # 夜间低谷：降低出力，用蓄热补充
                # 有蓄热时允许 Q 低于需求（放热），减少低价时段发电
                discharge_fraction = 0.35 * storage_ratio
                effective_forecast = heat_forecast * (1.0 - discharge_fraction)
                weights = {'fuel': 0.6, 'demand': 0.4, 'comfort': 0.3, 'smooth': 0.2}
                mpc.Q_min = 200.0
            else:  # 白天高价：提高出力，充热同时多发电
                # 管网未满时允许 Q 超出需求充热
                charge_fraction = 0.2 * (1.0 - storage_ratio)
                effective_forecast = heat_forecast * (1.0 + charge_fraction)
                weights = {'fuel': 0.1, 'demand': 0.8, 'comfort': 0.4, 'smooth': 0.1}
                mpc.Q_min = 300.0

            control = mpc.control_step(x_current, effective_forecast, temp_forecast,
                                       weights=weights, price_forecast=price_forecast)

            Q_k = control['Q']
            Q_history.append(Q_k)
            T_supply_history.append(control['T_supply'])
            flow_history.append(control['flow'])

            # 更新蓄热状态
            delta_E = Q_k - heat_demand[k]
            E_stored = np.clip(E_stored + delta_E, 0.0, E_max)

            x_current[0] = control['T_supply']
            x_current[1] = x_current[1] * 0.9 + (x_current[0] - 20) * 0.1

        Q_arr = np.array(Q_history)
        net_revenue, power_revenue, fuel_cost = self._calc_revenue(Q_arr, electricity_price)

        return {
            'T_supply': np.array(T_supply_history[1:]),
            'Q': Q_arr,
            'flow': np.array(flow_history),
            'power_output': self.alpha * Q_arr,
            'fuel_cost': np.sum(fuel_cost),
            'power_revenue': np.sum(power_revenue),
            'net_revenue': np.sum(net_revenue),
            'total_cost': np.sum(fuel_cost) - np.sum(power_revenue),
            'storage': np.cumsum(Q_arr - heat_demand),
        }

    def run_simulation(self):
        """运行仿真"""
        print(f"\n{'='*60}")
        print(f"{self.scenario_name}")
        print(f"{'='*60}")
        print("\n背景：背压机组热电耦合约束 P_e = α × Q_h（α=0.35）")
        print("优化目标：把供热高峰移到电价高时段，提升发电收益")

        print("\n[1/4] 生成场景数据...")
        outdoor_temp, heat_demand, electricity_price = self.generate_scenario_data()
        print(f"✓ 负荷范围: {heat_demand.min():.1f} ~ {heat_demand.max():.1f} MW")
        print(f"✓ 电价范围: {electricity_price.min():.2f} ~ {electricity_price.max():.2f} 元/kWh")

        print("\n[2/4] 运行基准控制策略（按需供热）...")
        baseline = self.baseline_control(heat_demand, electricity_price)
        print(f"✓ 燃料成本: {baseline['fuel_cost']:.0f} 元")
        print(f"✓ 发电收益: {baseline['power_revenue']:.0f} 元")
        print(f"✓ 净成本:   {baseline['total_cost']:.0f} 元")

        print("\n[3/4] 运行MPC控制策略（时段优化）...")
        mpc_r = self.mpc_control(heat_demand, outdoor_temp, electricity_price)
        print(f"✓ 燃料成本: {mpc_r['fuel_cost']:.0f} 元")
        print(f"✓ 发电收益: {mpc_r['power_revenue']:.0f} 元")
        print(f"✓ 净成本:   {mpc_r['total_cost']:.0f} 元")

        saving = (baseline['total_cost'] - mpc_r['total_cost']) / abs(baseline['total_cost']) * 100
        revenue_gain = mpc_r['power_revenue'] - baseline['power_revenue']

        print(f"\n[4/4] MPC控制效果:")
        print(f"✓ 净成本节约: {saving:.2f}%")
        print(f"✓ 发电收益增加: {revenue_gain:.0f} 元")

        self.visualize_results(outdoor_temp, heat_demand, electricity_price, baseline, mpc_r)

        return {
            'outdoor_temp': outdoor_temp,
            'heat_demand': heat_demand,
            'electricity_price': electricity_price,
            'baseline': baseline,
            'mpc': mpc_r,
            'cost_saving': saving,
            'revenue_gain': revenue_gain,
        }

    def visualize_results(self, outdoor_temp, heat_demand, electricity_price, baseline, mpc_r):
        hours = np.arange(len(outdoor_temp))
        fig, axes = plt.subplots(4, 1, figsize=(14, 12))

        # 子图1: 热负荷和电价
        ax1 = axes[0]
        ax1_twin = ax1.twinx()
        ax1.plot(hours, heat_demand, 'b-', linewidth=2, label='热负荷需求')
        ax1_twin.bar(hours, electricity_price, alpha=0.3, color='orange', label='电价')
        ax1.set_ylabel('热负荷 (MW)', color='b')
        ax1_twin.set_ylabel('电价 (元/kWh)', color='orange')
        ax1.set_title(f'{self.scenario_name} - 场景条件')
        ax1.legend(loc='upper left'); ax1_twin.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)

        # 子图2: 热功率和发电功率对比
        axes[1].plot(hours, baseline['Q'], 'b--', linewidth=2, label='基准-热功率')
        axes[1].plot(hours, mpc_r['Q'], 'r-', linewidth=2, label='MPC-热功率')
        axes[1].plot(hours, mpc_r['power_output'], 'g-', linewidth=1.5,
                    label=f'MPC-发电功率 (×{self.alpha})')
        axes[1].set_ylabel('功率 (MW)')
        axes[1].set_title('热功率与发电功率（MPC把高出力移到白天高价时段）')
        axes[1].legend(); axes[1].grid(True, alpha=0.3)

        # 子图3: 供水温度
        axes[2].plot(hours, baseline['T_supply'], 'b--', linewidth=2, label='基准')
        axes[2].plot(hours, mpc_r['T_supply'], 'r-', linewidth=2, label='MPC')
        axes[2].set_ylabel('供水温度 (°C)')
        axes[2].set_title('供水温度调节')
        axes[2].legend(); axes[2].grid(True, alpha=0.3)

        # 子图4: 累计净成本对比
        baseline_cumcost = np.cumsum(
            baseline['Q'] / (0.85 * 29.3) * self.coal_price -
            self.alpha * baseline['Q'] * electricity_price * 1000
        )
        mpc_cumcost = np.cumsum(
            mpc_r['Q'] / (0.85 * 29.3) * self.coal_price -
            self.alpha * mpc_r['Q'] * electricity_price * 1000
        )
        axes[3].plot(hours, baseline_cumcost, 'b--', linewidth=2, label='基准')
        axes[3].plot(hours, mpc_cumcost, 'r-', linewidth=2, label='MPC')
        axes[3].fill_between(hours, baseline_cumcost, mpc_cumcost,
                            alpha=0.3, color='green', label='MPC节约')
        axes[3].set_xlabel('时间 (小时)')
        axes[3].set_ylabel('累计净成本 (元)')
        axes[3].set_title('累计净成本对比（燃料成本 - 发电收益）')
        axes[3].legend(); axes[3].grid(True, alpha=0.3)

        plt.tight_layout()
        os.makedirs('../results', exist_ok=True)
        plt.savefig('../results/scenario2_night_valley.png', dpi=150)
        print(f"\n✓ 结果已保存到 results/scenario2_night_valley.png")


if __name__ == '__main__':
    scenario = NightValleyScenario()
    results = scenario.run_simulation()
