"""
场景1：极寒天气应对
问题：突发极寒天气，热负荷激增
MPC策略：提前预测，逐步提升供水温度，利用管网蓄热
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from mpc.mpc_controller import MPCController


class ExtremeColdScenario:
    """极寒天气场景"""

    def __init__(self):
        self.scenario_name = "场景1：极寒天气应对"
        self.duration = 48  # 仿真时长（小时）

    def generate_scenario_data(self):
        """生成极寒天气场景数据"""
        hours = self.duration
        t = np.arange(hours)

        # 室外温度：突然降温
        outdoor_temp = np.zeros(hours)
        outdoor_temp[:12] = -5 + 2 * np.sin(2 * np.pi * t[:12] / 24)  # 正常温度
        outdoor_temp[12:24] = -5 - (t[12:24] - 12) * 1.5  # 快速降温
        outdoor_temp[24:] = -23 + 2 * np.sin(2 * np.pi * (t[24:] - 24) / 24)  # 极寒稳定

        # 热负荷：随温度变化
        base_load = 425
        temp_coef = -8
        heat_demand = base_load + temp_coef * outdoor_temp

        # 添加早晚高峰
        hour_of_day = t % 24
        peak_factor = 30 * np.exp(-((hour_of_day - 7)**2) / 8) + \
                     40 * np.exp(-((hour_of_day - 20)**2) / 8)
        heat_demand += peak_factor

        heat_demand = np.clip(heat_demand, 300, 600)

        return outdoor_temp, heat_demand

    def baseline_control(self, heat_demand, outdoor_temp):
        """基准控制策略：固定参数，人工调节"""
        results = {
            'T_supply': np.full(len(heat_demand), 80.0),
            'Q': heat_demand.copy(),
            'flow': np.ones(len(heat_demand)),
        }
        results['fuel_consumption'] = self._calculate_fuel(results['Q'])
        results['comfort_violation'] = self._calculate_comfort_violation(
            results['T_supply'], outdoor_temp
        )
        return results

    def mpc_control(self, heat_demand, outdoor_temp):
        """MPC控制策略"""
        # 初始化MPC控制器
        mpc = MPCController(prediction_horizon=12, control_horizon=6)

        # 初始状态
        x_current = np.array([75.0, 55.0])  # [供水温度, 回水温度]

        # 存储结果
        T_supply_history = [x_current[0]]
        Q_history = []
        flow_history = []

        # 滚动优化
        for k in range(len(heat_demand)):
            # 获取预测信息
            forecast_horizon = min(mpc.N, len(heat_demand) - k)
            heat_forecast = heat_demand[k:k+forecast_horizon]
            temp_forecast = outdoor_temp[k:k+forecast_horizon]

            # 补齐预测时域
            if len(heat_forecast) < mpc.N:
                heat_forecast = np.pad(heat_forecast,
                                      (0, mpc.N - len(heat_forecast)),
                                      mode='edge')
                temp_forecast = np.pad(temp_forecast,
                                      (0, mpc.N - len(temp_forecast)),
                                      mode='edge')

            # MPC控制步
            control = mpc.control_step(
                x_current,
                heat_forecast,
                temp_forecast,
                weights={'fuel': 0.4, 'comfort': 0.5, 'smooth': 0.1}
            )

            # 执行控制动作
            Q_history.append(control['Q'])
            T_supply_history.append(control['T_supply'])
            flow_history.append(control['flow'])

            # 更新状态（简化的状态转移）
            x_current[0] = control['T_supply']
            x_current[1] = x_current[1] * 0.9 + (x_current[0] - 20) * 0.1

        results = {
            'T_supply': np.array(T_supply_history[1:]),
            'Q': np.array(Q_history),
            'flow': np.array(flow_history),
        }

        # 计算性能指标
        results['fuel_consumption'] = self._calculate_fuel(results['Q'])
        results['comfort_violation'] = self._calculate_comfort_violation(
            results['T_supply'], outdoor_temp
        )

        return results

    def _calculate_fuel(self, Q):
        """计算燃料消耗"""
        # 简化模型：燃料消耗与热功率成正比
        efficiency = 0.85
        coal_heat_value = 29.3  # MJ/kg
        return np.sum(Q) / (efficiency * coal_heat_value)

    def _calculate_comfort_violation(self, T_supply, outdoor_temp):
        """计算舒适度违反：与控制器内部使用同一套 T_ideal 公式"""
        T_ideal = np.clip(75 - 0.5 * outdoor_temp, 65, 85)
        violation = np.sum(np.abs(T_supply - T_ideal))
        return violation

    def run_simulation(self):
        """运行仿真"""
        print(f"\n{'='*60}")
        print(f"{self.scenario_name}")
        print(f"{'='*60}")

        # 生成场景数据
        print("\n[1/4] 生成场景数据...")
        outdoor_temp, heat_demand = self.generate_scenario_data()
        print(f"✓ 温度范围: {outdoor_temp.min():.1f}°C ~ {outdoor_temp.max():.1f}°C")
        print(f"✓ 负荷范围: {heat_demand.min():.1f} ~ {heat_demand.max():.1f} MW")

        # 基准控制
        print("\n[2/4] 运行基准控制策略...")
        baseline_results = self.baseline_control(heat_demand, outdoor_temp)
        print(f"✓ 燃料消耗: {baseline_results['fuel_consumption']:.2f} 吨标煤")
        print(f"✓ 舒适度违反: {baseline_results['comfort_violation']:.2f}")

        # MPC控制
        print("\n[3/4] 运行MPC控制策略...")
        mpc_results = self.mpc_control(heat_demand, outdoor_temp)
        print(f"✓ 燃料消耗: {mpc_results['fuel_consumption']:.2f} 吨标煤")
        print(f"✓ 舒适度违反: {mpc_results['comfort_violation']:.2f}")

        # 计算改善
        fuel_saving = (baseline_results['fuel_consumption'] -
                      mpc_results['fuel_consumption']) / \
                      baseline_results['fuel_consumption'] * 100
        comfort_improvement = (baseline_results['comfort_violation'] -
                              mpc_results['comfort_violation']) / \
                              baseline_results['comfort_violation'] * 100

        print("\n[4/4] MPC控制效果:")
        print(f"✓ 节省燃料: {fuel_saving:.2f}%")
        print(f"✓ 舒适度改善: {comfort_improvement:.2f}%")

        # 可视化
        self.visualize_results(outdoor_temp, heat_demand,
                              baseline_results, mpc_results)

        return {
            'outdoor_temp': outdoor_temp,
            'heat_demand': heat_demand,
            'baseline': baseline_results,
            'mpc': mpc_results,
            'fuel_saving': fuel_saving,
            'comfort_improvement': comfort_improvement
        }

    def visualize_results(self, outdoor_temp, heat_demand,
                         baseline_results, mpc_results):
        """可视化结果"""
        hours = np.arange(len(outdoor_temp))

        fig, axes = plt.subplots(4, 1, figsize=(14, 12))

        # 子图1: 室外温度和热负荷
        ax1 = axes[0]
        ax1_twin = ax1.twinx()
        ax1.plot(hours, outdoor_temp, 'b-', linewidth=2, label='室外温度')
        ax1_twin.plot(hours, heat_demand, 'r-', linewidth=2, label='热负荷')
        ax1.axvline(x=12, color='gray', linestyle='--', alpha=0.5, label='降温开始')
        ax1.set_xlabel('时间 (小时)')
        ax1.set_ylabel('室外温度 (°C)', color='b')
        ax1_twin.set_ylabel('热负荷 (MW)', color='r')
        ax1.set_title(f'{self.scenario_name} - 场景条件')
        ax1.legend(loc='upper left')
        ax1_twin.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)

        # 子图2: 供水温度对比
        axes[1].plot(hours, baseline_results['T_supply'], 'b-',
                    linewidth=2, label='基准控制')
        axes[1].plot(hours, mpc_results['T_supply'], 'r-',
                    linewidth=2, label='MPC控制')
        axes[1].axvline(x=12, color='gray', linestyle='--', alpha=0.5)
        axes[1].set_xlabel('时间 (小时)')
        axes[1].set_ylabel('供水温度 (°C)')
        axes[1].set_title('供水温度调节策略对比')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # 子图3: 热功率对比
        axes[2].plot(hours, baseline_results['Q'], 'b-',
                    linewidth=2, label='基准控制')
        axes[2].plot(hours, mpc_results['Q'], 'r-',
                    linewidth=2, label='MPC控制')
        axes[2].axvline(x=12, color='gray', linestyle='--', alpha=0.5)
        axes[2].set_xlabel('时间 (小时)')
        axes[2].set_ylabel('热功率 (MW)')
        axes[2].set_title('热功率调节对比')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        # 子图4: 累计燃料消耗
        baseline_cumulative = np.cumsum(baseline_results['Q']) / 29.3 / 0.85
        mpc_cumulative = np.cumsum(mpc_results['Q']) / 29.3 / 0.85
        axes[3].plot(hours, baseline_cumulative, 'b-',
                    linewidth=2, label='基准控制')
        axes[3].plot(hours, mpc_cumulative, 'r-',
                    linewidth=2, label='MPC控制')
        axes[3].fill_between(hours, baseline_cumulative, mpc_cumulative,
                            alpha=0.3, color='green', label='节约')
        axes[3].axvline(x=12, color='gray', linestyle='--', alpha=0.5)
        axes[3].set_xlabel('时间 (小时)')
        axes[3].set_ylabel('累计燃料消耗 (吨标煤)')
        axes[3].set_title('累计燃料消耗对比')
        axes[3].legend()
        axes[3].grid(True, alpha=0.3)

        plt.tight_layout()

        # 保存结果
        os.makedirs('../results', exist_ok=True)
        plt.savefig('../results/scenario1_extreme_cold.png', dpi=150)
        print("\n✓ 结果已保存到 results/scenario1_extreme_cold.png")


if __name__ == '__main__':
    scenario = ExtremeColdScenario()
    results = scenario.run_simulation()
