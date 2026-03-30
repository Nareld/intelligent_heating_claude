"""
场景3：用户侧不平衡
问题：部分用户过热，部分用户过冷
MPC策略：分区控制，精细化调节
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


class UserImbalanceScenario:
    """用户侧不平衡场景"""

    def __init__(self):
        self.scenario_name = "场景3：用户侧不平衡"
        self.duration = 24
        self.n_zones = 3  # 3个供热分区

    def generate_scenario_data(self):
        """生成用户侧不平衡场景数据"""
        hours = self.duration
        t = np.arange(hours)

        outdoor_temp = -10 + 3 * np.sin(2 * np.pi * t / 24)

        # 三个分区的热负荷（存在不平衡）
        base_loads = [400, 450, 380]  # 各分区基础负荷
        zone_demands = []

        for i, base in enumerate(base_loads):
            demand = base + (-8) * outdoor_temp
            hour_of_day = t % 24
            peak = 30 * np.exp(-((hour_of_day - 7)**2) / 8) + \
                  40 * np.exp(-((hour_of_day - 20)**2) / 8)
            demand += peak
            # 添加分区特性差异
            if i == 0:  # 老旧小区，保温差
                demand += 20
            elif i == 2:  # 新建小区，保温好
                demand -= 15
            zone_demands.append(np.clip(demand, 250, 550))

        zone_demands = np.array(zone_demands)

        # 用户室温（初始不平衡）
        zone_temps = np.array([
            np.full(hours, 16.0),  # 分区1：过冷
            np.full(hours, 22.0),  # 分区2：正常
            np.full(hours, 25.0),  # 分区3：过热
        ])

        return outdoor_temp, zone_demands, zone_temps

    def baseline_control(self, zone_demands, outdoor_temp):
        """基准控制：统一供水温度，不考虑分区差异"""
        results = {
            'T_supply': np.full((self.n_zones, len(zone_demands[0])), 75.0),
            'Q': zone_demands.copy(),
            'valve_opening': np.ones((self.n_zones, len(zone_demands[0]))),
        }

        # 舒适度：各分区统一75°C供水，偏离理想值的累计绝对误差
        T_ideal = np.clip(75 - 0.5 * outdoor_temp, 65, 85)
        comfort_violation = 0.0
        for zone in range(self.n_zones):
            comfort_violation += np.sum(np.abs(results['T_supply'][zone] - T_ideal))
        results['comfort_violation'] = comfort_violation
        results['fuel_consumption'] = np.sum(results['Q']) / 29.3 / 0.85

        return results

    def mpc_control(self, zone_demands, outdoor_temp, zone_temps):
        """MPC控制：分区控制，精细化调节"""
        mpc = MPCController(prediction_horizon=8, control_horizon=4)

        # 每个分区独立控制
        T_supply_history = [[] for _ in range(self.n_zones)]
        Q_history = [[] for _ in range(self.n_zones)]
        valve_history = [[] for _ in range(self.n_zones)]

        x_current = [np.array([75.0, 55.0]) for _ in range(self.n_zones)]

        for k in range(len(zone_demands[0])):
            for zone in range(self.n_zones):
                forecast_horizon = min(mpc.N, len(zone_demands[0]) - k)
                heat_forecast = zone_demands[zone, k:k+forecast_horizon]
                temp_forecast = outdoor_temp[k:k+forecast_horizon]

                if len(heat_forecast) < mpc.N:
                    heat_forecast = np.pad(heat_forecast, (0, mpc.N - len(heat_forecast)), mode='edge')
                    temp_forecast = np.pad(temp_forecast, (0, mpc.N - len(temp_forecast)), mode='edge')

                # 分区差异化控制：通过调整有效室外温度来改变控制器内的 T_ideal
                # T_ideal = 75 - 0.5 * T_outdoor
                # 过冷区：降低有效T_outdoor → T_ideal升高 → 控制器提高供水温度
                # 过热区：升高有效T_outdoor → T_ideal降低 → 控制器降低供水温度
                if zone == 0:  # 过冷，提高目标供水温度 +5°C
                    effective_temp = temp_forecast - 10.0
                    weights = {'fuel': 0.2, 'demand': 0.8, 'comfort': 0.8, 'smooth': 0.1}
                elif zone == 2:  # 过热，降低目标供水温度 -5°C
                    effective_temp = temp_forecast + 10.0
                    weights = {'fuel': 0.4, 'demand': 0.8, 'comfort': 0.8, 'smooth': 0.1}
                else:
                    effective_temp = temp_forecast
                    weights = {'fuel': 0.3, 'demand': 0.8, 'comfort': 0.6, 'smooth': 0.1}

                control = mpc.control_step(x_current[zone], heat_forecast, effective_temp, weights)

                Q_history[zone].append(control['Q'])
                T_supply_history[zone].append(control['T_supply'])
                valve_history[zone].append(control['flow'])

                x_current[zone][0] = control['T_supply']
                x_current[zone][1] = x_current[zone][1] * 0.9 + (x_current[zone][0] - 20) * 0.1

        results = {
            'T_supply': np.array([T_supply_history[z] for z in range(self.n_zones)]),
            'Q': np.array([Q_history[z] for z in range(self.n_zones)]),
            'valve_opening': np.array([valve_history[z] for z in range(self.n_zones)]),
        }

        # 用与基准相同的方式计算舒适度：各分区 T_supply 偏离理想值的累计绝对误差
        T_ideal = np.clip(75 - 0.5 * outdoor_temp, 65, 85)
        comfort_violation = 0.0
        for zone in range(self.n_zones):
            comfort_violation += np.sum(np.abs(results['T_supply'][zone] - T_ideal))
        results['comfort_violation'] = comfort_violation
        results['fuel_consumption'] = np.sum(results['Q']) / 29.3 / 0.85

        return results

    def run_simulation(self):
        """运行仿真"""
        print(f"\n{'='*60}")
        print(f"{self.scenario_name}")
        print(f"{'='*60}")

        print("\n[1/4] 生成场景数据...")
        outdoor_temp, zone_demands, zone_temps = self.generate_scenario_data()
        print(f"✓ 分区数量: {self.n_zones}")
        print(f"✓ 分区1负荷: {zone_demands[0].mean():.1f} MW (过冷)")
        print(f"✓ 分区2负荷: {zone_demands[1].mean():.1f} MW (正常)")
        print(f"✓ 分区3负荷: {zone_demands[2].mean():.1f} MW (过热)")

        print("\n[2/4] 运行基准控制策略（统一供水）...")
        baseline_results = self.baseline_control(zone_demands, outdoor_temp)
        print(f"✓ 舒适度违反: {baseline_results['comfort_violation']:.2f}")
        print(f"✓ 燃料消耗: {baseline_results['fuel_consumption']:.2f} 吨标煤")

        print("\n[3/4] 运行MPC控制策略（分区控制）...")
        mpc_results = self.mpc_control(zone_demands, outdoor_temp, zone_temps)
        print(f"✓ 舒适度违反: {mpc_results['comfort_violation']:.2f}")
        print(f"✓ 燃料消耗: {mpc_results['fuel_consumption']:.2f} 吨标煤")

        comfort_improvement = (baseline_results['comfort_violation'] -
                              mpc_results['comfort_violation']) / \
                             baseline_results['comfort_violation'] * 100

        print(f"\n[4/4] MPC控制效果:")
        print(f"✓ 舒适度改善: {comfort_improvement:.2f}%")

        self.visualize_results(outdoor_temp, zone_demands, baseline_results, mpc_results)

        return {
            'outdoor_temp': outdoor_temp,
            'zone_demands': zone_demands,
            'baseline': baseline_results,
            'mpc': mpc_results,
            'comfort_improvement': comfort_improvement
        }

    def visualize_results(self, outdoor_temp, zone_demands, baseline_results, mpc_results):
        """可视化结果"""
        hours = np.arange(len(outdoor_temp))

        fig, axes = plt.subplots(3, 1, figsize=(14, 10))

        # 子图1: 各分区热负荷
        for zone in range(self.n_zones):
            axes[0].plot(hours, zone_demands[zone], linewidth=2,
                        label=f'分区{zone+1}')
        axes[0].set_xlabel('时间 (小时)')
        axes[0].set_ylabel('热负荷 (MW)')
        axes[0].set_title(f'{self.scenario_name} - 各分区热负荷')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 子图2: 供水温度对比
        for zone in range(self.n_zones):
            axes[1].plot(hours, baseline_results['T_supply'][zone],
                        linestyle='--', alpha=0.5, label=f'基准-分区{zone+1}')
            axes[1].plot(hours, mpc_results['T_supply'][zone],
                        linewidth=2, label=f'MPC-分区{zone+1}')
        axes[1].set_xlabel('时间 (小时)')
        axes[1].set_ylabel('供水温度 (°C)')
        axes[1].set_title('供水温度对比（MPC实现分区差异化控制）')
        axes[1].legend(ncol=2)
        axes[1].grid(True, alpha=0.3)

        # 子图3: 阀门开度对比
        for zone in range(self.n_zones):
            axes[2].plot(hours, mpc_results['valve_opening'][zone],
                        linewidth=2, label=f'分区{zone+1}')
        axes[2].set_xlabel('时间 (小时)')
        axes[2].set_ylabel('阀门开度')
        axes[2].set_title('MPC控制下的阀门开度调节')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        os.makedirs('../results', exist_ok=True)
        plt.savefig('../results/scenario3_user_imbalance.png', dpi=150)
        print(f"\n✓ 结果已保存到 results/scenario3_user_imbalance.png")


if __name__ == '__main__':
    scenario = UserImbalanceScenario()
    results = scenario.run_simulation()
