"""
场景4：设备故障应急
问题：锅炉或循环泵故障
MPC策略：快速切换备用设备，调整其他设备出力补偿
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


class EquipmentFaultScenario:
    """设备故障应急场景"""

    def __init__(self):
        self.scenario_name = "场景4：设备故障应急"
        self.duration = 24

    def generate_scenario_data(self):
        """生成设备故障场景数据"""
        hours = self.duration
        t = np.arange(hours)

        outdoor_temp = -12 + 3 * np.sin(2 * np.pi * t / 24)

        base_load = 425
        temp_coef = -8
        heat_demand = base_load + temp_coef * outdoor_temp

        hour_of_day = t % 24
        peak_factor = 30 * np.exp(-((hour_of_day - 7)**2) / 8) + \
                     40 * np.exp(-((hour_of_day - 20)**2) / 8)
        heat_demand += peak_factor
        heat_demand = np.clip(heat_demand, 300, 600)

        # 设备状态（0=故障，1=正常）
        boiler1_status = np.ones(hours)
        boiler2_status = np.ones(hours)

        # 锅炉1在第8小时发生故障，第12小时修复
        boiler1_status[8:12] = 0

        return outdoor_temp, heat_demand, boiler1_status, boiler2_status

    def baseline_control(self, heat_demand, boiler1_status, boiler2_status):
        """基准控制：故障后人工调节，响应较慢"""
        results = {
            'T_supply': np.full(len(heat_demand), 75.0),
            'Q_boiler1': np.zeros(len(heat_demand)),
            'Q_boiler2': np.zeros(len(heat_demand)),
            'Q_total': np.zeros(len(heat_demand)),
        }

        for i in range(len(heat_demand)):
            if boiler1_status[i] == 1 and boiler2_status[i] == 1:
                # 两台锅炉正常，均分负荷
                results['Q_boiler1'][i] = heat_demand[i] * 0.5
                results['Q_boiler2'][i] = heat_demand[i] * 0.5
            elif boiler1_status[i] == 0:
                # 锅炉1故障，锅炉2承担全部负荷
                # 但人工调节有延迟（2小时）
                if i >= 10:  # 故障后2小时才调整到位
                    results['Q_boiler2'][i] = min(heat_demand[i], 500)  # 单台最大出力
                else:
                    results['Q_boiler2'][i] = heat_demand[i] * 0.5  # 延迟调整

            results['Q_total'][i] = results['Q_boiler1'][i] + results['Q_boiler2'][i]

        # 计算供热不足
        heat_shortage = np.sum(np.maximum(0, heat_demand - results['Q_total']))
        results['heat_shortage'] = heat_shortage
        results['fuel_consumption'] = np.sum(results['Q_total']) / 29.3 / 0.85

        return results

    def mpc_control(self, heat_demand, outdoor_temp, boiler1_status, boiler2_status):
        """MPC控制：快速响应故障，优化调度"""
        mpc = MPCController(prediction_horizon=8, control_horizon=4)
        x_current = np.array([75.0, 55.0])

        T_supply_history = [x_current[0]]
        Q_boiler1_history = []
        Q_boiler2_history = []
        Q_total_history = []

        for k in range(len(heat_demand)):
            forecast_horizon = min(mpc.N, len(heat_demand) - k)
            heat_forecast = heat_demand[k:k+forecast_horizon]
            temp_forecast = outdoor_temp[k:k+forecast_horizon]
            status1_forecast = boiler1_status[k:k+forecast_horizon]
            status2_forecast = boiler2_status[k:k+forecast_horizon]

            if len(heat_forecast) < mpc.N:
                heat_forecast = np.pad(heat_forecast, (0, mpc.N - len(heat_forecast)), mode='edge')
                temp_forecast = np.pad(temp_forecast, (0, mpc.N - len(temp_forecast)), mode='edge')
                status1_forecast = np.pad(status1_forecast, (0, mpc.N - len(status1_forecast)), mode='edge')
                status2_forecast = np.pad(status2_forecast, (0, mpc.N - len(status2_forecast)), mode='edge')

            # 根据设备状态调整控制策略
            if status1_forecast[0] == 0:  # 锅炉1故障
                # 立即调整锅炉2出力
                weights = {'fuel': 0.3, 'comfort': 0.6, 'smooth': 0.1}
                # 提前预测，增加供水温度利用管网蓄热
                heat_forecast[0] = min(heat_forecast[0], 500)  # 单台最大出力
            else:
                weights = {'fuel': 0.4, 'comfort': 0.5, 'smooth': 0.1}

            control = mpc.control_step(x_current, heat_forecast, temp_forecast, weights)

            # 分配负荷
            if status1_forecast[0] == 1 and status2_forecast[0] == 1:
                Q_boiler1 = control['Q'] * 0.5
                Q_boiler2 = control['Q'] * 0.5
            elif status1_forecast[0] == 0:
                Q_boiler1 = 0
                Q_boiler2 = min(control['Q'], 500)
            else:
                Q_boiler1 = min(control['Q'], 500)
                Q_boiler2 = 0

            Q_boiler1_history.append(Q_boiler1)
            Q_boiler2_history.append(Q_boiler2)
            Q_total_history.append(Q_boiler1 + Q_boiler2)
            T_supply_history.append(control['T_supply'])

            x_current[0] = control['T_supply']
            x_current[1] = x_current[1] * 0.9 + (x_current[0] - 20) * 0.1

        results = {
            'T_supply': np.array(T_supply_history[1:]),
            'Q_boiler1': np.array(Q_boiler1_history),
            'Q_boiler2': np.array(Q_boiler2_history),
            'Q_total': np.array(Q_total_history),
        }

        heat_shortage = np.sum(np.maximum(0, heat_demand - results['Q_total']))
        results['heat_shortage'] = heat_shortage
        results['fuel_consumption'] = np.sum(results['Q_total']) / 29.3 / 0.85

        return results

    def run_simulation(self):
        """运行仿真"""
        print(f"\n{'='*60}")
        print(f"{self.scenario_name}")
        print(f"{'='*60}")

        print("\n[1/4] 生成场景数据...")
        outdoor_temp, heat_demand, boiler1_status, boiler2_status = self.generate_scenario_data()
        fault_start = np.where(boiler1_status == 0)[0][0]
        fault_end = np.where(boiler1_status == 0)[0][-1]
        print(f"✓ 锅炉1故障时段: 第{fault_start}~{fault_end}小时")
        print(f"✓ 负荷范围: {heat_demand.min():.1f} ~ {heat_demand.max():.1f} MW")

        print("\n[2/4] 运行基准控制策略（人工调节，响应慢）...")
        baseline_results = self.baseline_control(heat_demand, boiler1_status, boiler2_status)
        print(f"✓ 供热不足: {baseline_results['heat_shortage']:.2f} MWh")
        print(f"✓ 燃料消耗: {baseline_results['fuel_consumption']:.2f} 吨标煤")

        print("\n[3/4] 运行MPC控制策略（自动调节，快速响应）...")
        mpc_results = self.mpc_control(heat_demand, outdoor_temp, boiler1_status, boiler2_status)
        print(f"✓ 供热不足: {mpc_results['heat_shortage']:.2f} MWh")
        print(f"✓ 燃料消耗: {mpc_results['fuel_consumption']:.2f} 吨标煤")

        shortage_reduction = (baseline_results['heat_shortage'] -
                             mpc_results['heat_shortage']) / \
                            baseline_results['heat_shortage'] * 100

        print(f"\n[4/4] MPC控制效果:")
        print(f"✓ 供热不足减少: {shortage_reduction:.2f}%")

        self.visualize_results(outdoor_temp, heat_demand, boiler1_status,
                              baseline_results, mpc_results)

        return {
            'outdoor_temp': outdoor_temp,
            'heat_demand': heat_demand,
            'boiler1_status': boiler1_status,
            'baseline': baseline_results,
            'mpc': mpc_results,
            'shortage_reduction': shortage_reduction
        }

    def visualize_results(self, outdoor_temp, heat_demand, boiler1_status,
                         baseline_results, mpc_results):
        """可视化结果"""
        hours = np.arange(len(outdoor_temp))

        fig, axes = plt.subplots(4, 1, figsize=(14, 12))

        # 子图1: 热负荷和设备状态
        axes[0].plot(hours, heat_demand, 'b-', linewidth=2, label='热负荷需求')
        axes[0].fill_between(hours, 0, heat_demand.max() * 1.1,
                            where=(boiler1_status == 0),
                            alpha=0.3, color='red', label='锅炉1故障')
        axes[0].set_xlabel('时间 (小时)')
        axes[0].set_ylabel('热负荷 (MW)')
        axes[0].set_title(f'{self.scenario_name} - 场景条件')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 子图2: 锅炉出力对比（基准控制）
        axes[1].plot(hours, baseline_results['Q_boiler1'], 'b-', linewidth=2, label='锅炉1')
        axes[1].plot(hours, baseline_results['Q_boiler2'], 'r-', linewidth=2, label='锅炉2')
        axes[1].plot(hours, baseline_results['Q_total'], 'g--', linewidth=2, label='总出力')
        axes[1].plot(hours, heat_demand, 'k:', linewidth=2, label='需求')
        axes[1].set_xlabel('时间 (小时)')
        axes[1].set_ylabel('热功率 (MW)')
        axes[1].set_title('基准控制 - 锅炉出力（响应慢，供热不足）')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # 子图3: 锅炉出力对比（MPC控制）
        axes[2].plot(hours, mpc_results['Q_boiler1'], 'b-', linewidth=2, label='锅炉1')
        axes[2].plot(hours, mpc_results['Q_boiler2'], 'r-', linewidth=2, label='锅炉2')
        axes[2].plot(hours, mpc_results['Q_total'], 'g--', linewidth=2, label='总出力')
        axes[2].plot(hours, heat_demand, 'k:', linewidth=2, label='需求')
        axes[2].set_xlabel('时间 (小时)')
        axes[2].set_ylabel('热功率 (MW)')
        axes[2].set_title('MPC控制 - 锅炉出力（快速响应，供热充足）')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        # 子图4: 供热不足对比
        baseline_shortage = np.maximum(0, heat_demand - baseline_results['Q_total'])
        mpc_shortage = np.maximum(0, heat_demand - mpc_results['Q_total'])
        axes[3].fill_between(hours, 0, baseline_shortage, alpha=0.5, color='red', label='基准控制')
        axes[3].fill_between(hours, 0, mpc_shortage, alpha=0.5, color='green', label='MPC控制')
        axes[3].set_xlabel('时间 (小时)')
        axes[3].set_ylabel('供热不足 (MW)')
        axes[3].set_title('供热不足对比（MPC显著减少供热不足）')
        axes[3].legend()
        axes[3].grid(True, alpha=0.3)

        plt.tight_layout()
        os.makedirs('../results', exist_ok=True)
        plt.savefig('../results/scenario4_equipment_fault.png', dpi=150)
        print(f"\n✓ 结果已保存到 results/scenario4_equipment_fault.png")


if __name__ == '__main__':
    scenario = EquipmentFaultScenario()
    results = scenario.run_simulation()
