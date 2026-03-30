"""
MPC控制器实现（修复版）
核心修复：
1. Q 通过状态方程驱动 T_supply，两者物理耦合
2. 加入能量平衡约束（需求跟踪项），Q 必须响应热负荷
3. 在完整预测时域 N 步内累加目标函数
"""
import numpy as np
from scipy.optimize import minimize


class MPCController:
    """MPC控制器（含能量平衡约束）"""

    def __init__(self, prediction_horizon=12, control_horizon=6, dt=1.0):
        self.N = prediction_horizon
        self.M = control_horizon   # 控制时域（优化变量步数）
        self.dt = dt

        # 系统参数
        self.pipe_thermal_capacity = 50.0  # 管网蓄热容量 (MWh/°C)
        self.heat_loss_coef = 0.02         # 热损失系数

        # 约束参数
        self.T_supply_min = 65.0
        self.T_supply_max = 85.0
        self.Q_min = 300.0
        self.Q_max = 600.0
        self.dT_max = 3.0   # 每步最大温度变化率 (°C/h)

    def _simulate_states(self, Q_sequence, T0, heat_demand_forecast, outdoor_temp_forecast):
        """
        状态方程：用 Q 序列滚动预测 T_supply 轨迹

        dT_supply/dt = (Q - Q_demand - Q_loss) / C_pipe

        Args:
            Q_sequence: 热功率序列，长度 M（控制时域）
            T0: 当前供水温度
            heat_demand_forecast: 热负荷预测，长度 N
            outdoor_temp_forecast: 室外温度预测，长度 N

        Returns:
            T_traj: 供水温度轨迹，长度 N+1（含初始值）
        """
        T_traj = np.zeros(self.N + 1)
        T_traj[0] = T0

        for k in range(self.N):
            # 控制时域外的步骤，保持最后一个控制量
            Q_k = Q_sequence[k] if k < self.M else Q_sequence[-1]

            Q_demand = heat_demand_forecast[k]
            T_outdoor = outdoor_temp_forecast[k]

            # 管网热损失（与供回水温差和室外温度有关）
            Q_loss = self.heat_loss_coef * (T_traj[k] - T_outdoor)

            # 状态方程：能量平衡
            dT = (Q_k - Q_demand - Q_loss) / self.pipe_thermal_capacity

            T_next = T_traj[k] + dT * self.dt
            T_traj[k + 1] = np.clip(T_next, self.T_supply_min, self.T_supply_max)

        return T_traj

    def control_step(self, x_current, heat_demand_forecast, outdoor_temp_forecast,
                     weights=None, price_forecast=None):
        """
        执行一步MPC控制

        Args:
            x_current: 当前状态 [T_supply, T_return]
            heat_demand_forecast: 热负荷预测（长度 N）
            outdoor_temp_forecast: 室外温度预测（长度 N）
            weights: 目标函数权重字典
            price_forecast: 电价预测（长度 N），用于场景2蓄热优化
        """
        default_weights = {'fuel': 0.3, 'demand': 1.0, 'comfort': 0.5, 'smooth': 0.2}
        if weights is None:
            weights = default_weights
        else:
            weights = {**default_weights, **weights}

        # 默认电价为均一价（不影响优化方向）
        if price_forecast is None:
            price_forecast = np.ones(self.N)

        T0 = x_current[0]

        def objective(Q_flat):
            Q_seq = Q_flat

            T_traj = self._simulate_states(
                Q_seq, T0, heat_demand_forecast, outdoor_temp_forecast
            )

            cost = 0.0
            for k in range(self.N):
                Q_k = Q_seq[k] if k < self.M else Q_seq[-1]
                T_k = T_traj[k + 1]
                price_k = price_forecast[k] if k < len(price_forecast) else 1.0

                T_ideal_k = np.clip(75.0 - 0.5 * outdoor_temp_forecast[k],
                                    self.T_supply_min, self.T_supply_max)

                # 1. 供热不足惩罚（单向）：只惩罚 Q < demand，允许超出充热
                shortage = heat_demand_forecast[k] - Q_k
                demand_cost = max(0.0, shortage) ** 2

                # 2. 燃料成本：电价加权，高峰时段用热贵，低谷时段用热便宜
                #    这驱动 MPC 在低谷多充热、高峰少出力
                fuel_cost = Q_k ** 2 * price_k * 1e-4

                # 3. 舒适度：供水温度跟踪理想曲线
                comfort_cost = (T_k - T_ideal_k) ** 2

                # 4. 平滑性
                if k == 0:
                    smooth_cost = 0.0
                else:
                    Q_prev = Q_seq[k - 1] if k - 1 < self.M else Q_seq[-1]
                    smooth_cost = (Q_k - Q_prev) ** 2

                cost += (weights['demand']  * demand_cost +
                         weights['fuel']    * fuel_cost +
                         weights['comfort'] * comfort_cost +
                         weights['smooth']  * smooth_cost)

            return cost

        # 初始猜测：用热负荷预测值初始化 Q 序列
        Q0 = np.clip(heat_demand_forecast[:self.M], self.Q_min, self.Q_max)

        # 约束：每步 Q 的上下界
        bounds = [(self.Q_min, self.Q_max)] * self.M

        result = minimize(objective, Q0, bounds=bounds, method='L-BFGS-B',
                          options={'maxiter': 200, 'ftol': 1e-8})

        Q_opt = result.x if result.success else Q0

        # 用最优 Q 序列推算 T_supply 轨迹，取第一步
        T_traj = self._simulate_states(
            Q_opt, T0, heat_demand_forecast, outdoor_temp_forecast
        )

        # MPC 滚动原则：只返回第一步控制量
        return {
            'Q': Q_opt[0],
            'T_supply': T_traj[1],
            'flow': 1.0,
            'status': 'optimal' if result.success else 'fallback'
        }
