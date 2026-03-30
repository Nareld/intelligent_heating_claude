"""
MPC控制器（复用 scenario_validation 修复版）
核心修复保留：
1. Q 通过状态方程驱动 T_supply（物理耦合）
2. 供热不足单向惩罚（允许超出充热）
3. 电价加权燃料成本（驱动低谷充热、高峰少出力）
"""
import numpy as np
from scipy.optimize import minimize


class MPCController:
    def __init__(self, prediction_horizon=12, control_horizon=6, dt=1.0):
        self.N  = prediction_horizon
        self.M  = control_horizon
        self.dt = dt

        self.pipe_thermal_capacity = 50.0   # MWh/°C
        self.heat_loss_coef        = 0.02

        self.T_supply_min = 65.0
        self.T_supply_max = 85.0
        self.Q_min        = 300.0
        self.Q_max        = 600.0

    def _simulate_states(self, Q_seq, T0, demand_fc, outdoor_fc):
        T = np.zeros(self.N + 1)
        T[0] = T0
        for k in range(self.N):
            Q_k = Q_seq[k] if k < self.M else Q_seq[-1]
            Q_loss = self.heat_loss_coef * (T[k] - outdoor_fc[k])
            dT = (Q_k - demand_fc[k] - Q_loss) / self.pipe_thermal_capacity
            T[k + 1] = np.clip(T[k] + dT * self.dt, self.T_supply_min, self.T_supply_max)
        return T

    def control_step(self, x_current, demand_fc, outdoor_fc,
                     weights=None, price_fc=None):
        w = {'fuel': 0.3, 'demand': 1.0, 'comfort': 0.5, 'smooth': 0.2}
        if weights:
            w.update(weights)
        if price_fc is None:
            price_fc = np.ones(self.N)

        T0 = x_current[0]

        def objective(Q_flat):
            T_traj = self._simulate_states(Q_flat, T0, demand_fc, outdoor_fc)
            cost = 0.0
            for k in range(self.N):
                Q_k     = Q_flat[k] if k < self.M else Q_flat[-1]
                T_k     = T_traj[k + 1]
                price_k = price_fc[k] if k < len(price_fc) else 1.0
                T_ideal = np.clip(75.0 - 0.5 * outdoor_fc[k],
                                  self.T_supply_min, self.T_supply_max)

                shortage     = max(0.0, demand_fc[k] - Q_k)
                demand_cost  = shortage ** 2
                fuel_cost    = Q_k ** 2 * price_k * 1e-4
                comfort_cost = (T_k - T_ideal) ** 2
                smooth_cost  = 0.0 if k == 0 else (Q_k - (Q_flat[k-1] if k-1 < self.M else Q_flat[-1]))**2

                cost += (w['demand']  * demand_cost +
                         w['fuel']    * fuel_cost +
                         w['comfort'] * comfort_cost +
                         w['smooth']  * smooth_cost)
            return cost

        Q0     = np.clip(demand_fc[:self.M], self.Q_min, self.Q_max)
        bounds = [(self.Q_min, self.Q_max)] * self.M
        res    = minimize(objective, Q0, bounds=bounds, method='L-BFGS-B',
                          options={'maxiter': 200, 'ftol': 1e-8})
        Q_opt  = res.x if res.success else Q0
        T_traj = self._simulate_states(Q_opt, T0, demand_fc, outdoor_fc)

        return {
            'Q':        Q_opt[0],
            'T_supply': T_traj[1],
            'status':   'optimal' if res.success else 'fallback'
        }
