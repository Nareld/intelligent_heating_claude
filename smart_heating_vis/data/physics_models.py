"""
物理模型模块：背压机组热电耦合、管网传热水力、换热站模型
严格遵守工程约束：
- 背压机组热电强耦合，不可独立调节电/热功率
- 管网具有热惯性与时间延迟
- 换热站一/二次侧耦合换热
"""
import numpy as np


class BackPressureTurbine:
    """
    背压式汽轮机组热电耦合模型
    核心：P_e 与 Q_h 固定比例，不可独立调节
    """
    def __init__(self):
        self.rated_electric_power = 100.0   # MW（2×50MW）
        self.rated_heat_power     = 600.0   # MW（最大供热能力）
        self.rated_steam_flow     = 320.0   # t/h

        self.exhaust_pressure_min = 0.15    # MPa
        self.exhaust_pressure_max = 0.45    # MPa

        self.eta_boiler    = 0.88
        self.eta_turbine   = 0.82
        self.eta_generator = 0.97

        # 热电比 ≈ 1:6（背压机组典型值）
        self.power_heat_ratio = self.rated_electric_power / self.rated_heat_power

        self.Q_min = 300.0   # MW
        self.Q_max = 600.0   # MW

    def electric_power(self, Q_heat):
        """由供热量（唯一独立变量）计算电功率"""
        return self.power_heat_ratio * np.asarray(Q_heat)

    def steam_flow(self, Q_heat):
        """蒸汽流量 (t/h)"""
        return self.rated_steam_flow * np.asarray(Q_heat) / self.rated_heat_power

    def coal_consumption_rate(self, Q_heat):
        """标煤消耗率 (t/h)，煤炭热值 29.3 MJ/kg"""
        Q = np.asarray(Q_heat)
        P_e = self.electric_power(Q)
        total_output = Q + P_e
        Q_input = total_output / (self.eta_boiler * 0.90)
        return Q_input / 8.139   # MW / (MWh/t) = t/h

    def exhaust_pressure(self, Q_heat):
        """排汽压力随负荷变化"""
        ratio = np.asarray(Q_heat) / self.rated_heat_power
        return (self.exhaust_pressure_min +
                (self.exhaust_pressure_max - self.exhaust_pressure_min) * ratio)

    def exhaust_temp(self, Q_heat):
        """排汽饱和温度 (°C)"""
        p = self.exhaust_pressure(Q_heat)
        return 100 * (p / 0.1013) ** 0.25 + 20

    def overall_efficiency(self, Q_heat):
        """综合能源利用率"""
        Q = np.asarray(Q_heat)
        P_e = self.electric_power(Q)
        coal = self.coal_consumption_rate(Q)
        Q_input = coal * 8.139
        return (Q + P_e) / Q_input

    def efficiency_vs_load(self, n=50):
        Q_range = np.linspace(self.Q_min, self.Q_max, n)
        return Q_range, self.overall_efficiency(Q_range)


class HeatNetwork:
    """
    一次侧供热管网：水力压降 + 热力温降 + 热惯性延迟
    """
    def __init__(self):
        self.pipe_length   = 80_000   # m（主干管网 80 km）
        self.pipe_diameter = 0.8      # m
        self.roughness     = 0.05e-3  # m
        self.insulation_k  = 0.04     # W/(m·K)
        self.insulation_t  = 0.10     # m

        self.rho = 975.0              # kg/m³
        self.cp  = 4190.0             # J/(kg·K)
        self.mu  = 0.38e-3            # Pa·s

        r_inner = self.pipe_diameter / 2
        r_outer = r_inner + self.insulation_t
        self.U_lin = 2 * np.pi * self.insulation_k / np.log(r_outer / r_inner)

        vol = np.pi * r_inner**2 * self.pipe_length
        self.thermal_capacity = self.rho * self.cp * vol / 3.6e9  # MWh/°C

        self.transit_time = 2.5   # h

    def pressure_drop(self, flow_m3h):
        """Darcy-Weisbach 压降 (Pa)"""
        flow_m3h = np.asarray(flow_m3h, dtype=float)
        v = flow_m3h / 3600 / (np.pi * (self.pipe_diameter / 2) ** 2)
        Re = self.rho * v * self.pipe_diameter / self.mu
        Re = np.where(Re < 1, 1, Re)
        f = np.where(Re < 2300,
                     64 / Re,
                     0.25 / (np.log10(self.roughness / (3.7 * self.pipe_diameter)
                                       + 5.74 / Re**0.9))**2)
        return f * (self.pipe_length / self.pipe_diameter) * self.rho * v**2 / 2

    def pump_power(self, flow_m3h, pump_efficiency=0.75):
        """循环泵功率 (kW)"""
        dP = self.pressure_drop(flow_m3h)
        flow_m3s = np.asarray(flow_m3h) / 3600
        return dP * flow_m3s / pump_efficiency / 1000

    def temp_drop(self, T_supply, T_outdoor, flow_m3h):
        """供水沿程温降 (°C)"""
        flow_m3h = np.asarray(flow_m3h, dtype=float)
        mass_flow = self.rho * flow_m3h / 3600
        mass_flow = np.where(mass_flow < 1, 1, mass_flow)
        NTU = self.U_lin * self.pipe_length / (mass_flow * self.cp)
        T_out = T_outdoor + (T_supply - T_outdoor) * np.exp(-NTU)
        return T_supply - T_out

    def heat_loss_mw(self, T_supply, T_outdoor, flow_m3h):
        """管网总热损失 (MW)"""
        dT = self.temp_drop(T_supply, T_outdoor, flow_m3h)
        mass_flow = self.rho * np.asarray(flow_m3h) / 3600
        return mass_flow * self.cp * dT / 1e6

    def dynamic_temp(self, T_current, T_target, dt_h=1.0):
        """管网热惯性：一阶惯性响应"""
        alpha = 1 - np.exp(-dt_h / self.transit_time)
        return T_current + alpha * (T_target - T_current)

    def simulate_transport(self, T_supply_seq, T_outdoor_seq, flow_seq):
        """模拟管网动态传输（含时间延迟），返回用户侧接收温度"""
        n = len(T_supply_seq)
        delay = int(round(self.transit_time))
        T_delivered = np.zeros(n)
        for i in range(n):
            src = max(0, i - delay)
            drop = self.temp_drop(T_supply_seq[src], T_outdoor_seq[i], flow_seq[i])
            T_delivered[i] = max(T_supply_seq[src] - drop, T_outdoor_seq[i] + 5)
        return T_delivered


class HeatExchangeStation:
    """换热站：一次侧（供热管网）→ 二次侧（用户）换热，LMTD 方法"""
    def __init__(self, heat_area=800.0, U=3000.0):
        self.area = heat_area
        self.U    = U
        self.cp   = 4190.0

        self.T2_supply_min = 45.0
        self.T2_supply_max = 65.0
        self.T2_return     = 40.0

        self.building_tau = 12.0   # h
        self.T_indoor_set = 20.0   # °C

    def secondary_supply_temp(self, T1_supply, flow1_m3h, heat_demand_mw):
        """由一次侧参数和热需求，计算二次侧供水温度"""
        mass1 = 975.0 * np.asarray(flow1_m3h) / 3600
        mass1 = np.where(mass1 < 1, 1, mass1)
        Q_max = mass1 * self.cp * (T1_supply - self.T2_return) / 1e6
        Q_actual = np.minimum(heat_demand_mw, Q_max)
        T2_sup = self.T2_return + Q_actual * 1e6 / (mass1 * self.cp)
        return np.clip(T2_sup, self.T2_supply_min, self.T2_supply_max)

    def indoor_temp_response(self, T_indoor_now, T2_supply, T_outdoor, dt_h=1.0):
        """建筑室内温度动态响应（一阶惯性）"""
        T2_nominal = (self.T2_supply_min + self.T2_supply_max) / 2
        gain = 0.15
        T_steady = self.T_indoor_set + gain * (T2_supply - T2_nominal)
        T_steady += 0.05 * (T_outdoor - (-5))
        T_steady = np.clip(T_steady, 16.0, 25.0)
        alpha = 1 - np.exp(-dt_h / self.building_tau)
        return T_indoor_now + alpha * (T_steady - T_indoor_now)


class HeatingDataGenerator:
    """模拟供暖季运行数据生成器（扩展自 verification_project）"""
    def __init__(self, days=180, seed=42):
        self.days = days
        np.random.seed(seed)

    def outdoor_temp(self):
        h = self.days * 24
        t = np.arange(h)
        base  = -5 + 10 * np.sin(2 * np.pi * t / h - np.pi / 2)
        daily = 5  * np.sin(2 * np.pi * t / 24)
        noise = np.random.normal(0, 1.5, h)
        return base + daily + noise

    def heat_load(self, T_outdoor):
        h = len(T_outdoor)
        t = np.arange(h)
        hod  = t % 24
        base = 425 - 8 * T_outdoor
        peak = (30 * np.exp(-((hod - 7)**2) / 8) +
                40 * np.exp(-((hod - 20)**2) / 8))
        wknd = np.where((t // 24) % 7 >= 5, -20, 0)
        noise = np.random.normal(0, 10, h)
        return np.clip(base + peak + wknd + noise, 300, 570)

    def electricity_price(self):
        """分时电价 (元/kWh)：峰谷平三段"""
        h = self.days * 24
        t = np.arange(h)
        hod = t % 24
        price = np.where((hod >= 8) & (hod < 12), 1.2,
                np.where((hod >= 18) & (hod < 22), 1.2,
                np.where((hod >= 0)  & (hod < 6),  0.4, 0.8)))
        return price

    def generate(self):
        """生成完整数据集"""
        T_out  = self.outdoor_temp()
        Q_load = self.heat_load(T_out)
        price  = self.electricity_price()
        return T_out, Q_load, price
