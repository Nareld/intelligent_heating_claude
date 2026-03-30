"""
四个典型场景仿真模块
场景1：极寒天气应对
场景2：夜间低谷蓄热（热电耦合约束下的正确策略）
场景3：用户侧不平衡分区调节
场景4：设备故障应急响应
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from control.mpc_controller import MPCController


# ─────────────────────────────────────────────
# 场景1：极寒天气应对
# ─────────────────────────────────────────────
def scenario1_extreme_cold(hours=48):
    """
    极寒天气：室外温度骤降至 -20°C，热负荷激增至 550 MW
    MPC 提前预测，逐步提升供水温度，利用管网蓄热
    """
    np.random.seed(1)
    t = np.arange(hours)

    # 室外温度：前24h正常(-5°C)，后24h极寒(-20°C)
    T_outdoor = np.where(t < 24, -5 + 2*np.sin(2*np.pi*t/24),
                                 -20 + 3*np.sin(2*np.pi*t/24))

    # 热负荷：极寒时激增
    Q_demand = np.where(t < 24,
                        425 - 8*T_outdoor,
                        np.clip(425 - 8*T_outdoor + 30, 300, 570))
    Q_demand += np.random.normal(0, 8, hours)
    Q_demand = np.clip(Q_demand, 300, 570)

    mpc = MPCController(prediction_horizon=12, control_horizon=6)

    # 基准策略：固定供水温度 80°C，固定出力跟随负荷
    Q_baseline = np.clip(Q_demand * 1.0, 300, 570)
    T_baseline = np.full(hours, 80.0)

    # MPC策略
    Q_mpc = np.zeros(hours)
    T_mpc = np.zeros(hours)
    T_mpc[0] = 75.0

    for i in range(hours):
        fc_end = min(i + 12, hours)
        pad    = 12 - (fc_end - i)
        d_fc   = np.pad(Q_demand[i:fc_end], (0, pad), 'edge')
        o_fc   = np.pad(T_outdoor[i:fc_end], (0, pad), 'edge')
        res    = mpc.control_step([T_mpc[i], T_mpc[i]-10], d_fc, o_fc)
        Q_mpc[i] = res['Q']
        if i + 1 < hours:
            T_mpc[i+1] = res['T_supply']

    # 室温估算（简化一阶惯性）
    T_indoor_base = np.zeros(hours)
    T_indoor_mpc  = np.zeros(hours)
    T_indoor_base[0] = T_indoor_mpc[0] = 20.0
    for i in range(1, hours):
        T_ideal_base = 20 + 0.1*(T_baseline[i] - 75) + 0.05*(T_outdoor[i]+5)
        T_ideal_mpc  = 20 + 0.1*(T_mpc[i] - 75)     + 0.05*(T_outdoor[i]+5)
        T_indoor_base[i] = T_indoor_base[i-1] + 0.08*(T_ideal_base - T_indoor_base[i-1])
        T_indoor_mpc[i]  = T_indoor_mpc[i-1]  + 0.08*(T_ideal_mpc  - T_indoor_mpc[i-1])

    return {
        'hours': t, 'T_outdoor': T_outdoor,
        'Q_demand': Q_demand,
        'Q_baseline': Q_baseline, 'T_baseline': T_baseline,
        'Q_mpc': Q_mpc, 'T_mpc': T_mpc,
        'T_indoor_base': np.clip(T_indoor_base, 14, 24),
        'T_indoor_mpc':  np.clip(T_indoor_mpc,  14, 24),
    }


# ─────────────────────────────────────────────
# 场景2：夜间低谷蓄热（热电耦合约束）
# ─────────────────────────────────────────────
def scenario2_night_valley(hours=48):
    """
    夜间低谷：热负荷下降，热电耦合约束下机组出力同步下降
    正确策略：夜间适当提高供水温度向管网"充热"，白天释放蓄热
    注意：低谷电价时段不应增加出力（热电耦合，增热=增电，夜间不经济）
    """
    np.random.seed(2)
    t   = np.arange(hours)
    hod = t % 24

    T_outdoor = -8 + 4*np.sin(2*np.pi*t/24) + np.random.normal(0, 1, hours)

    # 典型日负荷曲线（夜间低谷，早晚高峰）
    Q_demand = (425 - 8*T_outdoor
                + 35*np.exp(-((hod-7)**2)/8)
                + 45*np.exp(-((hod-20)**2)/8)
                + np.random.normal(0, 8, hours))
    Q_demand = np.clip(Q_demand, 300, 570)

    # 分时电价
    price = np.where((hod >= 8) & (hod < 12), 1.2,
            np.where((hod >= 18) & (hod < 22), 1.2,
            np.where(hod < 6, 0.4, 0.8)))

    mpc = MPCController(prediction_horizon=12, control_horizon=6)

    # 基准：不考虑蓄热，直接跟随负荷
    Q_baseline = Q_demand.copy()
    T_baseline = np.clip(75 - 0.5*T_outdoor, 65, 85)

    # MPC（含电价权重，驱动低谷充热）
    Q_mpc = np.zeros(hours)
    T_mpc = np.zeros(hours)
    T_mpc[0] = 75.0

    for i in range(hours):
        fc_end = min(i + 12, hours)
        pad    = 12 - (fc_end - i)
        d_fc   = np.pad(Q_demand[i:fc_end], (0, pad), 'edge')
        o_fc   = np.pad(T_outdoor[i:fc_end], (0, pad), 'edge')
        p_fc   = np.pad(price[i:fc_end], (0, pad), 'edge')
        res    = mpc.control_step([T_mpc[i], T_mpc[i]-10], d_fc, o_fc,
                                  weights={'fuel': 0.5, 'demand': 1.0,
                                           'comfort': 0.4, 'smooth': 0.15},
                                  price_fc=p_fc)
        Q_mpc[i] = res['Q']
        if i + 1 < hours:
            T_mpc[i+1] = res['T_supply']

    # 管网蓄热量估算（相对基准的温度差 × 热容）
    C_pipe = 50.0  # MWh/°C
    stored_heat = (T_mpc - T_baseline) * C_pipe

    return {
        'hours': t, 'hod': hod, 'T_outdoor': T_outdoor,
        'Q_demand': Q_demand, 'price': price,
        'Q_baseline': Q_baseline, 'T_baseline': T_baseline,
        'Q_mpc': Q_mpc, 'T_mpc': T_mpc,
        'stored_heat': stored_heat,
    }


# ─────────────────────────────────────────────
# 场景3：用户侧不平衡分区调节
# ─────────────────────────────────────────────
def scenario3_user_imbalance(hours=24, n_zones=5):
    """
    用户侧不平衡：不同区域因管网阻力、建筑特性差异导致室温不均
    智慧供热：基于各区反馈，动态调节换热站参数，实现精细化分区控制
    """
    np.random.seed(3)
    t = np.arange(hours)

    T_outdoor = -10 + 3*np.sin(2*np.pi*t/24) + np.random.normal(0, 0.5, hours)

    # 各区域特性差异（距热源距离、建筑保温、用户密度）
    zone_names    = ['A区（近端）', 'B区（中端）', 'C区（远端）', 'D区（高层）', 'E区（老旧）']
    zone_distance = [0.2, 0.5, 0.9, 0.6, 0.4]   # 相对距离
    zone_insul    = [0.8, 0.7, 0.6, 0.5, 0.3]   # 保温系数（越低越差）

    # 基准策略：统一供水温度 80°C
    T_supply_base = 80.0
    T_indoor_base = np.zeros((n_zones, hours))
    for z in range(n_zones):
        T_indoor_base[z, 0] = 20.0
        for i in range(1, hours):
            # 远端温降更大，保温差的建筑散热更快
            T_delivered = T_supply_base - 3 * zone_distance[z]
            T_steady    = 18 + zone_insul[z] * (T_delivered - 45) * 0.3 + 0.05*(T_outdoor[i]+10)
            T_indoor_base[z, i] = (T_indoor_base[z, i-1]
                                   + 0.1*(T_steady - T_indoor_base[z, i-1]))

    # 智慧分区控制：各区独立调节换热站二次侧温度
    T_supply_smart = np.zeros((n_zones, hours))
    T_indoor_smart = np.zeros((n_zones, hours))
    for z in range(n_zones):
        T_indoor_smart[z, 0] = 20.0
        for i in range(hours):
            # 根据室温偏差反馈调节
            err = 20.0 - T_indoor_smart[z, i-1] if i > 0 else 0
            T_supply_smart[z, i] = np.clip(55 + 3*zone_distance[z]/zone_insul[z]
                                           + 2*err - 0.3*T_outdoor[i], 45, 65)
            if i + 1 < hours:
                T_delivered = T_supply_smart[z, i] - 2*zone_distance[z]
                T_steady    = 18 + zone_insul[z]*(T_delivered - 45)*0.3 + 0.05*(T_outdoor[i]+10)
                T_indoor_smart[z, i+1] = (T_indoor_smart[z, i]
                                          + 0.1*(T_steady - T_indoor_smart[z, i]))

    return {
        'hours': t, 'T_outdoor': T_outdoor,
        'zone_names': zone_names,
        'T_indoor_base':  np.clip(T_indoor_base,  14, 26),
        'T_indoor_smart': np.clip(T_indoor_smart, 14, 26),
        'T_supply_smart': T_supply_smart,
        'T_supply_base':  T_supply_base,
    }


# ─────────────────────────────────────────────
# 场景4：设备故障应急响应
# ─────────────────────────────────────────────
def scenario4_equipment_fault(hours=24):
    """
    设备故障：第8小时一台锅炉跳闸，供热能力下降 40%
    应急策略：快速切换备用、调整其他设备出力、降低非关键区域供热
    """
    np.random.seed(4)
    t = np.arange(hours)

    T_outdoor = -12 + 2*np.sin(2*np.pi*t/24) + np.random.normal(0, 0.5, hours)
    Q_demand  = np.clip(425 - 8*T_outdoor + np.random.normal(0, 8, hours), 300, 570)

    fault_hour   = 8
    fault_factor = 0.60   # 故障后可用出力降至 60%

    # 基准（无智慧控制）：故障后直接降出力，无补偿
    Q_baseline = Q_demand.copy()
    Q_baseline[fault_hour:] = np.minimum(Q_baseline[fault_hour:],
                                          Q_demand[fault_hour:] * fault_factor)

    # 智慧应急：故障前预充热 + 故障后优先保障关键区域
    Q_smart = Q_demand.copy()
    # 故障前2小时预充热（提高管网蓄热）
    pre_charge = max(0, fault_hour - 2)
    Q_smart[pre_charge:fault_hour] = np.minimum(
        Q_smart[pre_charge:fault_hour] * 1.15, 570)
    # 故障后：备用设备补偿 + 分区降负荷
    Q_smart[fault_hour:] = np.minimum(
        Q_demand[fault_hour:] * fault_factor * 1.2, 570)  # 备用补偿 20%

    # 供水温度
    T_supply_base  = np.clip(75 - 0.5*T_outdoor, 65, 85)
    T_supply_smart = T_supply_base.copy()
    T_supply_smart[pre_charge:fault_hour] += 3   # 预充热提温
    T_supply_smart[fault_hour:] = np.clip(T_supply_smart[fault_hour:] - 5, 65, 85)

    # 室温响应
    T_indoor_base  = np.zeros(hours)
    T_indoor_smart = np.zeros(hours)
    T_indoor_base[0] = T_indoor_smart[0] = 20.0
    for i in range(1, hours):
        def indoor_step(T_prev, Q, T_sup):
            T_steady = 18 + 0.1*(Q/450 - 1)*5 + 0.05*(T_outdoor[i]+12)
            return T_prev + 0.1*(T_steady - T_prev)
        T_indoor_base[i]  = indoor_step(T_indoor_base[i-1],  Q_baseline[i], T_supply_base[i])
        T_indoor_smart[i] = indoor_step(T_indoor_smart[i-1], Q_smart[i],    T_supply_smart[i])

    # 供热缺口
    deficit_base  = np.maximum(0, Q_demand - Q_baseline)
    deficit_smart = np.maximum(0, Q_demand - Q_smart)

    return {
        'hours': t, 'T_outdoor': T_outdoor,
        'Q_demand': Q_demand, 'fault_hour': fault_hour,
        'Q_baseline': Q_baseline, 'T_supply_base': T_supply_base,
        'Q_smart': Q_smart, 'T_supply_smart': T_supply_smart,
        'T_indoor_base':  np.clip(T_indoor_base,  14, 24),
        'T_indoor_smart': np.clip(T_indoor_smart, 14, 24),
        'deficit_base': deficit_base, 'deficit_smart': deficit_smart,
    }
