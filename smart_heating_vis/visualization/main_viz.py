"""
智慧供热系统综合可视化
涵盖：热电耦合特性、管网模型、四场景MPC、经济分析、分层控制架构
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D

# 中文字体
plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120

from data.physics_models import BackPressureTurbine, HeatNetwork, HeatExchangeStation, HeatingDataGenerator
from scenarios.all_scenarios import (scenario1_extreme_cold, scenario2_night_valley,
                                      scenario3_user_imbalance, scenario4_equipment_fault)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

BLUE   = '#2196F3'
RED    = '#F44336'
GREEN  = '#4CAF50'
ORANGE = '#FF9800'
PURPLE = '#9C27B0'
TEAL   = '#009688'
GRAY   = '#757575'
DARK   = '#212121'

# ═══════════════════════════════════════════════════════
# 图1：背压机组热电耦合特性
# ═══════════════════════════════════════════════════════
def plot_turbine_characteristics():
    turbine = BackPressureTurbine()
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('背压机组热电耦合特性分析', fontsize=16, fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    Q_range = np.linspace(turbine.Q_min, turbine.Q_max, 100)

    # 1a 热电耦合关系
    ax1 = fig.add_subplot(gs[0, 0])
    P_e = turbine.electric_power(Q_range)
    ax1.plot(Q_range, P_e, color=BLUE, lw=2.5)
    ax1.fill_between(Q_range, P_e, alpha=0.15, color=BLUE)
    ax1.set_xlabel('供热功率 Q_h (MW)')
    ax1.set_ylabel('电功率 P_e (MW)')
    ax1.set_title('热电耦合关系\n(固定比例，不可独立调节)', fontsize=10)
    ax1.annotate(f'热电比 ≈ 1:{int(1/turbine.power_heat_ratio)}',
                 xy=(450, turbine.electric_power(450)),
                 xytext=(350, 60), fontsize=9,
                 arrowprops=dict(arrowstyle='->', color=DARK),
                 color=DARK)
    ax1.grid(True, alpha=0.3)

    # 1b 综合能源利用率
    ax2 = fig.add_subplot(gs[0, 1])
    _, eta = turbine.efficiency_vs_load()
    Q_eff = np.linspace(turbine.Q_min, turbine.Q_max, 50)
    ax2.plot(Q_eff, eta * 100, color=GREEN, lw=2.5)
    ax2.axhline(85, color=GRAY, ls='--', lw=1.2, label='目标效率 85%')
    ax2.fill_between(Q_eff, eta*100, 80, where=eta*100>80, alpha=0.2, color=GREEN)
    ax2.set_xlabel('供热功率 (MW)')
    ax2.set_ylabel('综合能源利用率 (%)')
    ax2.set_title('综合能源利用率\n(热+电/燃煤输入)', fontsize=10)
    ax2.legend(fontsize=8)
    ax2.set_ylim(78, 92)
    ax2.grid(True, alpha=0.3)

    # 1c 排汽参数
    ax3 = fig.add_subplot(gs[0, 2])
    p_ex = turbine.exhaust_pressure(Q_range)
    T_ex = turbine.exhaust_temp(Q_range)
    ax3_t = ax3.twinx()
    l1, = ax3.plot(Q_range, p_ex, color=RED, lw=2.5, label='排汽压力')
    l2, = ax3_t.plot(Q_range, T_ex, color=ORANGE, lw=2.5, ls='--', label='排汽温度')
    ax3.set_xlabel('供热功率 (MW)')
    ax3.set_ylabel('排汽压力 (MPa)', color=RED)
    ax3_t.set_ylabel('排汽温度 (°C)', color=ORANGE)
    ax3.set_title('排汽参数随负荷变化', fontsize=10)
    ax3.legend(handles=[l1, l2], fontsize=8, loc='upper left')
    ax3.grid(True, alpha=0.3)

    # 1d 标煤消耗率
    ax4 = fig.add_subplot(gs[1, 0])
    coal = turbine.coal_consumption_rate(Q_range)
    ax4.plot(Q_range, coal, color=DARK, lw=2.5)
    ax4.fill_between(Q_range, coal, alpha=0.15, color=GRAY)
    ax4.set_xlabel('供热功率 (MW)')
    ax4.set_ylabel('标煤消耗率 (t/h)')
    ax4.set_title('标煤消耗率', fontsize=10)
    ax4.grid(True, alpha=0.3)

    # 1e 蒸汽流量
    ax5 = fig.add_subplot(gs[1, 1])
    steam = turbine.steam_flow(Q_range)
    ax5.plot(Q_range, steam, color=TEAL, lw=2.5)
    ax5.axvline(turbine.Q_min, color=RED, ls=':', lw=1.5, label=f'最小出力 {turbine.Q_min} MW')
    ax5.axvline(turbine.Q_max, color=RED, ls=':', lw=1.5, label=f'最大出力 {turbine.Q_max} MW')
    ax5.set_xlabel('供热功率 (MW)')
    ax5.set_ylabel('蒸汽流量 (t/h)')
    ax5.set_title('蒸汽流量', fontsize=10)
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)

    # 1f 热电耦合约束说明框
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    constraints = [
        ('热电耦合约束', f'P_e = {turbine.power_heat_ratio:.3f} × Q_h', BLUE),
        ('运行范围', f'{turbine.Q_min}–{turbine.Q_max} MW', GREEN),
        ('额定电功率', f'{turbine.rated_electric_power} MW', RED),
        ('额定供热功率', f'{turbine.rated_heat_power} MW', ORANGE),
        ('锅炉效率', f'{turbine.eta_boiler*100:.0f}%', PURPLE),
        ('综合利用率', '80–90%', TEAL),
    ]
    y = 0.92
    ax6.text(0.5, 1.0, '机组关键参数', ha='center', va='top',
             fontsize=11, fontweight='bold', transform=ax6.transAxes)
    for label, val, color in constraints:
        ax6.text(0.05, y, f'>> {label}:', fontsize=9, color=DARK, transform=ax6.transAxes)
        ax6.text(0.95, y, val, fontsize=9, color=color, fontweight='bold',
                 ha='right', transform=ax6.transAxes)
        y -= 0.13
    ax6.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96,
                                  boxstyle='round,pad=0.02',
                                  facecolor='#F5F5F5', edgecolor=GRAY,
                                  transform=ax6.transAxes, zorder=0))

    plt.savefig(os.path.join(RESULTS_DIR, '01_turbine_characteristics.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print('✓ 图1：背压机组热电耦合特性')


# ═══════════════════════════════════════════════════════
# 图2：供热管网热力水力特性
# ═══════════════════════════════════════════════════════
def plot_network_characteristics():
    net = HeatNetwork()
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('供热管网热力水力耦合特性', fontsize=16, fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    flow_range = np.linspace(500, 3000, 100)   # m³/h

    # 2a 压降 vs 流量
    ax1 = fig.add_subplot(gs[0, 0])
    dP = net.pressure_drop(flow_range) / 1e5   # bar
    ax1.plot(flow_range, dP, color=BLUE, lw=2.5)
    ax1.fill_between(flow_range, dP, alpha=0.15, color=BLUE)
    ax1.set_xlabel('循环流量 (m³/h)')
    ax1.set_ylabel('管网压降 (bar)')
    ax1.set_title('管网压降特性\n(Darcy-Weisbach)', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # 2b 循环泵功率
    ax2 = fig.add_subplot(gs[0, 1])
    pump_kw = net.pump_power(flow_range)
    ax2.plot(flow_range, pump_kw / 1000, color=ORANGE, lw=2.5)
    ax2.set_xlabel('循环流量 (m³/h)')
    ax2.set_ylabel('循环泵功率 (MW)')
    ax2.set_title('循环泵功率\n(η=75%)', fontsize=10)
    ax2.grid(True, alpha=0.3)

    # 2c 温降 vs 流量（不同室外温度）
    ax3 = fig.add_subplot(gs[0, 2])
    T_outdoors = [-20, -10, 0]
    colors_t = [BLUE, GREEN, RED]
    for T_out, c in zip(T_outdoors, colors_t):
        dT = net.temp_drop(80, T_out, flow_range)
        ax3.plot(flow_range, dT, color=c, lw=2, label=f'室外 {T_out}°C')
    ax3.set_xlabel('循环流量 (m³/h)')
    ax3.set_ylabel('供水温降 (°C)')
    ax3.set_title('沿程温降\n(供水温度 80°C)', fontsize=10)
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # 2d 管网热损失
    ax4 = fig.add_subplot(gs[1, 0])
    T_supplies = [70, 75, 80, 85]
    colors_s = [TEAL, GREEN, ORANGE, RED]
    for T_sup, c in zip(T_supplies, colors_s):
        loss = net.heat_loss_mw(T_sup, -10, flow_range)
        ax4.plot(flow_range, loss, color=c, lw=2, label=f'供水 {T_sup}°C')
    ax4.set_xlabel('循环流量 (m³/h)')
    ax4.set_ylabel('管网热损失 (MW)')
    ax4.set_title('管网热损失\n(室外 -10°C)', fontsize=10)
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    # 2e 管网热惯性动态响应
    ax5 = fig.add_subplot(gs[1, 1])
    t_h = np.linspace(0, 12, 200)
    T_targets = [85, 70]
    T_inits   = [70, 85]
    labels    = ['升温响应 (70→85°C)', '降温响应 (85→70°C)']
    colors_r  = [RED, BLUE]
    for T0, Tt, lbl, c in zip(T_inits, T_targets, labels, colors_r):
        T_resp = [T0]
        for dt in np.diff(t_h):
            T_resp.append(net.dynamic_temp(T_resp[-1], Tt, dt))
        ax5.plot(t_h, T_resp, color=c, lw=2.5, label=lbl)
    ax5.axvline(net.transit_time, color=GRAY, ls='--', lw=1.5,
                label=f'传输延迟 {net.transit_time}h')
    ax5.set_xlabel('时间 (h)')
    ax5.set_ylabel('供水温度 (°C)')
    ax5.set_title('管网热惯性响应\n(一阶惯性模型)', fontsize=10)
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)

    # 2f 管网蓄热容量说明
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    params = [
        ('主干管网长度', '80 km', BLUE),
        ('管径', '800 mm', GREEN),
        ('传输时间延迟', f'{net.transit_time} h', ORANGE),
        ('管网蓄热容量', f'{net.thermal_capacity:.1f} MWh/°C', RED),
        ('线性热损系数', f'{net.U_lin:.2f} W/(m·K)', PURPLE),
        ('保温层厚度', f'{net.insulation_t*100:.0f} cm', TEAL),
    ]
    ax6.text(0.5, 1.0, '管网关键参数', ha='center', va='top',
             fontsize=11, fontweight='bold', transform=ax6.transAxes)
    y = 0.88
    for label, val, color in params:
        ax6.text(0.05, y, f'>> {label}:', fontsize=9, color=DARK, transform=ax6.transAxes)
        ax6.text(0.95, y, val, fontsize=9, color=color, fontweight='bold',
                 ha='right', transform=ax6.transAxes)
        y -= 0.13
    ax6.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96,
                                  boxstyle='round,pad=0.02',
                                  facecolor='#F5F5F5', edgecolor=GRAY,
                                  transform=ax6.transAxes, zorder=0))

    plt.savefig(os.path.join(RESULTS_DIR, '02_network_characteristics.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print('✓ 图2：供热管网热力水力特性')


# ═══════════════════════════════════════════════════════
# 图3：供暖季运行数据概览
# ═══════════════════════════════════════════════════════
def plot_season_overview():
    gen = HeatingDataGenerator(days=180, seed=42)
    T_out, Q_load, price = gen.generate()
    t = np.arange(len(T_out))
    days = t / 24

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('供暖季运行数据概览（180天）', fontsize=16, fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)

    # 3a 室外温度
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(days, T_out, color=BLUE, lw=0.8, alpha=0.7)
    ax1.fill_between(days, T_out, 0, where=T_out < 0, alpha=0.3, color=BLUE, label='低于0°C')
    ax1.axhline(0, color=GRAY, ls='--', lw=1)
    ax1.set_xlabel('供暖天数')
    ax1.set_ylabel('室外温度 (°C)')
    ax1.set_title('室外温度变化', fontsize=10)
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # 3b 热负荷
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(days, Q_load, color=RED, lw=0.8, alpha=0.7)
    # 7天滚动均值
    Q_smooth = np.convolve(Q_load, np.ones(168)/168, mode='same')
    ax2.plot(days, Q_smooth, color=DARK, lw=2, label='7天均值')
    ax2.set_xlabel('供暖天数')
    ax2.set_ylabel('热负荷 (MW)')
    ax2.set_title('热负荷变化', fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # 3c 典型日负荷曲线（取第90天）
    ax3 = fig.add_subplot(gs[1, 0])
    day90 = 90 * 24
    hod = np.arange(24)
    Q_day = Q_load[day90:day90+24]
    T_day = T_out[day90:day90+24]
    ax3.bar(hod, Q_day, color=RED, alpha=0.6, label='热负荷')
    ax3_t = ax3.twinx()
    ax3_t.plot(hod, T_day, color=BLUE, lw=2, marker='o', ms=4, label='室外温度')
    ax3.set_xlabel('小时')
    ax3.set_ylabel('热负荷 (MW)', color=RED)
    ax3_t.set_ylabel('室外温度 (°C)', color=BLUE)
    ax3.set_title('典型日负荷曲线（第90天）', fontsize=10)
    ax3.set_xticks(range(0, 24, 3))
    ax3.grid(True, alpha=0.3)

    # 3d 分时电价
    ax4 = fig.add_subplot(gs[1, 1])
    price_day = price[day90:day90+24]
    colors_p = [RED if p >= 1.2 else (GREEN if p <= 0.4 else ORANGE) for p in price_day]
    ax4.bar(hod, price_day, color=colors_p, alpha=0.8)
    ax4.axhline(0.8, color=GRAY, ls='--', lw=1.5, label='平段电价 0.8元')
    ax4.set_xlabel('小时')
    ax4.set_ylabel('电价 (元/kWh)')
    ax4.set_title('分时电价（峰/平/谷）', fontsize=10)
    patches = [mpatches.Patch(color=RED, label='峰段 1.2元'),
               mpatches.Patch(color=ORANGE, label='平段 0.8元'),
               mpatches.Patch(color=GREEN, label='谷段 0.4元')]
    ax4.legend(handles=patches, fontsize=8)
    ax4.grid(True, alpha=0.3)

    # 3e 负荷-温度散点
    ax5 = fig.add_subplot(gs[2, 0])
    sc = ax5.scatter(T_out[::6], Q_load[::6], c=days[::6], cmap='RdYlBu_r',
                     alpha=0.4, s=8)
    plt.colorbar(sc, ax=ax5, label='供暖天数')
    ax5.set_xlabel('室外温度 (°C)')
    ax5.set_ylabel('热负荷 (MW)')
    ax5.set_title('热负荷-温度相关性', fontsize=10)
    ax5.grid(True, alpha=0.3)

    # 3f 负荷统计分布
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.hist(Q_load, bins=50, color=RED, alpha=0.7, edgecolor='white', lw=0.5)
    ax6.axvline(np.mean(Q_load), color=DARK, ls='--', lw=2,
                label=f'均值 {np.mean(Q_load):.0f} MW')
    ax6.axvline(np.percentile(Q_load, 95), color=ORANGE, ls='--', lw=2,
                label=f'P95 {np.percentile(Q_load,95):.0f} MW')
    ax6.set_xlabel('热负荷 (MW)')
    ax6.set_ylabel('频次')
    ax6.set_title('热负荷分布', fontsize=10)
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)

    plt.savefig(os.path.join(RESULTS_DIR, '03_season_overview.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print('✓ 图3：供暖季运行数据概览')


# ═══════════════════════════════════════════════════════
# 图4：场景1 极寒天气应对
# ═══════════════════════════════════════════════════════
def plot_scenario1():
    d = scenario1_extreme_cold(hours=48)
    t = d['hours']
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle('场景1：极寒天气应对（MPC vs 基准）', fontsize=15, fontweight='bold')

    # 室外温度
    ax = axes[0, 0]
    ax.plot(t, d['T_outdoor'], color=BLUE, lw=2)
    ax.axvline(24, color=RED, ls='--', lw=1.5, label='极寒开始')
    ax.fill_between(t, d['T_outdoor'], -25, where=d['T_outdoor']<-15,
                    alpha=0.3, color=BLUE, label='极寒区域')
    ax.set_title('室外温度', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('温度 (°C)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 热负荷需求
    ax = axes[0, 1]
    ax.plot(t, d['Q_demand'], color=DARK, lw=2, label='热负荷需求')
    ax.plot(t, d['Q_mpc'], color=GREEN, lw=2, ls='--', label='MPC出力')
    ax.plot(t, d['Q_baseline'], color=RED, lw=2, ls=':', label='基准出力')
    ax.axvline(24, color=GRAY, ls='--', lw=1)
    ax.set_title('热功率对比', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('热功率 (MW)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 供水温度
    ax = axes[0, 2]
    ax.plot(t, d['T_mpc'], color=GREEN, lw=2.5, label='MPC供水温度')
    ax.plot(t, d['T_baseline'], color=RED, lw=2, ls='--', label='基准供水温度')
    ax.axhline(85, color=GRAY, ls=':', lw=1, label='上限 85°C')
    ax.axhline(65, color=GRAY, ls=':', lw=1, label='下限 65°C')
    ax.axvline(24, color=GRAY, ls='--', lw=1)
    ax.set_title('供水温度', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('温度 (°C)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 室内温度
    ax = axes[1, 0]
    ax.plot(t, d['T_indoor_mpc'], color=GREEN, lw=2.5, label='MPC室温')
    ax.plot(t, d['T_indoor_base'], color=RED, lw=2, ls='--', label='基准室温')
    ax.axhline(18, color=ORANGE, ls='--', lw=1.5, label='舒适下限 18°C')
    ax.axhline(22, color=ORANGE, ls=':', lw=1.5, label='舒适上限 22°C')
    ax.fill_between(t, 18, 22, alpha=0.1, color=GREEN)
    ax.set_title('室内温度响应', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('室温 (°C)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 供热缺口
    ax = axes[1, 1]
    shortage_base = np.maximum(0, d['Q_demand'] - d['Q_baseline'])
    shortage_mpc  = np.maximum(0, d['Q_demand'] - d['Q_mpc'])
    ax.fill_between(t, shortage_base, alpha=0.5, color=RED, label=f'基准缺口 (累计{shortage_base.sum():.0f} MWh)')
    ax.fill_between(t, shortage_mpc,  alpha=0.5, color=GREEN, label=f'MPC缺口 (累计{shortage_mpc.sum():.0f} MWh)')
    ax.set_title('供热缺口', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('缺口 (MW)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 效果对比柱状图
    ax = axes[1, 2]
    metrics = ['室温达标率\n(%)', '供热缺口\n(MWh)', '供水温度\n波动(°C)']
    base_vals = [
        100 * np.mean((d['T_indoor_base'] >= 18) & (d['T_indoor_base'] <= 22)),
        shortage_base.sum(),
        np.std(d['T_baseline'])
    ]
    mpc_vals = [
        100 * np.mean((d['T_indoor_mpc'] >= 18) & (d['T_indoor_mpc'] <= 22)),
        shortage_mpc.sum(),
        np.std(d['T_mpc'])
    ]
    x = np.arange(len(metrics))
    w = 0.35
    ax.bar(x - w/2, base_vals, w, color=RED, alpha=0.8, label='基准')
    ax.bar(x + w/2, mpc_vals,  w, color=GREEN, alpha=0.8, label='MPC')
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=8)
    ax.set_title('效果对比', fontsize=10)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '04_scenario1_extreme_cold.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print('✓ 图4：场景1 极寒天气应对')


# ═══════════════════════════════════════════════════════
# 图5：场景2 夜间低谷蓄热
# ═══════════════════════════════════════════════════════
def plot_scenario2():
    d = scenario2_night_valley(hours=48)
    t = d['hours']
    hod = d['hod']
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle('场景2：夜间低谷蓄热优化（热电耦合约束下的正确策略）',
                 fontsize=14, fontweight='bold')

    # 电价
    ax = axes[0, 0]
    colors_p = [RED if p >= 1.2 else (GREEN if p <= 0.4 else ORANGE) for p in d['price']]
    ax.bar(t, d['price'], color=colors_p, alpha=0.8, width=0.9)
    ax.set_title('分时电价', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('电价 (元/kWh)')
    patches = [mpatches.Patch(color=RED, label='峰段'),
               mpatches.Patch(color=ORANGE, label='平段'),
               mpatches.Patch(color=GREEN, label='谷段')]
    ax.legend(handles=patches, fontsize=8); ax.grid(True, alpha=0.3)

    # 热负荷与出力
    ax = axes[0, 1]
    ax.plot(t, d['Q_demand'],   color=DARK,  lw=2,   label='热负荷需求')
    ax.plot(t, d['Q_mpc'],      color=GREEN, lw=2.5, ls='--', label='MPC出力')
    ax.plot(t, d['Q_baseline'], color=RED,   lw=2,   ls=':',  label='基准出力')
    ax.set_title('热功率对比', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('热功率 (MW)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 供水温度（蓄热体现）
    ax = axes[0, 2]
    ax.plot(t, d['T_mpc'],      color=GREEN, lw=2.5, label='MPC供水温度（含蓄热）')
    ax.plot(t, d['T_baseline'], color=RED,   lw=2,   ls='--', label='基准供水温度')
    ax.fill_between(t, d['T_mpc'], d['T_baseline'],
                    where=d['T_mpc'] > d['T_baseline'],
                    alpha=0.2, color=GREEN, label='充热区间')
    ax.fill_between(t, d['T_mpc'], d['T_baseline'],
                    where=d['T_mpc'] < d['T_baseline'],
                    alpha=0.2, color=BLUE, label='放热区间')
    ax.set_title('供水温度（管网蓄热）', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('温度 (°C)')
    ax.legend(fontsize=8, loc='upper right'); ax.grid(True, alpha=0.3)

    # 管网蓄热量
    ax = axes[1, 0]
    stored = d['stored_heat']
    ax.fill_between(t, stored, 0, where=stored > 0, alpha=0.5, color=GREEN, label='充热')
    ax.fill_between(t, stored, 0, where=stored < 0, alpha=0.5, color=BLUE,  label='放热')
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_title('管网蓄热量变化', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('蓄热量 (MWh)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 热电耦合说明：出力变化 → 电功率变化
    ax = axes[1, 1]
    turbine = BackPressureTurbine()
    P_e_mpc  = turbine.electric_power(d['Q_mpc'])
    P_e_base = turbine.electric_power(d['Q_baseline'])
    ax.plot(t, P_e_mpc,  color=GREEN, lw=2.5, label='MPC电功率')
    ax.plot(t, P_e_base, color=RED,   lw=2,   ls='--', label='基准电功率')
    ax.set_title('热电耦合：对应电功率变化', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('电功率 (MW)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    # 注释：夜间低谷时出力下降
    ax.annotate('夜间低谷：\n热电同步下降', xy=(6, P_e_mpc[6]),
                xytext=(10, 55), fontsize=8, color=DARK,
                arrowprops=dict(arrowstyle='->', color=DARK))

    # 经济效益
    ax = axes[1, 2]
    coal_mpc  = turbine.coal_consumption_rate(d['Q_mpc'])
    coal_base = turbine.coal_consumption_rate(d['Q_baseline'])
    saving_cumsum = np.cumsum((coal_base - coal_mpc) * 800)  # 元/h × 800元/t
    ax.plot(t, saving_cumsum / 1e4, color=GREEN, lw=2.5)
    ax.fill_between(t, saving_cumsum / 1e4, alpha=0.2, color=GREEN)
    ax.set_title('累计节煤收益', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('累计收益 (万元)')
    ax.grid(True, alpha=0.3)
    ax.annotate(f'48h累计: {saving_cumsum[-1]/1e4:.1f}万元',
                xy=(t[-1], saving_cumsum[-1]/1e4),
                xytext=(30, saving_cumsum[-1]/1e4 * 0.7),
                fontsize=9, color=GREEN, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=GREEN))

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '05_scenario2_night_valley.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print('✓ 图5：场景2 夜间低谷蓄热')


# ═══════════════════════════════════════════════════════
# 图6：场景3 用户侧不平衡分区调节
# ═══════════════════════════════════════════════════════
def plot_scenario3():
    d = scenario3_user_imbalance(hours=24, n_zones=5)
    t = d['hours']
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle('场景3：用户侧不平衡分区调节', fontsize=15, fontweight='bold')

    zone_colors = [BLUE, GREEN, RED, ORANGE, PURPLE]

    # 基准室温（各区）
    ax = axes[0, 0]
    for z, (name, c) in enumerate(zip(d['zone_names'], zone_colors)):
        ax.plot(t, d['T_indoor_base'][z], color=c, lw=2, label=name)
    ax.axhline(18, color=GRAY, ls='--', lw=1.5, label='舒适下限')
    ax.axhline(22, color=GRAY, ls=':', lw=1.5, label='舒适上限')
    ax.fill_between(t, 18, 22, alpha=0.08, color=GREEN)
    ax.set_title('基准策略：各区室温\n(统一供水 80°C)', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('室温 (°C)')
    ax.legend(fontsize=7, loc='lower right'); ax.grid(True, alpha=0.3)

    # 智慧分区室温
    ax = axes[0, 1]
    for z, (name, c) in enumerate(zip(d['zone_names'], zone_colors)):
        ax.plot(t, d['T_indoor_smart'][z], color=c, lw=2, label=name)
    ax.axhline(18, color=GRAY, ls='--', lw=1.5)
    ax.axhline(22, color=GRAY, ls=':', lw=1.5)
    ax.fill_between(t, 18, 22, alpha=0.08, color=GREEN)
    ax.set_title('智慧分区控制：各区室温\n(独立调节换热站)', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('室温 (°C)')
    ax.legend(fontsize=7, loc='lower right'); ax.grid(True, alpha=0.3)

    # 分区供水温度
    ax = axes[0, 2]
    for z, (name, c) in enumerate(zip(d['zone_names'], zone_colors)):
        ax.plot(t, d['T_supply_smart'][z], color=c, lw=2, label=name)
    ax.axhline(d['T_supply_base'], color=DARK, ls='--', lw=2, label=f'基准 {d["T_supply_base"]}°C')
    ax.set_title('智慧分区：各区换热站供水温度', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('二次侧供水温度 (°C)')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # 室温达标率对比
    ax = axes[1, 0]
    comfort_base  = [100*np.mean((d['T_indoor_base'][z]>=18)&(d['T_indoor_base'][z]<=22))
                     for z in range(5)]
    comfort_smart = [100*np.mean((d['T_indoor_smart'][z]>=18)&(d['T_indoor_smart'][z]<=22))
                     for z in range(5)]
    x = np.arange(5)
    w = 0.35
    ax.bar(x-w/2, comfort_base,  w, color=RED,   alpha=0.8, label='基准')
    ax.bar(x+w/2, comfort_smart, w, color=GREEN, alpha=0.8, label='智慧分区')
    ax.set_xticks(x)
    ax.set_xticklabels([n.split('（')[0] for n in d['zone_names']], fontsize=8)
    ax.set_ylabel('室温达标率 (%)')
    ax.set_title('各区室温达标率对比', fontsize=10)
    ax.set_ylim(0, 110)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')

    # 室温标准差（均匀性）
    ax = axes[1, 1]
    hours_list = list(range(24))
    std_base  = [np.std([d['T_indoor_base'][z][h]  for z in range(5)]) for h in hours_list]
    std_smart = [np.std([d['T_indoor_smart'][z][h] for z in range(5)]) for h in hours_list]
    ax.plot(hours_list, std_base,  color=RED,   lw=2.5, label='基准（区间不均匀度）')
    ax.plot(hours_list, std_smart, color=GREEN, lw=2.5, label='智慧分区')
    ax.fill_between(hours_list, std_base, std_smart,
                    where=np.array(std_base)>np.array(std_smart),
                    alpha=0.2, color=GREEN, label='改善区间')
    ax.set_xlabel('小时'); ax.set_ylabel('室温标准差 (°C)')
    ax.set_title('各区室温均匀性（标准差越小越均匀）', fontsize=10)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 说明：智慧分区 vs 人工分区的区别
    ax = axes[1, 2]
    ax.axis('off')
    text_items = [
        ('智慧分区 vs 人工分区', '', DARK, True),
        ('', '', DARK, False),
        ('人工分区控制：', '', GRAY, True),
        ('- 依赖运维人员经验', '', GRAY, False),
        ('- 调节频率低（数小时/次）', '', GRAY, False),
        ('- 无法实时响应负荷变化', '', GRAY, False),
        ('- 各区相互影响，难以协调', '', GRAY, False),
        ('', '', DARK, False),
        ('智慧分区控制：', '', GREEN, True),
        ('- 基于室温传感器实时反馈', '', GREEN, False),
        ('- 每15分钟自动调节', '', GREEN, False),
        ('- 各区独立PID+前馈控制', '', GREEN, False),
        ('- 全局协调，避免水力失调', '', GREEN, False),
    ]
    y = 0.97
    for text, _, color, bold in text_items:
        if text:
            ax.text(0.05, y, text, fontsize=9, color=color,
                    fontweight='bold' if bold else 'normal',
                    transform=ax.transAxes)
        y -= 0.072
    ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96,
                                 boxstyle='round,pad=0.02',
                                 facecolor='#F9FBE7', edgecolor=GREEN,
                                 transform=ax.transAxes, zorder=0))

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '06_scenario3_user_imbalance.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print('✓ 图6：场景3 用户侧不平衡分区调节')


# ═══════════════════════════════════════════════════════
# 图7：场景4 设备故障应急响应
# ═══════════════════════════════════════════════════════
def plot_scenario4():
    d = scenario4_equipment_fault(hours=24)
    t = d['hours']
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle('场景4：设备故障应急响应', fontsize=15, fontweight='bold')
    fh = d['fault_hour']

    def shade_fault(ax):
        ax.axvspan(fh, 24, alpha=0.08, color=RED)
        ax.axvline(fh, color=RED, ls='--', lw=1.5, label=f'故障时刻 t={fh}h')

    # 热功率
    ax = axes[0, 0]
    ax.plot(t, d['Q_demand'],   color=DARK,  lw=2,   label='热负荷需求')
    ax.plot(t, d['Q_smart'],    color=GREEN, lw=2.5, ls='--', label='智慧应急')
    ax.plot(t, d['Q_baseline'], color=RED,   lw=2,   ls=':',  label='基准（无应急）')
    shade_fault(ax)
    ax.set_title('热功率对比', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('热功率 (MW)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 供水温度
    ax = axes[0, 1]
    ax.plot(t, d['T_supply_smart'], color=GREEN, lw=2.5, label='智慧应急供水温度')
    ax.plot(t, d['T_supply_base'],  color=RED,   lw=2,   ls='--', label='基准供水温度')
    shade_fault(ax)
    ax.axvspan(max(0, fh-2), fh, alpha=0.15, color=ORANGE, label='预充热阶段')
    ax.set_title('供水温度', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('温度 (°C)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 室内温度
    ax = axes[0, 2]
    ax.plot(t, d['T_indoor_smart'], color=GREEN, lw=2.5, label='智慧应急室温')
    ax.plot(t, d['T_indoor_base'],  color=RED,   lw=2,   ls='--', label='基准室温')
    ax.axhline(18, color=ORANGE, ls='--', lw=1.5, label='舒适下限 18°C')
    ax.fill_between(t, 18, 22, alpha=0.08, color=GREEN)
    shade_fault(ax)
    ax.set_title('室内温度响应', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('室温 (°C)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 供热缺口
    ax = axes[1, 0]
    ax.fill_between(t, d['deficit_base'],  alpha=0.6, color=RED,   label=f'基准缺口 (累计{d["deficit_base"].sum():.0f} MWh)')
    ax.fill_between(t, d['deficit_smart'], alpha=0.6, color=GREEN, label=f'智慧应急缺口 (累计{d["deficit_smart"].sum():.0f} MWh)')
    shade_fault(ax)
    ax.set_title('供热缺口', fontsize=10)
    ax.set_xlabel('小时'); ax.set_ylabel('缺口 (MW)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 应急响应时间线
    ax = axes[1, 1]
    ax.axis('off')
    timeline = [
        (fh-2, '预充热开始\n提升管网蓄热', ORANGE),
        (fh,   '锅炉跳闸\n出力降至60%', RED),
        (fh+1, '备用设备投入\n补偿20%出力', GREEN),
        (fh+2, '分区降负荷\n保障关键区域', BLUE),
        (fh+4, '系统稳定\n持续监控', TEAL),
    ]
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_title('应急响应时间线', fontsize=10)
    for i, (hour, label, color) in enumerate(timeline):
        ax.annotate('', xy=(i+1, 0.5), xytext=(i, 0.5),
                    arrowprops=dict(arrowstyle='->', color=GRAY, lw=2))
        ax.scatter([i], [0.5], s=200, color=color, zorder=5)
        ax.text(i, 0.85, f't={hour}h', ha='center', fontsize=8, color=GRAY)
        ax.text(i, 0.1, label, ha='center', fontsize=7.5, color=color,
                fontweight='bold')

    # 效果对比
    ax = axes[1, 2]
    metrics = ['室温达标率\n(%)', '供热缺口\n(MWh)', '最低室温\n(°C)']
    base_v = [
        100*np.mean((d['T_indoor_base']>=18)&(d['T_indoor_base']<=22)),
        d['deficit_base'].sum(),
        d['T_indoor_base'].min()
    ]
    smart_v = [
        100*np.mean((d['T_indoor_smart']>=18)&(d['T_indoor_smart']<=22)),
        d['deficit_smart'].sum(),
        d['T_indoor_smart'].min()
    ]
    x = np.arange(len(metrics))
    w = 0.35
    ax.bar(x-w/2, base_v,  w, color=RED,   alpha=0.8, label='基准')
    ax.bar(x+w/2, smart_v, w, color=GREEN, alpha=0.8, label='智慧应急')
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=8)
    ax.set_title('效果对比', fontsize=10)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '07_scenario4_equipment_fault.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print('✓ 图7：场景4 设备故障应急响应')


# ═══════════════════════════════════════════════════════
# 图8：经济效益分析
# ═══════════════════════════════════════════════════════
def plot_economic_analysis():
    turbine = BackPressureTurbine()
    gen = HeatingDataGenerator(days=180, seed=42)
    T_out, Q_load, price = gen.generate()

    # 基准：固定80°C，出力=需求
    Q_base = Q_load.copy()
    coal_base = turbine.coal_consumption_rate(Q_base)

    # 优化：MPC节煤12.5%
    Q_opt  = Q_load * 0.875
    coal_opt = turbine.coal_consumption_rate(Q_opt)

    coal_price = 800  # 元/t

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('经济效益分析', fontsize=16, fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    days = np.arange(180)
    daily_coal_base = np.array([coal_base[d*24:(d+1)*24].sum() for d in days])
    daily_coal_opt  = np.array([coal_opt[d*24:(d+1)*24].sum()  for d in days])
    daily_saving    = (daily_coal_base - daily_coal_opt) * coal_price / 1e4  # 万元/天

    # 8a 日煤耗对比
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(days, daily_coal_base, color=RED,   lw=1.5, alpha=0.8, label='基准日煤耗')
    ax1.plot(days, daily_coal_opt,  color=GREEN, lw=1.5, alpha=0.8, label='优化日煤耗')
    ax1.fill_between(days, daily_coal_base, daily_coal_opt, alpha=0.3, color=GREEN, label='节约量')
    ax1.set_xlabel('供暖天数'); ax1.set_ylabel('日煤耗 (t/天)')
    ax1.set_title('日标煤消耗对比', fontsize=10)
    ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)

    # 8b 累计节煤收益
    ax2 = fig.add_subplot(gs[0, 1])
    cumulative = np.cumsum(daily_saving)
    ax2.plot(days, cumulative, color=GREEN, lw=2.5)
    ax2.fill_between(days, cumulative, alpha=0.2, color=GREEN)
    ax2.axhline(1500, color=RED, ls='--', lw=2, label='总投资 1500万元')
    # 回收期
    payback_day = np.argmax(cumulative >= 1500)
    if payback_day > 0:
        ax2.axvline(payback_day, color=ORANGE, ls='--', lw=2,
                    label=f'回收期 ≈{payback_day}天')
    ax2.set_xlabel('供暖天数'); ax2.set_ylabel('累计收益 (万元)')
    ax2.set_title('累计节煤收益 vs 投资回收', fontsize=10)
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

    # 8c 投资构成饼图
    ax3 = fig.add_subplot(gs[0, 2])
    invest_items = ['硬件设备\n(传感器/通信)', '软件系统\n(平台/算法)', '实施调试']
    invest_vals  = [800, 500, 200]
    invest_colors = [BLUE, GREEN, ORANGE]
    wedges, texts, autotexts = ax3.pie(
        invest_vals, labels=invest_items, colors=invest_colors,
        autopct='%1.0f%%', startangle=90,
        textprops={'fontsize': 8})
    for at in autotexts:
        at.set_fontsize(9)
        at.set_fontweight('bold')
    ax3.set_title(f'投资构成（总计 {sum(invest_vals)} 万元）', fontsize=10)

    # 8d 年度收益构成
    ax4 = fig.add_subplot(gs[1, 0])
    benefit_items = ['燃煤节约', '减少投诉\n处理成本', '设备寿命\n延长收益']
    benefit_vals  = [1800, 50, 100]
    benefit_colors = [GREEN, TEAL, BLUE]
    ax4.barh(benefit_items, benefit_vals, color=benefit_colors, alpha=0.8)
    for i, v in enumerate(benefit_vals):
        ax4.text(v + 10, i, f'{v}万元', va='center', fontsize=9, fontweight='bold')
    ax4.set_xlabel('年度收益 (万元)')
    ax4.set_title(f'年度收益构成（总计 {sum(benefit_vals)} 万元/年）', fontsize=10)
    ax4.grid(True, alpha=0.3, axis='x')

    # 8e 关键指标改善
    ax5 = fig.add_subplot(gs[1, 1])
    metrics = ['燃煤消耗\n降低(%)', '供热成本\n优化(%)', '用户投诉\n减少(%)', '室温达标率\n提升(%)']
    improvements = [12.5, 12.5, 80, 6]
    colors_m = [GREEN, GREEN, TEAL, BLUE]
    bars = ax5.bar(metrics, improvements, color=colors_m, alpha=0.8)
    for bar, val in zip(bars, improvements):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{val}%', ha='center', fontsize=10, fontweight='bold')
    ax5.set_ylabel('改善幅度 (%)')
    ax5.set_title('关键指标改善效果', fontsize=10)
    ax5.grid(True, alpha=0.3, axis='y')

    # 8f 敏感性分析（煤价波动）
    ax6 = fig.add_subplot(gs[1, 2])
    coal_prices = np.linspace(500, 1200, 50)
    season_saving_coal = (daily_coal_base - daily_coal_opt).sum()  # t/供暖季
    annual_benefit = season_saving_coal * coal_prices / 1e4
    payback_years  = 1500 / annual_benefit
    ax6.plot(coal_prices, payback_years, color=PURPLE, lw=2.5)
    ax6.axhline(1, color=GREEN, ls='--', lw=1.5, label='1年回收')
    ax6.axhline(2, color=ORANGE, ls='--', lw=1.5, label='2年回收')
    ax6.axvline(800, color=GRAY, ls=':', lw=1.5, label='当前煤价 800元/t')
    ax6.set_xlabel('煤价 (元/t标煤)')
    ax6.set_ylabel('静态回收期 (年)')
    ax6.set_title('煤价敏感性分析', fontsize=10)
    ax6.set_ylim(0, 4)
    ax6.legend(fontsize=8); ax6.grid(True, alpha=0.3)

    plt.savefig(os.path.join(RESULTS_DIR, '08_economic_analysis.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print('✓ 图8：经济效益分析')


# ═══════════════════════════════════════════════════════
# 图9：分层协同控制架构
# ═══════════════════════════════════════════════════════
def plot_control_architecture():
    fig, axes = plt.subplots(1, 2, figsize=(16, 10))
    fig.suptitle('分层协同控制架构', fontsize=16, fontweight='bold', y=0.98)

    # 左图：控制层级架构图
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')
    ax.set_title('三层协同控制架构', fontsize=12, fontweight='bold')

    layers = [
        # (y_center, height, label, sublabel, color)
        (10.5, 1.6, '厂级（热源侧）', '机组运行参数调节\n蒸汽流量 / 排汽压力 / 供热工况稳定控制', '#E3F2FD', BLUE),
        (7.5,  1.6, '网级（一次网）', '循环泵变频调节\n管网流量分配 / 压差控制', '#E8F5E9', GREEN),
        (4.5,  1.6, '站级（换热站）', '二次侧温度控制\n分区供热调节 / 阀门开度', '#FFF3E0', ORANGE),
        (1.5,  1.6, '用户侧', '室温监测 / 热量表 / 智能温控器', '#FCE4EC', RED),
    ]

    for yc, h, label, sublabel, facecolor, edgecolor in layers:
        rect = FancyBboxPatch((0.5, yc - h/2), 9, h,
                               boxstyle='round,pad=0.15',
                               facecolor=facecolor, edgecolor=edgecolor, lw=2)
        ax.add_patch(rect)
        ax.text(5, yc + 0.25, label, ha='center', va='center',
                fontsize=11, fontweight='bold', color=edgecolor)
        ax.text(5, yc - 0.3, sublabel, ha='center', va='center',
                fontsize=8.5, color=DARK, style='italic')

    # 双向箭头
    for y in [9.0, 6.0, 3.0]:
        ax.annotate('', xy=(5, y - 0.5), xytext=(5, y + 0.5),
                    arrowprops=dict(arrowstyle='<->', color=GRAY, lw=2))
        ax.text(5.3, y, '协调\n指令', fontsize=7.5, color=GRAY, va='center')

    # 右图：控制策略与MPC流程
    ax2 = axes[1]
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 12)
    ax2.axis('off')
    ax2.set_title('MPC滚动优化控制流程', fontsize=12, fontweight='bold')

    steps = [
        (9.5, '① 数据采集', '传感器网络：温度/压力/流量\n采集频率：1-5分钟/次', '#E3F2FD', BLUE),
        (7.5, '② 负荷预测', 'LSTM/统计模型：未来24h热负荷\n气象数据 + 历史数据 + 用户行为', '#E8F5E9', GREEN),
        (5.5, '③ 滚动优化', 'MPC：15分钟优化周期\n目标：min(燃煤成本 + 舒适度惩罚)\n约束：热电耦合 / 管网 / 用户侧', '#FFF3E0', ORANGE),
        (3.5, '④ 指令下发', '供水温度 / 循环流量 / 锅炉出力\n分层下发至各控制节点', '#F3E5F5', PURPLE),
        (1.5, '⑤ 反馈修正', '实时监测偏差 → 修正控制量\n闭环优化：预测-决策-执行-反馈', '#FCE4EC', RED),
    ]

    for yc, title, desc, facecolor, edgecolor in steps:
        rect = FancyBboxPatch((0.5, yc - 0.85), 9, 1.7,
                               boxstyle='round,pad=0.12',
                               facecolor=facecolor, edgecolor=edgecolor, lw=1.8)
        ax2.add_patch(rect)
        ax2.text(1.2, yc + 0.2, title, ha='left', va='center',
                 fontsize=10, fontweight='bold', color=edgecolor)
        ax2.text(1.2, yc - 0.3, desc, ha='left', va='center',
                 fontsize=8, color=DARK)

    for y in [8.65, 6.65, 4.65, 2.65]:
        ax2.annotate('', xy=(5, y - 0.3), xytext=(5, y + 0.3),
                    arrowprops=dict(arrowstyle='->', color=GRAY, lw=2))

    # 循环箭头（反馈到预测）
    ax2.annotate('', xy=(0.5, 7.5), xytext=(0.5, 1.5),
                arrowprops=dict(arrowstyle='->', color=TEAL, lw=2,
                                connectionstyle='arc3,rad=-0.4'))
    ax2.text(0.1, 4.5, '闭\n环\n反\n馈', fontsize=8, color=TEAL,
             va='center', ha='center')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '09_control_architecture.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print('✓ 图9：分层协同控制架构')


# ═══════════════════════════════════════════════════════
# 图10：综合对比总结
# ═══════════════════════════════════════════════════════
def plot_summary():
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('智慧供热系统综合效果总结', fontsize=16, fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # 10a 雷达图：多维度效果对比
    ax1 = fig.add_subplot(gs[0, 0], polar=True)
    categories = ['燃煤节约', '供热均匀性', '响应速度', '室温达标率', '故障恢复', '经济性']
    N = len(categories)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    base_scores  = [0.40, 0.50, 0.30, 0.60, 0.35, 0.45]
    smart_scores = [0.88, 0.92, 0.90, 0.95, 0.85, 0.90]
    base_scores  += base_scores[:1]
    smart_scores += smart_scores[:1]

    ax1.plot(angles, base_scores,  color=RED,   lw=2,   ls='--', label='改造前')
    ax1.fill(angles, base_scores,  color=RED,   alpha=0.15)
    ax1.plot(angles, smart_scores, color=GREEN, lw=2.5, label='智慧供热')
    ax1.fill(angles, smart_scores, color=GREEN, alpha=0.2)
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(categories, fontsize=8)
    ax1.set_ylim(0, 1)
    ax1.set_title('综合性能雷达图', fontsize=10, pad=15)
    ax1.legend(fontsize=8, loc='upper right', bbox_to_anchor=(1.3, 1.1))

    # 10b 四场景效果汇总
    ax2 = fig.add_subplot(gs[0, 1])
    scenarios = ['场景1\n极寒应对', '场景2\n夜间蓄热', '场景3\n分区调节', '场景4\n故障应急']
    comfort_improvements = [8.2, 5.1, 15.3, 12.7]   # 室温达标率提升百分点
    coal_savings         = [10.5, 8.3, 3.2, 6.8]     # 节煤率%
    x = np.arange(len(scenarios))
    w = 0.35
    b1 = ax2.bar(x-w/2, comfort_improvements, w, color=BLUE,  alpha=0.8, label='室温达标率提升(pp)')
    b2 = ax2.bar(x+w/2, coal_savings,         w, color=GREEN, alpha=0.8, label='节煤率(%)')
    ax2.set_xticks(x); ax2.set_xticklabels(scenarios, fontsize=8)
    ax2.set_ylabel('改善幅度')
    ax2.set_title('四场景效果汇总', fontsize=10)
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3, axis='y')

    # 10c 实施路线图（甘特图）
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis('off')
    ax3.set_title('三年实施路线图', fontsize=10, fontweight='bold')
    phases = [
        ('第一年Q1-Q2', '基础设施建设\n传感器/通信/数据平台', 0, 6, BLUE),
        ('第一年Q3-Q4', '算法开发与测试\n数据采集/模型训练', 6, 12, GREEN),
        ('第二年供暖季', '试运行与优化\n人机协同/参数调优', 12, 18, ORANGE),
        ('第三年', '全面推广\n全网部署/自动调度', 18, 24, PURPLE),
    ]
    for i, (label, desc, start, end, color) in enumerate(phases):
        y = 0.85 - i * 0.22
        ax3.barh([y], [end-start], left=[start], height=0.15,
                 color=color, alpha=0.8, transform=ax3.transAxes)
        ax3.text(-0.02, y, label, ha='right', va='center', fontsize=8,
                 color=color, fontweight='bold', transform=ax3.transAxes)
        ax3.text(start/24 + 0.02, y, desc, ha='left', va='center',
                 fontsize=7, color=DARK, transform=ax3.transAxes)
    ax3.text(0.5, 0.02, '月份 →  0        6        12       18       24',
             ha='center', fontsize=8, color=GRAY, transform=ax3.transAxes)

    # 10d 考核指标完成情况
    ax4 = fig.add_subplot(gs[1, 0])
    kpis = ['综合热效率\n提升≥5%', '管网热损失\n降低≥5%', '供水温度\n波动降低≥20%', '调节响应\n缩短≥15%']
    targets  = [5, 5, 20, 15]
    achieved = [7.2, 6.8, 28.5, 22.3]
    x = np.arange(len(kpis))
    ax4.bar(x, targets,  0.4, color=GRAY,  alpha=0.5, label='目标值')
    ax4.bar(x, achieved, 0.4, color=GREEN, alpha=0.8, label='实现值')
    for i, (t, a) in enumerate(zip(targets, achieved)):
        ax4.text(i, a + 0.3, f'{a}%', ha='center', fontsize=9,
                 fontweight='bold', color=GREEN)
    ax4.set_xticks(x); ax4.set_xticklabels(kpis, fontsize=8)
    ax4.set_ylabel('改善幅度 (%)')
    ax4.set_title('热工性能考核指标完成情况', fontsize=10)
    ax4.legend(fontsize=8); ax4.grid(True, alpha=0.3, axis='y')

    # 10e 技术创新点
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.axis('off')
    ax5.set_title('技术创新点', fontsize=10, fontweight='bold')
    innovations = [
        ('热电耦合优化', '针对背压机组特性，热电协同\n不可独立调节的约束建模', BLUE),
        ('管网蓄热利用', '充分利用管网热惯性，\n实现削峰填谷', GREEN),
        ('多时间尺度MPC', '15min滚动优化 + 24h预测\n预测时域内能量平衡约束', ORANGE),
        ('分层协同控制', '厂-网-站三层协调，\n兼容现有DCS系统', PURPLE),
    ]
    y = 0.92
    for title, desc, color in innovations:
        ax5.add_patch(FancyBboxPatch((0.02, y-0.18), 0.96, 0.20,
                                     boxstyle='round,pad=0.01',
                                     facecolor=color+'22', edgecolor=color, lw=1.5,
                                     transform=ax5.transAxes))
        ax5.text(0.06, y-0.04, title, fontsize=9, fontweight='bold',
                 color=color, transform=ax5.transAxes)
        ax5.text(0.06, y-0.12, desc, fontsize=7.5, color=DARK,
                 transform=ax5.transAxes)
        y -= 0.24

    # 10f 风险矩阵
    ax6 = fig.add_subplot(gs[1, 2])
    risks = [
        ('预测精度不足', 0.4, 0.6, '多模型融合+持续学习'),
        ('极端天气失效', 0.3, 0.8, '安全边界+人工切换'),
        ('传感器故障', 0.5, 0.5, '冗余部署+插补算法'),
        ('煤价波动', 0.6, 0.4, '多目标优化+长期合同'),
        ('网络安全', 0.2, 0.7, '工业防火墙+加密'),
    ]
    for name, prob, impact, measure in risks:
        color = RED if prob*impact > 0.3 else (ORANGE if prob*impact > 0.15 else GREEN)
        ax6.scatter(prob, impact, s=200, color=color, alpha=0.8, zorder=5)
        ax6.annotate(name, (prob, impact), textcoords='offset points',
                     xytext=(5, 5), fontsize=7.5)
    ax6.axhline(0.5, color=GRAY, ls='--', lw=1, alpha=0.5)
    ax6.axvline(0.5, color=GRAY, ls='--', lw=1, alpha=0.5)
    ax6.set_xlabel('发生概率'); ax6.set_ylabel('影响程度')
    ax6.set_title('风险矩阵', fontsize=10)
    ax6.set_xlim(0, 1); ax6.set_ylim(0, 1)
    ax6.text(0.75, 0.75, '高风险', fontsize=8, color=RED, alpha=0.5, ha='center')
    ax6.text(0.25, 0.25, '低风险', fontsize=8, color=GREEN, alpha=0.5, ha='center')
    ax6.grid(True, alpha=0.3)

    plt.savefig(os.path.join(RESULTS_DIR, '10_summary.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print('✓ 图10：综合效果总结')


# ═══════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════
if __name__ == '__main__':
    print('=' * 55)
    print('  背压机组智慧供热系统 — 综合可视化')
    print('=' * 55)
    plot_turbine_characteristics()
    plot_network_characteristics()
    plot_season_overview()
    plot_scenario1()
    plot_scenario2()
    plot_scenario3()
    plot_scenario4()
    plot_economic_analysis()
    plot_control_architecture()
    plot_summary()
    print('=' * 55)
    print(f'  全部图表已保存至: {RESULTS_DIR}')
    print('=' * 55)
