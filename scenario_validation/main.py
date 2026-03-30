"""
主程序：运行所有四个场景的验证
"""
import sys
import os

# 导入四个场景
from scenarios.scenario1_extreme_cold import ExtremeColdScenario
from scenarios.scenario2_night_valley import NightValleyScenario
from scenarios.scenario3_user_imbalance import UserImbalanceScenario
from scenarios.scenario4_equipment_fault import EquipmentFaultScenario


def main():
    print("\n" + "="*70)
    print("智慧供热典型场景验证演示")
    print("基于模型预测控制（MPC）技术")
    print("="*70)

    # 运行四个场景
    scenarios = [
        ExtremeColdScenario(),
        NightValleyScenario(),
        UserImbalanceScenario(),
        EquipmentFaultScenario()
    ]

    all_results = []

    for i, scenario in enumerate(scenarios, 1):
        print(f"\n\n{'#'*70}")
        print(f"# 场景 {i}/4")
        print(f"{'#'*70}")

        results = scenario.run_simulation()
        all_results.append(results)

    # 生成总结报告
    print("\n\n" + "="*70)
    print("验证总结")
    print("="*70)

    print("\n场景1：极寒天气应对")
    print(f"  • 节省燃料: {all_results[0]['fuel_saving']:.2f}%")
    print(f"  • 舒适度改善: {all_results[0]['comfort_improvement']:.2f}%")
    print(f"  • MPC优势: 提前预测，逐步提升温度，利用管网蓄热")

    print("\n场景2：夜间低谷调节")
    print(f"  • 成本节约: {all_results[1]['cost_saving']:.2f}%")
    print(f"  • MPC优势: 考虑分时电价，低谷时段向管网充热")

    print("\n场景3：用户侧不平衡")
    print(f"  • 舒适度改善: {all_results[2]['comfort_improvement']:.2f}%")
    print(f"  • MPC优势: 分区控制，精细化调节，平衡各区域温度")

    print("\n场景4：设备故障应急")
    print(f"  • 供热不足减少: {all_results[3]['shortage_reduction']:.2f}%")
    print(f"  • MPC优势: 快速响应故障，自动调整设备出力")

    print("\n" + "="*70)
    print("MPC技术核心优势总结")
    print("="*70)
    print("""
1. 预测能力：基于模型预测未来状态，提前采取行动
2. 优化决策：在预测时域内求解最优控制序列
3. 约束处理：满足设备、管网、用户侧的各种约束
4. 滚动优化：不断根据最新信息更新控制策略
5. 多目标平衡：同时考虑经济性、舒适度、平滑性等多个目标
    """)

    print("\n所有场景验证结果已保存到 results/ 目录")
    print("详细的MPC技术报告请查看 MPC技术使用报告.md")


if __name__ == '__main__':
    main()
