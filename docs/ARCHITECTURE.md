# 架构与核心设计 · 露营营地搜索精排与地貌多样性天气时效重排 (`camp_site_rank`)

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| `campsite_attr_pack` | 营地海拔/水源/供电/标签与气象序列特征打包、混长拼批掩码不变性及空候选安全 | `src/camp_site_rank/campsite_attr_pack/contracts.py` `src/camp_site_rank/campsite_attr_pack/feature_packer.py` `src/camp_site_rank/campsite_attr_pack/service.py` | `tests/test_campsite_attr_pack.py` |
| `trip_score_calibrator` | 预订意愿精排打分、数值稳定 Softmax/LogSumExp、温度缩放概率校准与低置信拒识 | `src/camp_site_rank/trip_score_calibrator/contracts.py` `src/camp_site_rank/trip_score_calibrator/probability_engine.py` `src/camp_site_rank/trip_score_calibrator/service.py` | `tests/test_trip_score_calibrator.py` |
| `rain_hazard_decay` | 降雨/阵风预警指数半衰期时效衰减、暴雨凸性惩罚与临期空闲营位稀缺加权曲线 | `src/camp_site_rank/rain_hazard_decay/contracts.py` `src/camp_site_rank/rain_hazard_decay/weather_decay.py` `src/camp_site_rank/rain_hazard_decay/service.py` | `tests/test_rain_hazard_decay.py` |
| `terrain_diversity_opt` | 多路异构召回通道逐路标准化校准融合与五类地貌滑动窗多样性打散重排 | `src/camp_site_rank/terrain_diversity_opt/contracts.py` `src/camp_site_rank/terrain_diversity_opt/diversity_solver.py` `src/camp_site_rank/terrain_diversity_opt/service.py` | `tests/test_terrain_diversity_opt.py` |
| `pitch_vacancy_guard` | SQLite WAL 营位余量与气象预警版本 CAS 乐观锁维护及多规则优先级冲突硬裁决 | `src/camp_site_rank/pitch_vacancy_guard/contracts.py` `src/camp_site_rank/pitch_vacancy_guard/vacancy_arbiter.py` `src/camp_site_rank/pitch_vacancy_guard/service.py` | `tests/test_pitch_vacancy_guard.py` |
| `weekend_exposure_cap` | 周末热门营地曝光硬频控/软限流、带容量重分配的最大余额法地貌配额精确守恒，以及爆款触顶后按四位三地貌滑动窗契约的终排重组装 | `src/camp_site_rank/weekend_exposure_cap/contracts.py` `src/camp_site_rank/weekend_exposure_cap/quota_allocator.py` `src/camp_site_rank/weekend_exposure_cap/service.py` | `tests/test_weekend_exposure_cap.py` |
| `camp_decision_journal` | 终排与气象拦截 8 项不变量核验（含实发位次窗口多样性与配额逐项对账）、WAL 审计台账落盘与原子 JSON 导出及哈希验真 | `src/camp_site_rank/camp_decision_journal/contracts.py` `src/camp_site_rank/camp_decision_journal/journal_auditor.py` `src/camp_site_rank/camp_decision_journal/service.py` | `tests/test_camp_decision_journal.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | 并发更新营地余量与气象预警时后写覆盖导致丢更新：在 SQLite WAL 事务内校验 `WHERE site_id = ? AND version = ?`，过期版本抛出 `VersionConflictError` 并回滚 | `src/camp_site_rank/pitch_vacancy_guard/vacancy_arbiter.py:235` `src/camp_site_rank/core/camp_wal_store.py:249` | `tests/test_pitch_vacancy_guard.py::TestPitchVacancyGuard::test_optimistic_cas_rejects_stale_version_update` |
| INV-02 | 地貌配额按比例直接四舍五入或截断造成总槽位漂移：采用容量约束水填 + 最大余额法（Hamilton Apportionment）与确定性字典序破平，确保配额总和严格等于有效目标槽位 | `src/camp_site_rank/weekend_exposure_cap/quota_allocator.py:28` | `tests/test_weekend_exposure_cap.py::TestWeekendExposureCap::test_largest_remainder_conserves_exact_slot_sum_where_naive_round_fails` |
| INV-03 | 推广加权规则与红警封园/零余位规则并存时错误放行危险营地：强制静态安全优先序 `HARD_CLOSURE > HAZARD_RESTRICT > INVENTORY_EXHAUSTED > SOFT_ADVISORY > PROMO_BOOST`，硬拦截时清零推广增量并记录冲突轨迹 | `src/camp_site_rank/pitch_vacancy_guard/vacancy_arbiter.py:65` | `tests/test_pitch_vacancy_guard.py::TestPitchVacancyGuard::test_hard_closure_overrides_vip_promo_boost` |
| INV-04 | 极端正负 Logits 直接 `exp(z)` 引发浮点溢出或 `NaN` 传播：在 Softmax 与 Log-Sum-Exp 中执行最大值平移 `z_i - max(z)` 与指数下界截断，确保概率有限且和严格为 1 | `src/camp_site_rank/trip_score_calibrator/probability_engine.py:37` | `tests/test_trip_score_calibrator.py::TestTripScoreCalibrator::test_extreme_positive_and_negative_logits_stay_finite` |
| INV-05 | 混长标签序列与气象预报拼批补零污染短序列均值与范数：对变长标签与预报序列构造显式布尔掩码，特征归约严格使用 `_masked_mean` 过滤补齐位，保证单条与拼批误差 ≤1e-9 | `src/camp_site_rank/campsite_attr_pack/feature_packer.py:96` `src/camp_site_rank/campsite_attr_pack/feature_packer.py:248` | `tests/test_campsite_attr_pack.py::TestCampsiteAttrPack::test_single_vs_mixed_length_batch_invariance` |
| INV-06 | 未校准尖锐 Logits 虚报高置信度，将低质量冷启动营地硬塞入榜单：应用温度缩放 `T > 0` 校准三档预订概率与归一化香农熵，低于阈值或高熵候选显式路由至 `ABSTAIN` 并记录拒识原因 | `src/camp_site_rank/trip_score_calibrator/probability_engine.py:154` | `tests/test_trip_score_calibrator.py::TestTripScoreCalibrator::test_weak_candidate_routed_to_abstain` |
| INV-07 | 多路异构召回分值量纲不一（如编辑分 0–100 对比概率 0–1）直接加权导致大数值通道淹没精排分：融合前按请求内各通道分布执行 Z-Score + Sigmoid 逐路标准化（常量通道安全归约到 0.5），再按配置权重合成基线分 | `src/camp_site_rank/terrain_diversity_opt/diversity_solver.py:35` | `tests/test_terrain_diversity_opt.py::TestTerrainDiversityOpt::test_calibrated_fusion_prevents_large_scale_channel_domination` |
| INV-08 | 空候选列表、空标签、零总营位或 `NaN`/`Inf` 脏气象数据触发除零或异常：入口显式识别空批次并返回结构化空契约；各数值字段经过有限性校验、范围夹紧与零分母防护，全链路不产生 `NaN` | `src/camp_site_rank/campsite_attr_pack/feature_packer.py:175` | `tests/test_campsite_attr_pack.py::TestCampsiteAttrPack::test_empty_candidate_batch_returns_safe_contract` |
