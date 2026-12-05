# 系统设计文档 · 露营营地搜索精排与地貌多样性天气时效重排（`camp_site_rank`）

## 1. 系统定位与架构概览

- 领域方向：`AI/ML - 搜索与推荐`
- 项目定位：周末露营检索候选营地精排、气象时效衰减、地貌多样性重排、WAL 状态版本传播与配额守恒后端引擎
- 依赖约束：Python 3.11 纯标准库（零第三方依赖），无 Web 页面，提供 CLI 与 `ThreadingHTTPServer` JSON API
- **业务对象与输出**：对象：周末露营检索候选营地与营位余量降雨预警窗口；结果：受地貌配额约束、天气衰减去偏与临期余位优先的营地终排
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| `campsite_attr_pack` | 营地海拔/水源/供电/标签与气象序列特征打包、混长拼批掩码不变性及空候选安全 | 模块门面 `service.py` | `src/camp_site_rank/campsite_attr_pack/contracts.py` `src/camp_site_rank/campsite_attr_pack/feature_packer.py` `src/camp_site_rank/campsite_attr_pack/service.py` | `tests/test_campsite_attr_pack.py` |
| `trip_score_calibrator` | 预订意愿精排打分、数值稳定 Softmax/LogSumExp、温度缩放概率校准与低置信拒识 | 模块门面 `service.py` | `src/camp_site_rank/trip_score_calibrator/contracts.py` `src/camp_site_rank/trip_score_calibrator/probability_engine.py` `src/camp_site_rank/trip_score_calibrator/service.py` | `tests/test_trip_score_calibrator.py` |
| `rain_hazard_decay` | 降雨/阵风预警指数半衰期时效衰减、暴雨凸性惩罚与临期空闲营位稀缺加权曲线 | 模块门面 `service.py` | `src/camp_site_rank/rain_hazard_decay/contracts.py` `src/camp_site_rank/rain_hazard_decay/weather_decay.py` `src/camp_site_rank/rain_hazard_decay/service.py` | `tests/test_rain_hazard_decay.py` |
| `terrain_diversity_opt` | 多路异构召回通道逐路标准化校准融合与五类地貌滑动窗多样性打散重排 | 模块门面 `service.py` | `src/camp_site_rank/terrain_diversity_opt/contracts.py` `src/camp_site_rank/terrain_diversity_opt/diversity_solver.py` `src/camp_site_rank/terrain_diversity_opt/service.py` | `tests/test_terrain_diversity_opt.py` |
| `pitch_vacancy_guard` | SQLite WAL 营位余量与气象预警版本 CAS 乐观锁维护及多规则优先级冲突硬裁决 | 模块门面 `service.py` | `src/camp_site_rank/pitch_vacancy_guard/contracts.py` `src/camp_site_rank/pitch_vacancy_guard/vacancy_arbiter.py` `src/camp_site_rank/pitch_vacancy_guard/service.py` | `tests/test_pitch_vacancy_guard.py` |
| `weekend_exposure_cap` | 周末热门营地曝光硬频控/软限流、带容量重分配的最大余额法地貌配额精确守恒，以及限流后按滑动窗契约（四位三地貌、连出≤1）重组终排 | 模块门面 `service.py` | `src/camp_site_rank/weekend_exposure_cap/contracts.py` `src/camp_site_rank/weekend_exposure_cap/quota_allocator.py` `src/camp_site_rank/weekend_exposure_cap/service.py` | `tests/test_weekend_exposure_cap.py` |
| `camp_decision_journal` | 终排与气象拦截 8 项不变量核验（含按实发位次独立重算的窗口多样性对账）、WAL 审计台账落盘与原子 JSON 导出及哈希验真 | 模块门面 `service.py` | `src/camp_site_rank/camp_decision_journal/contracts.py` `src/camp_site_rank/camp_decision_journal/journal_auditor.py` `src/camp_site_rank/camp_decision_journal/service.py` | `tests/test_camp_decision_journal.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 规则优先级冲突仲裁 | 并发更新营地余量与气象预警时后写覆盖导致丢更新 | 在 SQLite WAL 事务内校验 `WHERE site_id = ? AND version = ?`，过期版本抛出 `VersionConflictError` 并回滚 | `src/camp_site_rank/pitch_vacancy_guard/vacancy_arbiter.py:235` `src/camp_site_rank/core/camp_wal_store.py:249` | `tests/test_pitch_vacancy_guard.py::TestPitchVacancyGuard::test_optimistic_cas_rejects_stale_version_update` |
| 离散配额舍入守恒分配 | 地貌配额按比例直接四舍五入或截断造成总槽位漂移 | 采用容量约束水填 + 最大余额法（Hamilton Apportionment）与确定性字典序破平，确保配额总和严格等于有效目标槽位 | `src/camp_site_rank/weekend_exposure_cap/quota_allocator.py:28` | `tests/test_weekend_exposure_cap.py::TestWeekendExposureCap::test_largest_remainder_conserves_exact_slot_sum_where_naive_round_fails` |
| 限流后终排窗口多样性失效 | 硬限流截去爆款后，沿用限流前精排位次会让高分同地貌营地占据前排，出现仅含 2 类地貌的四位窗口，曝光进一步集中 | 限流前结论作废，M6 在固定 Hamilton 配额后从限流后合格池以回溯前瞻重组终排：每步仅保留存在完整合法延续的候选，保证四位三地貌与连出≤1；节点预算耗尽或配额数学不可行时退化为最多剩余地貌交错并诚实上报 `window_diversity_satisfied` | `src/camp_site_rank/weekend_exposure_cap/quota_allocator.py` | `tests/test_weekend_exposure_cap.py::TestWeekendExposureCap::test_post_cap_final_ordering_re_satisfies_four_slot_three_terrain_window` |
| 终排审计自报指标失真 | 终排计划若错报窗口指标或位次断层，下游无法察觉多样性已被破坏 | M7 第 8 项不变量按实发位次独立重算连出、各窗最少地貌与位次连续性，并与计划上报值逐项对账，篡改窗口或断层位次均被拦截 | `src/camp_site_rank/camp_decision_journal/journal_auditor.py` | `tests/test_camp_decision_journal.py::TestCampDecisionJournal::test_invariant_catches_final_window_diversity_violation` |
| 并发更新乐观锁冲突拦截 | 推广加权规则与红警封园/零余位规则并存时错误放行危险营地 | 强制静态安全优先序 `HARD_CLOSURE > HAZARD_RESTRICT > INVENTORY_EXHAUSTED > SOFT_ADVISORY > PROMO_BOOST`，硬拦截时清零推广增量并记录冲突轨迹 | `src/camp_site_rank/pitch_vacancy_guard/vacancy_arbiter.py:65` | `tests/test_pitch_vacancy_guard.py::TestPitchVacancyGuard::test_hard_closure_overrides_vip_promo_boost` |
| 极端得分数值溢出稳定性 | 极端正负 Logits 直接 `exp(z)` 引发浮点溢出或 `NaN` 传播 | 在 Softmax 与 Log-Sum-Exp 中执行最大值平移 `z_i - max(z)` 与指数下界截断，确保概率有限且和严格为 1 | `src/camp_site_rank/trip_score_calibrator/probability_engine.py:37` | `tests/test_trip_score_calibrator.py::TestTripScoreCalibrator::test_extreme_positive_and_negative_logits_stay_finite` |
| 空集与零正样本安全评测 | 混长标签序列与气象预报拼批补零污染短序列均值与范数 | 对变长标签与预报序列构造显式布尔掩码，特征归约严格使用 `_masked_mean` 过滤补齐位，保证单条与拼批误差 ≤1e-9 | `src/camp_site_rank/campsite_attr_pack/feature_packer.py:96` `src/camp_site_rank/campsite_attr_pack/feature_packer.py:248` | `tests/test_campsite_attr_pack.py::TestCampsiteAttrPack::test_single_vs_mixed_length_batch_invariance` |
| 置信度校准与分布外拒识 | 未校准尖锐 Logits 虚报高置信度，将低质量冷启动营地硬塞入榜单 | 应用温度缩放 `T > 0` 校准三档预订概率与归一化香农熵，低于阈值或高熵候选显式路由至 `ABSTAIN` 并记录拒识原因 | `src/camp_site_rank/trip_score_calibrator/probability_engine.py:154` | `tests/test_trip_score_calibrator.py::TestTripScoreCalibrator::test_weak_candidate_routed_to_abstain` |
| 多路异构分数融合与位置纠偏 | 多路异构召回分值量纲不一（如编辑分 0–100 对比概率 0–1）直接加权导致大数值通道淹没精排分 | 融合前按请求内各通道分布执行 Z-Score + Sigmoid 逐路标准化（常量通道安全归约到 0.5），再按配置权重合成基线分 | `src/camp_site_rank/terrain_diversity_opt/diversity_solver.py:35` | `tests/test_terrain_diversity_opt.py::TestTerrainDiversityOpt::test_calibrated_fusion_prevents_large_scale_channel_domination` |
| 单条与拼批推理结果一致性 | 空候选列表、空标签、零总营位或 `NaN`/`Inf` 脏气象数据触发除零或异常 | 入口显式识别空批次并返回结构化空契约；各数值字段经过有限性校验、范围夹紧与零分母防护，全链路不产生 `NaN` | `src/camp_site_rank/campsite_attr_pack/feature_packer.py:175` | `tests/test_campsite_attr_pack.py::TestCampsiteAttrPack::test_empty_candidate_batch_returns_safe_contract` |

## 4. 核心不变式与一致性约束

- **版本与缓存一致性**：每次策略、词典、特征契约或权限配置发生发布或回滚，均生成确定性配置指纹并同步失效关联子系统缓存。
- **并发写原子性**：所有状态切换均在 SQLite WAL 事务内执行版本校验与原子落盘，过期提交直接拒绝并保留错误码。
- **数值与边界稳定性**：概率归一化、方差归约与空集指标计算均经过极端值保护，确保无 `NaN` / `Inf` 或除零异常。

## 5. 运行边界与非目标范围

- 本系统定位为单机离线自足的检索/推荐核心引擎（CLI + 标准库 HTTP 服务），不依赖外部消息队列、分布式向量库或第三方 Python 运行时包。
- 持久化状态默认写入本地 SQLite WAL 数据库与原子 JSON 快照文件；容器部署支持纯标准库跨架构（`arm64` / `amd64`）无网运行。
