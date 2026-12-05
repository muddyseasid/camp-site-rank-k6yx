# 契约规范与算法设计 (`camp_site_rank`)

## 1. 数据流与模块依赖拓扑（DAG）

```text
core.camp_wal_store (SQLite WAL + 原子 JSON 导出)
  ├── M1 campsite_attr_pack      (特征清洗、掩码拼批不变性)
  ├── M5 pitch_vacancy_guard     (WAL 乐观锁余量/预警版本 + 规则冲突硬裁决)
  ├── M2 trip_score_calibrator   (依赖 M1.contracts：稳定 Softmax、温度校准、拒识)
  ├── M3 rain_hazard_decay       (依赖 M1.contracts, M5.contracts：降雨阵风半衰期衰减 + 临期余位加权)
  ├── M4 terrain_diversity_opt   (依赖 M1/M2/M3/M5.contracts：多路异构分校准 + 地貌滑动窗打散)
  ├── M6 weekend_exposure_cap    (依赖 M4/M5.contracts：热门频控 + 最大余额法地貌配额守恒 + 限流后滑动窗终排重组装)
  └── M7 camp_decision_journal   (依赖 M6/M5.contracts, core：8 项不变量核验（含终排实发位次窗口对账）+ WAL 落盘 + 原子导出)
```

跨模块导入严格限制在 `__init__.py`、`contracts.py` 与 `service.py`，禁止跨子包直接导入内部算法实现文件。

## 2. 核心配置契约 (`configs/campsite_rank_policy.json`)

| 配置节点 | 关键字段 | 含义 |
| :--- | :--- | :--- |
| `feature_packing` | `altitude_norm_min_m`, `altitude_norm_max_m`, `max_tag_vocab`, `default_altitude_m` | 海拔归一化边界、有效设施标签词表与缺测回退值 |
| `calibration` | `temperature`, `abstain_prob_threshold`, `max_normalized_entropy`, `feature_weights`, `bias` | 温度缩放参数、拒识置信度下限、归一化熵上限与线性权重 |
| `weather_decay` | `rain_half_life_hours`, `wind_half_life_hours`, `severe_rain_mm_per_hr`, `near_term_horizon_hours`, `near_term_urgency_boost_cap` | 降雨/阵风半衰期、强降水参考阈值、48 小时临期窗口与稀缺加权上限 |
| `terrain_diversity` | `supported_terrains`, `window_size`, `min_distinct_per_window`, `max_consecutive_same_terrain`, `mmr_novelty_weight`, `channel_weights` | 支持地貌集合、滑动窗长度、窗内最少地貌数、连出上限与多路融合权重 |
| `exposure_quota` | `default_page_slots`, `weekend_site_impression_cap`, `soft_throttle_ratio`, `terrain_target_shares` | 终排目标槽位、热门营地周末曝光硬上限、软限流阈值与地貌目标占比 |
| `hazard_rules` | `priority_order`, `red_alert_rain_mm`, `red_alert_wind_mps` | 多规则裁决优先序与气象自动红警触发阈值 |

## 3. 关键数学与算法规范

### 3.1 掩码归约与混长拼批不变性（M1）

对批内最大标签长度 $L_{\max}$ 与最大预报时步 $H_{\max}$，每个候选营地构造显式布尔掩码 $m_i \in \{0, 1\}^{L_{\max}}$，设施均值与干燥度归约定义为：

$$\bar{x}_i = \frac{\sum_{t=1}^{L_{\max}} m_{i,t} x_{i,t}}{\sum_{t=1}^{L_{\max}} m_{i,t}}$$

当分母为 0 时直接返回确定性回退值（`0.0` 或默认干燥度 `0.72`），保证补零位对单条特征与 L2 范数贡献恒为 0。

### 3.2 数值稳定 Softmax 与温度校准拒识（M2）

给定温度 $T > 0$ 与原始 Logits $z = (z_1, \dots, z_K)$，令 $s_k = z_k / T$、$s_{\max} = \max_k s_k$：

$$p_k(T) = \frac{\exp(\max(-700, s_k - s_{\max}))}{\sum_{j=1}^K \exp(\max(-700, s_j - s_{\max}))}$$

归一化香农熵为 $H_{\text{norm}} = -\frac{1}{\ln K}\sum_{k=1}^K p_k \ln p_k \in [0, 1]$。当预订概率低于 `abstain_prob_threshold`、归一化熵高于 `max_normalized_entropy` 或低意图概率占主导时，输出 `decision = "ABSTAIN"`。

### 3.3 降雨/阵风半衰期衰减与临期余位加权（M3）

第 $t$ 小时预报权重按半衰期 $h_{1/2}$ 衰减：$w(t) = \exp(-\ln 2 \cdot t / h_{1/2})$。对每小时雨量 $r_t$，先归一化 $u_t = \min(1, r_t / R_{\text{severe}})$ 再施加凸性惩罚 $0.6 u_t + 0.4 u_t^{1.65}$。当营地未被硬拦截、剩余营位 $v \ge 1$ 且距离入住小时数 $\Delta h \le 48$ 时，按稀缺度与晴好天气门控计算临期加权：

$$B = B_{\max} \cdot \exp\left(-\frac{\Delta h}{0.55 \cdot 48}\right) \cdot S(v) \cdot \max(0, 1 - 1.45 P_{\text{rain}})$$

### 3.4 多路异构分值校准与地貌滑动窗重排（M4）

对每个召回通道 $c$ 的请求内样本序列 $\{x_{c,i}\}$，计算均值 $\mu_c$ 与标准差 $\sigma_c$；若 $\sigma_c < 10^{-9}$ 则置为 $0.5$，否则映射为 $\tilde{x}_{c,i} = \sigma((x_{c,i} - \mu_c) / \sigma_c)$ 后再按归一化通道权重线性融合。随后以贪心滑动窗策略构造终排候选序：优先满足 `max_consecutive_same_terrain <= 1` 与窗口内至少 `min_distinct_per_window` 类地貌，结合新颖度奖励提升未出现地貌排序。

### 3.5 WAL 乐观锁与多规则冲突硬裁决（M5）

- 规则优先级固定为 `HARD_CLOSURE > HAZARD_RESTRICT > INVENTORY_EXHAUSTED > SOFT_ADVISORY > PROMO_BOOST`。一旦命中前三类阻断规则，立即将 `hard_blocked = True` 并将 `promo_delta` 清零。
- 状态更新采用 SQLite WAL `BEGIN IMMEDIATE` 事务内 `WHERE site_id = ? AND version = ?` 条件更新，行计数不为 1 时回滚并抛出 `VersionConflictError`。

### 3.6 最大余额法地貌配额守恒（M6）

对有效可用地貌集合执行容量上限水填（Water-filling）与最大余额法（Hamilton Apportionment）：任何地貌当理论配额达到可用候选上限时先锁定上限并将剩余槽位重分配给其余地貌，其余地貌先取下整，再按小数余额降序、目标占比降序、地貌名字典序依次补齐余数槽位，确保 $\sum_g q_g = \min(N_{\text{req}}, \sum_g A_g)$ 严格成立。

曝光硬限流截去爆款营地后，限流前的 M4 精排位次结论立即失效。M6 在配额固定后从限流后合格池整体重组终排：以带记忆化的回溯前瞻（按地貌计数 + 滑动窗尾前缀去重，共享节点预算）证明每一步选择都存在满足全部窗口约束的完整延续，优先取限流后曝光分最高的候选；预算耗尽或残余多重集在数学上不可行时，确定性退化为最多剩余地貌交错（仍保证尽量不相邻重复）。终排必须重新满足与 M4 相同的滑动窗契约（窗长 4、窗内至少 3 类地貌、连出上限 1），且任何地貌实发名额严格等于其 Hamilton 配额。重组仅重排，不新增或剔除候选。

### 3.7 终排实发位次对账（M7 新增第 8 项不变量）

审计器不采信 M6 自报指标，而是按 `final_slots` 的实发位次独立重算：(1) `final_rank` 必须从 1 连续无断层；(2) 对每个闭合滑动窗按 M4/M6 同口径重算连出与最少地貌数——非终窗以"窗前缀 ∪ 窗后未来位次"为可达集合确定下限，终窗无未来位次可修复，直接按配置下限（受整页地貌数约束）判定；(3) 重算的 `observed_max_consecutive`、`observed_min_window_distinct` 与 `window_diversity_satisfied` 必须与计划上报值逐项一致。任一不满足则 `final_position_window_reconciliation` 失败并在审计台账中记录违例窗口。

## 4. SQLite WAL 表结构

- `global_edition(edition_key PRIMARY KEY, edition_num INTEGER, updated_at TEXT)`
- `pitch_inventory_state(site_id PRIMARY KEY, terrain TEXT, total_pitches INTEGER, vacant_pitches INTEGER, alert_level TEXT, alert_reason TEXT, active_rules_json TEXT, version INTEGER, updated_at TEXT)`
- `camp_decision_journal(journal_id PRIMARY KEY, request_id TEXT, state_edition INTEGER, selected_count INTEGER, blocked_count INTEGER, abstained_count INTEGER, invariants_passed INTEGER, payload_json TEXT, created_at TEXT)`

## 5. HTTP API 契约

- 所有请求与响应均使用 `application/json; charset=utf-8`。
- `POST /api/v1/vacancy-guard/update` 在 `expected_version` 过期时返回 `409 Conflict` 与 `{"error": "version_conflict", "site_id": ..., "expected_version": ..., "actual_version": ...}`。
- `POST /api/v1/rank` 返回完整的 `pack_summary`、`calibration`、`weather_decay`、`terrain_diversity`、`exposure_plan` 与 `decision_journal` 字段。
