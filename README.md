> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 露营营地搜索精排与地貌多样性天气时效重排 (`camp_site_rank`)

面向周末露营检索场景的纯 Python 3.11 标准库后端精排与重排引擎。系统接收周末露营候选营地（海拔、水源、供电、设施标签、24 小时降雨与大风预报、多路召回原始分、营位余量与气象规则），在 SQLite WAL 乐观锁状态版本驱动下，依次完成特征打包、预订意愿概率校准、天气时效衰减与临期余位加权、多路异构分值校准与地貌滑动窗打散、周末热门频控与最大余额法地貌配额守恒分配，并输出经过不变量核验的终排结果与原子 JSON 审计台账。

## 核心能力与模块架构

系统按严格无环依赖（DAG）切分为 7 个物理独立领域子包，模块间仅经公开契约（`contracts.py`）与服务门面（`service.py`）交互：

1. **`campsite_attr_pack`（M1）**：营地海拔舒适度、供水供电、设施标签与小时级气象序列特征打包；严格执行掩码归约，保证单条推理与混长拼批推理结果完全一致，并安全处理空候选集、空序列及非有限脏值。
2. **`trip_score_calibrator`（M2）**：预订意愿精排打分、平移不变数值稳定 Softmax / Log-Sum-Exp、温度缩放概率校准（含 ECE/Brier 指标与网格温度拟合）及低置信/高熵拒识分流（`ABSTAIN`）。
3. **`rain_hazard_decay`（M3）**：降雨与阵风预警的指数半衰期时效衰减、暴雨凸性惩罚，以及临期 48 小时内稀缺空闲营位加权曲线，实时承接 WAL 状态版本号。
4. **`terrain_diversity_opt`（M4）**：多路异构召回通道（精排预订概率、编辑景观分、自驾亲和分、气象余位净分）逐通道标准化后再融合，结合山谷/湖畔/草原/海滨/林地五类地貌的滑动窗多样性打散与连出约束。
5. **`pitch_vacancy_guard`（M5）**：基于 SQLite WAL 维护营位余量与气象预警版本号，使用 CAS 乐观锁拦截过期并发写入，并对多规则冲突执行安全优先硬裁决（`HARD_CLOSURE > HAZARD_RESTRICT > INVENTORY_EXHAUSTED > SOFT_ADVISORY > PROMO_BOOST`）。
6. **`weekend_exposure_cap`（M6）**：周末热门营地曝光硬频控与 75%–100% 区间软限流，采用带容量上限重分配的最大余额法（Hamilton Apportionment）精确守恒分配各地貌整页槽位；爆款触顶被截去后，限流前精排结论作废，M6 从限流后合格池按四位三地貌滑动窗契约回溯前瞻重组终排，保证实发名额与配额逐项一致。
7. **`camp_decision_journal`（M7）**：对终排执行 8 项安全与守恒不变量核验（含按实发位次独立重算的窗口多样性与位次连续性对账），写入 SQLite WAL 审计台账，支持同目录临时文件 `fsync` + `os.replace` 原子 JSON 导出与 SHA-256 完整性校验。

## 零第三方依赖说明

- 运行时仅使用 Python 3.11 标准库（`sqlite3`、`http.server`、`argparse`、`json`、`math`、`hashlib`、`tempfile`、`unittest` 等），`requirements.txt` 与 `pyproject.toml` 均声明零外部依赖。
- 容器镜像基于 `python:3.11-slim`，无 `pip`/`uv` 联网装包步骤，原生兼容 `linux/arm64`（Apple Silicon）与 `linux/amd64`。

## 快速运行

### 运行单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 运行 CLI

```bash
# 正常周末营地样例端到端精排重排
PYTHONPATH=src python3 -m camp_site_rank.cli demo

# 脏数据/退化输入（缺失海拔、NaN/Inf、雷暴冲突、低置信冷启动、超频网红营地）
PYTHONPATH=src python3 -m camp_site_rank.cli degraded

# 使用自定义输入文件并持久化到指定 SQLite WAL 数据库
PYTHONPATH=src python3 -m camp_site_rank.cli --db /tmp/camp_state.db rank-camps \
  --input sample_data/weekend_campsites_normal.json --target-slots 10

# 以乐观锁版本校验更新单个营地的营位余量与气象预警等级
PYTHONPATH=src python3 -m camp_site_rank.cli --db /tmp/camp_state.db update-hazard \
  --site-id camp-vl-01 --expected-version 1 --vacant-pitches 2 \
  --alert-level YELLOW --alert-reason afternoon_showers
```

### 启动 HTTP 服务

```bash
PYTHONPATH=src python3 -m camp_site_rank.server --host 127.0.0.1 --port 8000
```

或使用 Docker Compose（宿主映射端口 `18312:8000`）：

```bash
docker compose up --build
```

主要接口：

- `GET /healthz`：健康状态与当前 WAL 状态版本号
- `GET /routes`：列出所有可用路由与归属模块
- `POST /api/v1/rank`：执行全链路 M1–M7 精排、地貌多样性重排与审计落盘
- `GET /api/v1/vacancy-guard/state`：查询 M5 SQLite WAL 营位余量与预警版本快照
- `POST /api/v1/vacancy-guard/update`：乐观锁 CAS 更新营地余量/预警（版本冲突返回 HTTP 409）
- `POST /api/v1/attr-pack/pack`：M1 特征打包与单条/混长拼批不变性诊断
- `POST /api/v1/calibrator/score`：M2 概率校准或极端 Logits 数值稳定 Softmax 测试
- `POST /api/v1/rain-decay/preview`：M3 降雨/阵风半衰期衰减与临期加权曲线预览
- `POST /api/v1/exposure-cap/quotas`：M6 最大余额法地貌配额守恒仿真
- `GET /api/v1/journal/recent`：查询 M7 最近落盘的审计台账摘要

## 文档索引

- 数据契约、算法公式与接口规范：[docs/SPEC.md](docs/SPEC.md)
- `docs/ARCHITECTURE.md`：子系统边界、关键工程约束与回归测试索引。
