# 雕迹 · 木刻活字格边正反拓印纠位

越纸书坊有一名藏品主管与三名木刻技师。原牌号、原木匣和拓印样张分别登记于 `活字原件上架.csv`、启封簿和纸袋。样张若倒置靠眼判断、启封缺双签或拿错木牌会影响同一框的复印。雕迹保存原木匣封号、格痕样张、双角色启封证据及同牌复拓，供工坊确认纠位。演示格痕和标签全为合成。

## 启动

```bash
cp .env.example .env
docker compose up -d --build --wait
docker compose exec -T backend python -m scripts.seed_demo
curl -fsS http://localhost:18637/health
```

网关 18637、API 19637、数据库 18137。OpenAPI 在 `/openapi.json`。Nginx、FastAPI、Python worker、PostgreSQL、Redis 五服务。业务模块在 `backend/domain/`，表约束在 `backend/migrations/`。本地安装后端 requirements，设置 `PROJECT_ID`、`DATABASE_URL`、`REDIS_URL` 与 `JWT_SECRET`，启动 `uvicorn main:app`、`python -m core.queue_worker`。MIT License。

登录 `/auth/login`。主管 `admin / admin-wangxu-demo` 维护基准与见证，技师 `operator / operator-wangxu-demo` 录拓印及实际归位，观察员 `viewer / viewer-wangxu-demo` 查证据。seed 有一只蜡封匣、两框实物牌和 36 个格缘与墨面对照。

## 工坊演练

1. 08:50 核对 `FRAME-YUE-A` 的 `PLATE-YA` 与 `CHEST-YUE`。
2. 09:00 录初拓样张的格痕、墨面对比及样袋条码。
3. 09:15 提交方向判断，重复操作回读同一个已保存结果。
4. 09:30 用 `WAX-YUE-01` 申实际启封，单一见证时无法办理旋框。
5. 09:45 追加第二角色启封确认，技师以原牌登记调整。
6. 10:10 同牌重新拓样，错牌或调整前的旧拓纸不接受。
7. 10:20 主管确认正面证据足够后锁定方向，观察员可追溯两次拓印与双签。

模型以 2–4 字符 n-gram TF-IDF 加有符号墨面不平衡拟合逻辑回归。每类至少八例，保存类别概率、词项数和训练摘要。初拓倒置及复拓正置各需概率达到 0.70。方向 `forward`、`mirrored` 在 `trace_samples.py` 和诊断迁移定义。框锁状态、双角色启封、调整和确认由各自事实表推导。

## 三席验纸配单（每班三张 · 领纸每次一张）

每个验纸班固定三席，领纸接口每次只发一张；已领的拓纸算在三席之内，空席只从“从未领、从未验”的拓纸里尽量配满，每牌至多一张。选择规则集中在纯策略引擎 `backend/domain/shift_selection.py`，状态机与接口在 `backend/domain/shift_verification.py`、`backend/domain/shift_routes.py`，表结构见 `backend/migrations/060_shift_verification.sql`。

1. `POST /shifts` 开班（`seat_capacity=3`）；`GET /shifts/{code}/orders` 用当前教样重训同一套 2–4 字符 n-gram TF-IDF + 有符号墨面逻辑回归（`ngram_model.fit_direction_model`，超参与 `infer` 完全一致），枚举全部满足三席、每牌一张的可行整单，并计算两项目标：`risk = Σ|P(forward)−P(mirrored)|`（整单正反概率差绝对值之和，越小越好）与 `novelty = 整单各纸 2–4 字符格痕片段并集中教样词表未见的片段种数`（越多越好）。
2. 选择顺序严格按题面：先用“另一单两项都不差且赢一项”做 Pareto 剪枝（`resolve_policy`）；再在存活单中保留两项都严格好过全部候选各自最差值（最大 risk、最小 novelty）的短名单；最后按 risk 升序、novelty 降序、单号稳定排序选出唯一整单；短名单为空时回退到 Pareto 存活集。
3. `POST /shifts/{code}/paper-issues` 即领纸接口：请求体给 `issue_ref`，可带 `rubbing_code` 指定某张拓纸（校验未领未验、同班同牌唯一、席未满、单号不重复）；不带 `rubbing_code` 时按当前教样下选定的整单逐张自动配发，一次调用恰好落一张。同一 `issue_ref` 重放直接回读已保存记录。
4. 两人同时提交共用三席：发纸事务先对班次行 `SELECT … FOR UPDATE` 串行化，再取号占席；`paper_issues` 上 `(shift_code,seat_no)`、`(shift_code,rubbing_code)`、`(shift_code,plate_marker)` 三个唯一约束作为并发兜底。实测 6 个并发请求恰好 3 个 201 占满 1/2/3 席，其余 409。
5. 晚到的验纸记录走 `POST /shifts/{code}/verifications`（`verification_ref`、`issue_ref`、实物方向 `orientation`，可选 `example_code`）：按实物方向把该纸的格痕与墨面补进 `reading_exemplars` 教样（同号冲突幂等），已领拓纸照验并置 `verified`，随后用新教样重算空席计划（`shift_plans.training_digest` 变化即触发）；重复验纸凭证回读同一结果。
6. 追溯与重算：`GET /shifts/{code}` 返回班次、三席领纸、验纸记录与最新计划（含全部候选单的 risk/novelty/支配关系/短名单/选中标记）；`GET /paper-issues/{issue_ref}` 查单张领纸；`POST /shifts/{code}/plan` 强制按当前教样重算。权限沿用三角色：operator/admin 可开班、发纸、录验，viewer 只读。

离线测试 `cd backend && pytest`（19 项：`tests/test_shift_selection.py` 覆盖片段提取、枚举约束、Pareto/最差值策略与真实模型打分；`tests/test_shift_flow.py` 用 `tests/fake_shift_db.py` 内存库跑完整状态机与晚到重挑）。真实 PostgreSQL 演练：设置 `DATABASE_URL/REDIS_URL/PROJECT_ID/JWT_SECRET` 后 `python -m scripts.demo_shift`，会建八牌候选池、打印选择轨迹、演示两张配发→晚到记录补教样→末席重挑，以及 6 线程并发共用三席。
