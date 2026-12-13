# 3d2dmapmaker

3D 点云 → 2D 导航地图包 + BBS 重定位资产的一体化地图处理软件。
内置**网页工作台**（点云可视化处理 + 2D 地图生成/编辑）与**等价 CLI**，
导出物直接满足 `~/ros2_ws`（agt_navigation_v3）的地图包契约。

```
点云(.pcd)
  → 去噪(SOR) → 地面分离 → 顶部遮挡去除 / 冠层分离
  → 删除选区(矩形/套索/圆柱/聚类/高度层) → 原点修正(PCA 建议 + 同源矩阵预览)
  → 3D 投影 2D(参数调控 + 地图优化) → 2D 地图手绘编辑(擦除/涂障碍/画墙)
  → 导出 draft 地图包(nav/*.pgm + map.yaml + localization/map.pcd + metadata.yaml)
  → BBS 重定位资产(0.5m 降采样 / 体素块 / Polar Context 关键帧库)
  → 契约自检 + 双端比对 + A/B/C/D 质量评分
```

## 功能总览

### 网页工作台（`python -m mapmaker serve`）

顶部工具栏五步流程，右侧参数面板，左栏数据树/分类图层/历史步骤，中间 3D 视口（左键旋转 · 右键平移 · 滚轮缩放）：

1. **去噪**：统计离群点滤波（SOR，近邻数 k / std 倍数可调）；
2. **地面分离 + 顶部遮挡去除**：平面 RANSAC / 地形格网 / 布料模拟 CSF 三种地面模型；
   顶部裁切支持高度阈值与悬空支撑分析（保留高柱），旁边有「显示平面」按钮可视化裁切高度
   （平面上方点云标红）；干冠切分算法（谷点/冠幅/联合判定）参数全开放；
3. **删除选区**：矩形框选（视锥）、多边形套索、圆柱点击、**聚类点击**（参数可调）、高度层 z 波段；
   预演计数后再删除/仅保留；选区模式下右键拖动旋转视角；高度层上下限半透明平面可开关；
   分类图层（地面/非地面/冠层/顶部裁切记录）可单独显示、隐藏、删除；
4. **原点修正**：平移 + yaw/pitch/roll，实时红色预览（**预览与应用共享同一后端矩阵**，所见即所得）；
   PCA 一键建议；参考基准半透明辅助面（网格 / X-Y / X-Z / Y-Z / 朝向平面，可开关）；
5. **3D 投影 2D**：分辨率（含 0.05–0.5m 快捷档）、视界补全、障碍最小高度、Z 轴截取
   （可视化上下限平面：红=超出上限、蓝=低于下限）、地图优化（开运算/闭运算/最小障碍簇/障碍膨胀）；
   生成后直接显示结果缩略图与统计；
6. **2D 地图编辑**：地图显示在**中间主窗口**，滚轮缩放/拖拽平移；橡皮擦删障碍、涂不可通过、画墙、重置编辑，实时保存；
7. **投影 2D · 导出**：map_id/版本、BBS 勾选，一键导出地图包并给出校验结果/双端比对/质量评分；
   另支持 **3D 点云导出**（可选服务器路径，输出当前编辑结果 .pcd）。

### CLI（与网页等价）

```bash
python -m mapmaker demo --out demo_map          # 合成场景一键演示（含 BBS）
python -m mapmaker process --input scan.pcd --out maps/field_a \
    --map-id field_a --resolution 0.1            # 全自动处理 + 导出
python -m mapmaker bbs --package maps/field_a    # 补跑/重建 BBS 资产
python -m mapmaker quality --package maps/field_a  # BBS 质量评分
python -m mapmaker compare --package maps/field_a  # 双端一致性比对
python -m mapmaker validate --package maps/field_a # 契约自检
```

## 安装与部署（其他电脑）

要求：Python ≥ 3.10。推荐虚拟环境部署：

```bash
git clone https://github.com/ningwei5120/3d2dmapmaker.git
cd 3d2dmapmaker
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # numpy / PyYAML / scipy / fastapi / uvicorn / python-multipart
```

启动网页工作台：

```bash
python -m mapmaker serve --port 8765
# 浏览器打开 http://127.0.0.1:8765/
```

> 后台常驻（Linux）：`setsid nohup python3 -m mapmaker serve --port 8765 >/tmp/mapmaker_serve.log 2>&1 &`
> 或使用 systemd 用户服务配置 `Restart=always`。

也可以作为 Python 包安装：`pip install -e .`（核心）/ `pip install -e '.[web]'`（网页端）。

## 快速开始

1. 打开网页 → 点「演示场景」（或「打开点云…」上传 .pcd）；
2. 地面分离 → （可选）去除顶部遮挡 / 冠层分离；
3. 删除选区清理杂点 → 原点修正定点位（可用 PCA 建议）；
4. 「3D 投影 2D」调参生成 → 「2D 地图编辑」放大精修；
5. 「投影 2D · 导出」出包，查看校验与质量评分。

## 导出的地图包结构

```
maps/<map_id>/v1/
├── nav/
│   ├── map.pgm / map.yaml        # 占据栅格（ROS map_server 兼容）
│   ├── height.pgm/.yaml          # 高程层
│   ├── slope.pgm/.yaml           # 坡度层
│   ├── obstacles.pcd             # 可导航障碍点云
│   └── preview.png               # 2D 地图预览
├── localization/
│   ├── map.pcd                   # 原点修正后的定位点云
│   └── bbs/ assets/              # BBS 重定位资产（体素块 + Polar Context 描述子库）
├── metadata.yaml                 # 包元数据（BBS 回写）
├── validation_report.yaml        # 契约自检报告
├── processing_parameters.yaml    # 处理参数
└── QUALITY_REPORT.md             # 质量评分（A/B/C/D）
```

## 目录结构

```
mapmaker/                 # 核心库 + 网页服务
├── session.py            # 会话状态机（处理步骤/撤销/编辑层/2D 编辑）
├── server.py             # FastAPI 路由
├── cloud.py / ground.py / canopy.py / topcut.py   # 点云处理算法
├── projection.py / navmap.py / map_optimize.py    # 2D 投影与地图优化
├── package.py            # 地图包导出（契约）
├── bbs*.py / compare.py / validate.py / align.py  # BBS 资产与校验
├── cli.py / pipeline.py  # CLI 与流水线
├── png.py / pcd_io.py    # 零依赖 PNG / PCD 读写
└── static/               # 网页前端（three.js 可视化）与 vendor/three.min.js
tests/                    # unittest 测试（按模块分文件）
requirements.txt          # 部署依赖（全功能）
pyproject.toml            # 打包配置
```

## 测试

```bash
python3 -m unittest tests.test_algorithms   # 算法层（21 用例）
python3 -m unittest tests.test_session      # 会话/导出（11 用例）
# 建议逐模块运行并加 timeout，避免全量 discover 长时间占用：
#   timeout 120 python3 -m unittest tests.<module>
```

## 技术要点

- 地面分离：栅格最小 Z + RANSAC / 地形格网 / CSF 布料模拟（坡地稳定）；
- 树冠聚类：体素连通标记（union-find，64 万点毫秒级），干冠切分为高度谷点与冠幅突增联合判定；
- 2D 投影：占据/高程/坡度/障碍多通道，视界 interior 填空，形态学开闭运算 + 最小簇 + 膨胀；
- 2D 手绘编辑：编辑层独立于会话（擦除/增障/画墙），与预览网格严格校验绑定，导出时最后应用；
- 原点修正：预览与应用共享后端同一 4×4 矩阵（单一事实源），参考基准随修正同步；
- BBS：0.5m 降采样 + 分块体素图 + Polar Context 关键帧描述子库 + 覆盖率/区分度质量评分。

## License

内部工程使用。
