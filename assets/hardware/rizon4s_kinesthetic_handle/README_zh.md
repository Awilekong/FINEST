# Flexiv Rizon 4s 双侧拖动示教手柄（RDP 接口 / W 形握把）

这版不是把长方体接到两个螺孔上，而是由三部分连续组成：

1. 从 RDP 作者公开的 RealSense 腕部支架 STEP 中**直接截取** 5 mm 厚的 Rizon 端接口；
2. 从两颗螺孔正中沿腕部侧面法向直接伸出的细颈，接口处仅 6.8 mm 宽，轴向位置不下降；
3. 外侧为连续微弓长面、内侧为双凹槽 W 面的圆角握把。

模型只定义一个零件。打印同一个 `t_handle_single_print.stl` 两份，其中一件绕腕部轴旋转 180° 安装到另一侧；没有左件/右件之分。

## 可直接使用的文件

`build/` 中：

- `t_handle_single_print.stl`：唯一需要正式打印的手柄，数量 2；单件约 49.2 × 166.0 × 30.0 mm。
- `t_handle_single_print.step`：同一零件的打印坐标 STEP。
- `side_pad_fit_gauge.stl`：先打印的 RDP 接口试片；它就是从作者 STEP 截出的 36 × 22 × 5 mm 腕部端。
- `t_handle_single_mount_frame.step`：安装到官方 `+X` 侧的单件参考。
- `t_handle_pair_robot_frame.step`：两个相同零件的双侧装配参考，不能当成一个打印件。
- `handle_shape_preview.png`：W 面、连续外表面和直颈三视图。
- `assembly_preview.png`：与官方 Rizon 4s 腕部网格的双侧装配预览。
- `mounting_interface_closeup.png`：RDP 腕部接口近景。
- `external_screw_access_preview.png`：隐藏远端握把后的接口局部图，可直接看到两孔位于细颈两侧。
- `build_report.json`、`official_mesh_verification.json`：水密性、STEP 回读、接口及干涉校验结果。

参数和生成程序分别是 `design_parameters.json`、`build_models.py`，全部单位为毫米。
本目录根部的 `CLOSED_LOOP_QA_闭环检查.md` 汇总逐项需求、证据、数字放行结果和仍需实机完成的门槛。

## 接口来源与可追溯性

RDP 仓库 README 的 Hardware 段落公开链接了相机/触觉传感器 CAD，并注明 RealSense 支架是“重新设计版，不同于论文版本”。本目录保留该 STEP 和来源记录：

- RDP 仓库：<https://github.com/xiaoxiaoxh/reactive_diffusion_policy>
- RDP README 固定提交：`824c5e8de1fd1811106907a04b5f0186e0138c0b`
- 作者公开 CAD 文件夹：<https://drive.google.com/drive/folders/13tS5cMgPOnqIQvKm3XiM-n6DmyEc4qy2>
- 使用文件：`RealSense_mount (differs from the paper version).STEP`
- 本地原文件 SHA256：`c3e3e7380f8d35a7849a350def660cf8a7bfe7ae56d140632b27cda0553beadd`
- 完整归属记录：`reference/SOURCE.md`

仅使用了该 STEP 的 Rizon 端固定座；相机臂没有进入手柄。RDP 仓库以 Han Xue、Wendi Chen、Yuan Fang 的 MIT 许可声明开头，相关声明保留在来源记录中。

截至 2026-08-22，ImplicitRDP 仓库、项目网站及公开历史中仍未发现图中白色示教手柄本身的 STL/STEP。因此握把是依据用户提供的照片、W 形剖面和使用示意重建的，不冒充论文作者原件：

- ImplicitRDP：<https://github.com/Chen-Wendi/ImplicitRDP>
- 项目网站：<https://implicit-rdp.github.io/>

## 接口数字核对

Flexiv 官方参考固定为 `flexiv_description` 的 `humble-v1` 提交 `92ef7865d76585e6e08d291bdfe652d32f7740f4`，`Rizon4s/visual/link7.obj` SHA256 为：

`b16e1d1f6f18adf0b57a5f777690115679725539cc9eaa852ee84c79c6ff4afa`

官方网格重新测得：

- 两侧平台在 `x = ±46.00 mm`；
- 两小孔中心横向约 `±8.99 mm`，孔距 `17.98 mm`；
- 小孔网格直径约 `4.196–4.198 mm`；
- 中央开口直径约 `8.595 mm`；
- 孔轴向中心约 `z = 46.198 mm`。

RDP 接口本身为 36 × 22 × 5 mm，孔中心 `±9.0 mm`、孔距 18.0 mm，源 STEP 中的通孔约 Ø5.3 mm、沉孔约 Ø9.8 mm。它覆盖官方中央开口，与作者支架保持一致；没有再添加之前那种臆造的中央通孔。

RDP 固定座上侧两个卷边角会越过“纯平面凸包”约 0.153 mm，落在腕部平台的圆滑过渡区。对完整官方 OBJ 三角面做 121,507 点检查后：

- 有效接触面的最大表面失配为 0.073 mm；
- 非安装区距完整腕部表面的最小距离为 4.739 mm，高于 2 mm 要求；
- 双侧零件最小间距为 92 mm；
- 两件均由同一个单件做刚体变换得到；
- 输出 STL 水密、法向一致、体积为正，所有 STEP 回读有效。

这些结果证明数字模型之间相容，不代表 Flexiv 已批准侧孔承载手柄。公开网格也不能证明螺纹规格、牙深、螺钉长度或允许扭矩，必须由实机手册或 Flexiv 技术支持确认。

## 握把与装配细节

- 两颗 RDP 螺孔中心仍为横向 `y = ±9 mm`；细颈从 `y = 0` 正中直出，不在孔的上方或下方。
- 细颈在固定板内侧起点为 6.8 mm 宽，两颗 Ø9.8 沉孔分别完整保留在其左右。
- 细颈一直保持不超过 7 mm 宽至局部 `x = 25 mm`，随后用连续增厚的多截面曲面在握把内部展开；每颗螺钉旁实际保留 Ø10.0 × 19.3 mm 服务口袋。
- 螺钉可在局部 `x = 10 mm` 处从对应侧面放入服务口袋，再沿孔轴送入沉孔；该路径已在输出 STL 上取样校验。
- 所有颈部截面的轴向中心均为 0，因此没有向下弯折。
- 握把总长约 166 mm、中央轴向厚度 30 mm；外侧轮廓连续微弓，两端同时沿径向和轴向渐缩，避免厚重的恒截面端头。
- 内侧有两个宽而浅的凹谷，中间保留圆滑凸脊；W 起伏约 6 mm，用于手指定位而不是形成尖锐波浪。
- 握把由 2 mm 间距的圆角截面放样而成，中央圆角最大 8 mm，端部逐渐收圆；中央下表面仍保留稳定的打印接触区。
- 没有穿过握把或颈部的臆造工具孔；固定仍使用 RDP 固定板原有的两个外露沉孔。

## 推荐打印与上机顺序

1. 只打印 `side_pad_fit_gauge.stl`，分别在左右侧确认外轮廓贴合、两孔无应力对齐。
2. 向 Flexiv 确认可用孔位、螺纹、螺钉等级/长度、最小啮合量和允许扭矩。
3. 打印同一个 `t_handle_single_print.stl` 两份。两个相同零件约占 129 × 166 mm，可在常见 220 × 220 mm 平台一次排版。
4. 正式件优先 PA-CF、PA-GF 或 PC-CF；建议 0.6 mm 硬化喷嘴、0.20–0.24 mm 层高、至少 6 道壁、8 层顶底、80–100% 填充。
5. 当前打印文件以握把宽面平放，主要外形不需要大面积支撑；只在接口/细颈悬空处按切片预览添加支撑，并彻底清净两个原始 RDP 沉孔。
6. 断使能并可靠支撑机器人后安装；把螺钉从细颈对应侧面送入服务口袋，再沿孔轴送入 RDP 原有沉孔，不要扩钻机器人本体孔。
7. 依次完成 25、50、75、100 N 多方向静载，每级保持至少 10 秒，检查裂纹、白化、永久变形和螺钉标记线。
8. 最低速度检查任务全姿态、末端、相机、线缆及夹手风险，再按 Flexiv 当前要求做 F/T 归零和新增质量/质心补偿。

## 重新生成

```bash
python build_models.py
python verify_against_official_mesh.py --official-mesh /path/to/Rizon4s/visual/link7.obj
python render_preview.py --official-mesh /path/to/Rizon4s/visual/link7.obj
```

校验会同时拒绝 SHA256 不匹配的 RDP STEP 和 Flexiv 官方 OBJ，避免参考文件变化后静默沿用旧接口。
