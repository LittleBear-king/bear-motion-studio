# Bear Motion Studio

本地可复现的程序化科普视频与参数化人物制作工程。首个样例为 10 秒、1280×720、30fps、H.264 MP4。前五秒是三维物体与坐标系，后五秒由 GNM v4 官方模型产生固定虚构身份的头姿与表情。没有上传任何真人素材。

## 流水线
```mermaid
flowchart TD
 S["教学脚本 / 分镜"] --> T["统一 JSON 时间轴"]
 T --> A["Three.js 程序化三维"]
 T --> G["GNM 参数化身份与表情"]
 G --> M["Mitsuba CUDA 渲染"]
 M --> C["Remotion 逐帧合成"]
 A --> C
 C --> F["FFmpeg 编码 / 完整解码验收"]
 F --> V["MP4 / 素材包"]
```

**架构原则**：同一帧只由明确时间轴和参数决定。场景图与人物渲染独立；不强制同时采用 Anime.js 和 Tween.js，Remotion 帧函数处理基础缓动。需要刚体碰撞再引入物理库；需要音效时独立建立音频时间轴。

## 在本机运行

### 1. 准备依赖
- Node.js、npm；使用 `npm ci` 安装锁定依赖。
- Python 3.12+，Google GNM 官方项目与 Mitsuba 3。当前验证使用 GNM 源码提交 `90ba15b`、mitsuba 3.9.1、drjit 1.5.0、NumPy 2.5.5。
- GNM v4 Head 权重（SHA256: `89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44`），取自 [官方权重页](https://huggingface.co/google/gnm-v4)，按官方 [GNM 安装指南](https://github.com/google/GNM) 准备。使用本地已有环境而非修改全局 Python。
- FFmpeg 可执行文件；可使用 GNM 环境中已有的 imageio-ffmpeg 二进制。Noto Sans CJK 用于中文。
- 当前机器的 RTX 5060 Laptop 8GB 用于 Mitsuba CUDA；Remotion 的 Linux EGL 后端使用 Intel 集成显卡，两个后端互不强制占用同一 GPU。可用 `npx remotion gpu --gl=angle-egl` 确认。若不同设备不支持 EGL，见 [渲染后端说明](https://www.remotion.dev/docs/gl-options)。

```bash
npm ci
# 如路径不同，设置环境变量：
# export GNM_PYTHON=/path/to/gnm/.venv/bin/python
# export GNM_MODEL=/path/to/gnm_head.npz
# export FFMPEG=/path/to/ffmpeg
./scripts/run-demo.sh
```

预览与编辑：`npm run studio`（此命令是交互方式，执行才打开编辑器；后台生成不需要它）。两段镜头长度和画布在 `src/demo.json`；当前示例固定 30fps、五秒一段，进一步修改时需同步人物文件的帧数和技术镜头的进度参数。

### 2. 写实材质参考渲染（不等于扫描级还原）
```bash
GNM_PYTHON="${GNM_PYTHON:-$HOME/Work/gnm/GNM/.venv/bin/python}"
"$GNM_PYTHON" -B scripts/render_portrait.py --size 1024 --spp 128 --denoise --yaw 17 --dest output/portrait.png
```
- 官方平均头骨几何，皮肤、眼白、虹膜、口腔/牙齿分区，三点灯光、路径追踪及 OptiX 降噪。无照片纹理，不能宣称复刻实际人脸或电影级数字人。
- `public/head.obj` 为官方模板纯几何，可导入 Blender。OBJ 不保存骨架、材质、表情曲线；后续首选 glTF/GLB（固定拓扑形态键）或 USD/Alembic（精确逐帧网格缓存）。
- `public/head.mp4` 是独立 GPU 生成的中间片段；`output/demo.mp4` 是合成版；`output/portrait.png` 是路径追踪参考图。以上生成文件、权重、缓存不提交到 Git。

## 人物制作技术路线

| 层级 | 技术方向 | 验收方式 |
|---|---|---|
| 角色资产 | GNM Head v4 / GNM Body 预览或成熟 Blender 全身骨骼；固定身份参数与拓扑 | 正侧面一致；网格版本与单位明确；不把单张照片推算为真实测量 |
| 表情 | GNM 383维表情基础、固定随机种子的语义采样；独立眼、颈、头姿轨道 | 同一角色反复渲染；表情变化量、连续性、首尾及头眼独立核验 |
| 动作 | Blender 骨骼、FK/IK、手动关键帧；后续摄像机姿态/动作捕捉再重定向 | 骨骼层级、比例、接触与步态外观复核 |
| 口型 | 音素到视素、语音时间对齐；单独舌、下颌、唇形轨 | 音画同一时间轴，抽样核首尾及闭唇音；不得凭画面宣称精准同步 |
| 外观 | 合法授权PBR材质、UV/UDIM、粗糙度、法线、皮肤散射、虹膜与透明角膜、眉发 | 同一身份多视角和多灯光下检查；不以磨皮或生成细节冒充实际证据 |
| 高质量渲染 | Mitsuba 路径追踪，后续可加 Blender Cycles；AOV、降噪、色彩管理 | 分辨率、采样数、显存、渲染时间、运动帧闪烁 |
| 镜头与合成 | Remotion 分镜、字幕、转场、独立音频；FFmpeg 编码 | 资产路径、精确帧数、完整解码、字幕可见、输出无错 |

后续优先级：①更丰富的可视化模板（矢量/数学、控制流程、神经网络示意）；②GNM表情和身体资产模块，动画导出；③写实皮肤、发型、眼球、眉毛等美术资产；④语音、口型和镜头调度；⑤资产与渲染任务可复现台账。完整的 Blender 安装与 Cycles/GPU 验收不在本次已通过的测试中。

## 资料与许可证
- [ThreeCanvas / Remotion](https://www.remotion.dev/docs/three-canvas)，[许可](https://www.remotion.dev/docs/license/faq)（个人与小规模团队政策，以当时官方条款为准）。
- [GNM 论文](https://arxiv.org/abs/2607.23687)（项目和模型为 Apache 2.0），[GNM Head](https://google.github.io/GNM/head/)。
- [Mitsuba OptiX 降噪](https://mitsuba.readthedocs.io/en/stable/generated/api/mitsuba_films_and_image_blocks.html)。
- [MediaPipe Face Landmarker 官方代码](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/face_landmarker.py)（以后接入有授权的视频；当前未接入）。
