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

## 第二阶段：统一人物与中文语音制作线（2026-12-30）

当前新增的是可运行的**数字人制作底座**，不是对“电影级真实感”的无条件保证。统一采用 Google GNM Body v4 Preview 的虚构平均人体，不拼接不同身份的头与身体。官方数据为 37,105 顶点、74,000 三角面、64 个控制关节，另有 24 个程序化摆扭辅助关节；模型没有训练过的姿态修正器，复杂姿势仍需检查变形。

```mermaid
flowchart TD
 T["中文台词"] --> K["Kokoro 本地神经 TTS"]
 K --> W["WAV + 模型预测 token 时长"]
 W --> V["音素类别 / 视素权重"]
 V --> O["OpenXR 68 → GNM PCA 383"]
 M["关键帧 / 命名关节姿势"] --> B["GNM Body 同一全身与脸"]
 O --> B
 B --> A["烘焙网格序列"]
 A --> H["发丝根点随动 / 分区材质"]
 H --> C["Blender Cycles OptiX"]
 C --> F["同帧时钟镜头合成 + FFmpeg"]
 W --> F
```

### 已搭建的部件

- `scripts/speech_cues.py`：eSpeak NG 同一次合成产生 PCM 和原生音素事件，用于英文/时间对齐基础测试。没有把英文机器语音说成真人。
- `scripts/kokoro_cues.py`：Kokoro 82M v1.1 zh，官方模型 SHA-256 核验；输出 24kHz WAV 和每 token 25ms 时长模型预测。语音区间不是外部真实录音中已测得的音素边界。
- `scripts/visemes.py`：IPA、Kokoro 中文注音和特殊韵母映射到 OpenXR 表情。闭唇、圆唇、开口、齿唇、静音显式区分；以同一时间轴读取，短混合避免硬切；映射权重仍是美术初值。
- `scripts/prepare_character.py`：用官方 OpenXR→PCA 正则转换器，并核对头部与 Body 的表达维度顺序，生成整身的同一身份网格序列、原始表达权重、64 关节轴角及材质区分。身体动作是独立关键帧表演（站立手势），不是动作捕捉或物理步态。
- `scripts/blender_character.py`：真实 Blender 4.5 LTS Cycles OptiX，程序化皮肤分区基础色、次表面散射、粗糙度和微凸纹；独立口唇/眼球角膜/眼白/虹膜/牙龈/牙齿/舌头材质；按真实头皮网格面积采样发丝，发根以三角面重心权重随网格运动；发型和眉毛为原创程序化艺术资产。衣着包含贴身技术服材质及单独领口几何，未做布料解算。保存可在 Blender 打开的肖像和全身单帧场景；动画由缓存和脚本逐帧重建。
- `scripts/run-cinematic.sh`：自同一语音输入及人物缓存生成全身/近景连续帧，检查无重复、无缺帧后合成 H.264/AAC 并完整解码。
- `scripts/setup-cinematic.sh`：项目级依赖安装、GNM 固定源提交和三份官方模型权重校验。Tree 已分别安装验证这些关键版本；此从零安装脚本语法已检查，尚未在一台全新机器端到端复验。

### 本机使用

现有 Tree 首次已准备好独立虚拟环境与权重，可直接执行：
```bash
./scripts/run-cinematic.sh
# 结果：output/cinematic-zh/film.mp4
# 更高质量可自行选取分辨率/采样（先测显存与时间）
SIZE=1920 SAMPLES=96 OUT=output/cinematic-hq ./scripts/run-cinematic.sh
```

如需其他机器安装（模型权重和环境会占用数 GB；不提交这些文件）：
```bash
./scripts/setup-cinematic.sh
export GNM_PYTHON="$PWD/.gnm-venv/bin/python"
export GNM_HEAD="$PWD/assets/models/gnm_head.npz"
export GNM_OPENXR="$PWD/assets/models/gnm_openxr_head.npz"
export FFMPEG="$("$GNM_PYTHON" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
./scripts/run-cinematic.sh
```

同一角色高采样单帧：
```bash
.blender-venv/bin/python -B scripts/blender_character.py --cache assets/character-zh-cache.npz --shot portrait --size 1536 --samples 160 --hair 46000 --frame 54 --dest output/portrait-hq
```

### 下一步质量关卡（尚未完成，不能混作已验收）

1. **皮肤真实度**：电影级近景要获得有许可的高分辨率多通道皮肤资产并做 UV 配准；需要毛孔、细小皱褶、区域性血色、油脂粗糙度、位移与法线而非单靠噪声。当前是物理材质基线，未做实际扫描皮肤或身份复刻。
2. **毛发真实度**：独立发束、美术梳理与发尖透明度、动态头发/衣服碰撞，检查多角度发际线及时间闪烁。当前有真正的原生曲线和随动，未做到专业影视 Groom 的审美和物理修整。
3. **真实口型**：自然合成音与估计 token 时间已连通，但需用授权的真实录音及独立强制对齐器校验。MFA / Rhubarb 可作为离线对照，Audio2Face 可提供更丰富的连续面部权重（需核对模型条款与 GPU 预算）。外部录音不自动上传网络。计算闭唇音、视素转换、音画起始偏移与主观自然度；不能因为语音与视频时长相等就宣称准确。
4. **全身角色表演**：用许可动作捕捉轨重定向、IK脚锁、手指关节和眼神协同；再制作站、行走、转身、坐下、讲解与交互动作库。当前只有站立、手势、头部和眨眼的合成关键帧，并未验证真实演员的重定向或步态。
5. **正式交付**：全身衣服单独拓扑、布料动态；镜头设计/合成、色彩管理、连续性、表情非僵硬与 1080p/4K 的独立渲染验收。

### 来源和许可
- [GNM Body 预览官方指南](https://github.com/google/GNM/blob/main/gnm/shape/README_BODY.md)，[GNM v4 权重](https://huggingface.co/google/gnm-v4)，官方 Apache 2.0。源提交 aa3c1150a8b0ab75304cd8784a840accb5a47f0c。
- [Kokoro 82M v1.1 zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)，Apache 2.0。[模型时间定义](https://github.com/hexgrad/kokoro/issues/113)；默认标准音色，不克隆真人声音。
- [Blender Hair BSDF](https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/hair_principled.html)；本工程使用官方 bpy 模块。
- [eSpeak NG C API](https://github.com/espeak-ng/espeak-ng/blob/master/src/include/espeak-ng/speak_lib.h)；[Misaki 注音前端源码](https://github.com/hexgrad/misaki)。
- [NVIDIA Audio2Face 官方项目](https://github.com/NVIDIA/Audio2Face-3D) 与 [CMU 开放动作库](https://mocap.cs.cmu.edu/) 为后续选项，本轮没有下载这些数据或接受受限模型条款。

### 可编辑人物动画与真实纹理接入

本机已生成 `output/cinematic-zh-check/body-animation.blend`，可用 Blender 4.5 LTS 打开检查 108 帧全身运动。网格烘焙为逐帧形态键，不等于重新获得可自由编辑的骨骼控件；发丝和领口在编辑版中用局部刚体拟合随动，逐帧渲染版使用更精确的网格随动。保持 WAV 音频文件原位置。

```bash
.blender-venv/bin/python -B scripts/export_blend_animation.py
PYTHONPATH="$PWD/assets/vendor/GNM" "${GNM_PYTHON:-$HOME/Work/gnm/GNM/.venv/bin/python}" -B scripts/export_body_uv.py
# 以下是纹理接入命令示例：需先取得有许可且已配准到 GNM 的贴图。
.blender-venv/bin/python -B scripts/apply_skin_maps.py \
  --scene output/cinematic-zh-check/portrait.blend \
  --albedo 'assets/skin-albedo.<UDIM>.png' \
  --normal 'assets/skin-normal.<UDIM>.png' \
  --roughness 'assets/skin-roughness.<UDIM>.png' \
  --dest output/portrait-pbr.blend
```

GNM Body 官方三角面角点 UV 包含多个 UDIM 区块。当前皮肤材质需要 1001、1002、1004；校验三角面顺序和所有所需贴图，缺失则拒绝输出，不能把其他人体模板的贴图直接套用。法线、粗糙度采用非颜色空间；贴图覆盖基础色，保留区域着色及微凸纹。当前只用合成色图验证了这条接口，不是扫描材质成品。

详见 [本机中文人物制作验收](docs/verification-cinematic.md)。

## 第三阶段：真实动作轨、脚底接触清理和外部音素对齐接口

先下载三份明确授权的演示源资产（不把二进制素材提交到本仓库）：

```bash
./scripts/fetch_demo_assets.sh
# 已有本机 GNM 环境，使用其中的 NumPy/SciPy。
GNM_PYTHON="${GNM_PYTHON:-$HOME/Work/gnm/GNM/.venv/bin/python}"
PYTHONPATH="$PWD/assets/vendor/GNM" "$GNM_PYTHON" -B scripts/retarget_bvh.py \
  --bvh assets/mocap/08_03.bvh --contact-cleanup
.blender-venv/bin/python -B scripts/blender_character.py \
  --cache assets/mocap-cache.npz --shot body --follow-root \
  --size 1280 --samples 32 --hair 22000 --animation --dest output/mocap-walk/frames
ffmpeg -framerate 24 -i output/mocap-walk/frames/frame_%04d.png \
  -c:v libx264 -pix_fmt yuv420p -movflags +faststart output/mocap-walk/walk.mp4
```

原始 CMU 08_03 是 120Hz 人类步行动捕，第一帧由转换者添加为校准姿态，不是采集帧。重定向解析 BVH 通道顺序，22 个命名关节映射到 GNM，四元数 Slerp 重采样，使用腿长比例转换源位移，保持无手指数据的关节中立。启发式低速近地接触区间内用两骨动画 IK 和骨盆高度修整减少滑动；**无实际接触标签，不是物理仿真**。根节点移动约 4.45m，镜头可跟随水平位移。

### 不破坏原场景的皮肤与发型实验

```bash
.blender-venv/bin/python -B scripts/blender_character.py \
  --cache assets/character-zh-cache.npz --shot portrait --size 640 \
  --samples 24 --hair 90000 --groom-style parted --frame 54 \
  --dest output/groom-parted-check
.blender-venv/bin/python -B scripts/apply_cc0_skin.py \
  --scene output/groom-parted-check/portrait.blend \
  --dest output/cc0-skin-parted/portrait.blend --size 1200 --samples 64
```

采用有明确 CC0 许可的 MakeHuman 示例漫反射纹理，实际近邻曲面 UV 投影到 GNM 头部，保留几何、程序材质、眼球口腔材质、SSS 和微凸纹。因原始两个模板脸部比例不同，眼眶与唇周采用原生语义区域保护及过渡带，并限制混合权重。纹理文件本身只有 1024 像素，不是扫描级 PBR，不应宣称身份还原。另有 90,000 根原生曲线分缝/发束变化与少量飞散发丝的可选程序毛发；没有动态梳理求解或布料仿真。

### 外部录音对齐接口

外部音频与文本由用户持有并合法使用；本接口只读本地 WAV 与 Praat 长格式 TextGrid，不会发送媒体到第三方服务。对齐结果须来自独立工具，以下命令只是接入结果：

```bash
python3 -B scripts/textgrid_cues.py --audio output/kokoro.wav \
  --textgrid output/kokoro-aligned.TextGrid --dest output/kokoro-aligned.json
PYTHONPATH="$PWD/assets/vendor/GNM" "$GNM_PYTHON" -B scripts/prepare_character.py \
  --audio output/kokoro.wav --cues output/kokoro-aligned.json \
  --dest assets/character-aligned-cache.npz
```

TextGrid 必须含单一 phones IntervalTier，或使用 --tier 明确指定。时间和 WAV 绑定 SHA-256；拒绝重叠、不合法时刻、超出 PCM 以及音频内容不匹配的数据。IPA 视素映射仍是编辑初值，不是测得的人脸运动。MFA 使用 CC BY 4.0 普通话声学模型与词典，Audio2Face 权重需另行核对并由用户履行许可。

来源与验收见 [第三阶段验证](docs/verification-mocap.md)。

### MFA 本机强制对齐（已运行）

Tree 已安装隔离的 MFA 3.3.10 和普通话声学模型/词典，不必重复安装。新录音请放进不同的语料目录，WAV 与 UTF-8 .lab 同名，文本分词应与词典覆盖一致。

```bash
export MAMBA_ROOT_PREFIX="$PWD/assets/mfa-root" MFA_ROOT_DIR="$PWD/assets/mfa-data"
MAMBA="$PWD/assets/tools/bin/micromamba"
# 同一录音的 .wav 与 .lab 放在 corpus 目录。
"$MAMBA" run -p "$PWD/assets/mfa-env" mfa align --no_tokenization \
  --output_format long_textgrid -j 1 output/mfa-corpus mandarin_china_mfa \
  mandarin_mfa output/mfa-result
./scripts/run-aligned.sh
# 另一份合法真人录音：
AUDIO=assets/mfa-real-corpus/speech.wav GRID=output/mfa-real-result/speech.TextGrid \
  OUT=output/cinematic-real SIZE=960 SAMPLES=16 HAIR=32000 ./scripts/run-aligned.sh
```

首次部署可根据 [MFA官方安装](https://montreal-forced-aligner.readthedocs.io/en/v3.3.10/installation.html) 在独立项目环境中执行 conda-forge 安装，并用 `mfa model download acoustic mandarin_mfa` / `mfa model download dictionary mandarin_china_mfa` 下载 CC BY 4.0 模型。Tree 已验证的是目录批处理对齐路径（单文件入口有上游兼容问题）。输入文件内容与对齐结果须对应；使用相同 WAV 重算和抽取几何间距是独立的两个验收环节，时长相等不证明嘴唇准确。动画与毛发、皮肤仍须单独做艺术验收。

### 双视角人物外观重建（本机已渲染）

增加 GNM Prediction 正面/侧面共享身份、Head/Body 精确拓扑对应、稳定绑定空间材质坐标、遮挡感知照片投影、独立眼球/睫毛、独立骨骼驱动服装和口腔内部表面纠正。使用虚构人物图作为设计参考，不依赖在线照片或真人生物身份。可选的授权扫描细节分支独立于照片分支。

完整复现命令、来源和真实验收数值见 [照片参考角色验证](docs/verification-photo-character.md)。仍未达到电影级，特别是发际、耳颈、口腔表面、布料碰撞和连续表情，需要逐项视觉验收；本地资产与输出不会随代码提交。

### 写实数字人制作经验手册

[数字人写实制作与验收手册](docs/digital-human-production-playbook.md) 汇总本次真实试错：参考图与实际三维区别、身份/参考表情残差、眼口材质 ID 诊断、图像蒙版、发际线及曲线发缝、独立皮肤材质、衣领以及动作/录音时基的逐项验收。请按手册门禁复用本体与角色资产，不以采样数、网格数量或设计参考图代替质量证据。实际验证仍未达到电影级，保留全部旧版和可选新路径。
