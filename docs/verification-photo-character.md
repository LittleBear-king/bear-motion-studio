# 照片参考驱动的三维人物：阶段验收

2026-12-30，Tree / RTX 5060 Laptop GPU（8 GiB）、Blender 4.5.18 / Cycles OptiX。这里是实际运行记录，不是电影级质量认证。

## 参考、许可和界限

- 使用 Google GNM 官方 Prediction 和 v4 Body/Head 模型；上游源码固定在 `aa3c1150`。模型源：[GNM](https://github.com/google/GNM/blob/main/gnm/prediction/README.md)。模型文件、缓存与下载素材均不进 Git。
- 设计参考为生成的虚构成年男性三联图，非实拍或真人身份克隆，原图本地 SHA-256 `3ca0ce4288773ba6e99e0fd2d49cbc23cb8d0944cee8d9ad3e42e4192d497888`。只使用其中正面和三分之二侧面两张 724×724 图共同估计身份。原图及分图均不入库。
- 另一条备选扫描材质路径使用 [Lee Perry-Smith / Infinite Realities](https://github.com/mrdoob/three.js/blob/r188/examples/models/gltf/LeePerrySmith/LeePerrySmith_License.txt)，CC BY 3.0，原始扫描颜色、高频起伏、法线和高光参考；未经标定的高度强度并非实测物理位移。最终照片版未使用该扫描漫反射。
- 服装来自 [MakeHuman CC0 示例](https://github.com/NVlabs/nanolize/blob/8e7d3a89d32c5876847bc0dd93efb474f0e287f9/nano-code2video/harness/THIRD_PARTY_LICENSES.md)；保留衬衫/鞋纹理与网格，文件本地哈希核对，不随仓库再分发。本阶段不是多视角真人扫描、ARKit 真值或布料动力学。

## 重建及实际验收

| 环节 | 观测结果 | 边界 |
|---|---:|---|
| GNM Head ↔ Body | 17,821 顶点精确双射；35,324 三角面集合一致 | 基于邻接标签细化及对称候选匹配，而不是假定编号一致 |
| 两视角共享身份 | 253 身份系数；每视角独立表情、相机 | 拟合虚构设计图，非实机精度 |
| 头身中性空间迁移 | 构造目标的留出皮肤点中位差 9.468 mm → 0 mm；P95 10.765 mm | 中位零由精确残差构造获得，不能解释为扫描误差；颈部渐变有残差 |
| 连续颈部边界 | 110 点残差为零；三角面积非退化比例 100% | 未保证所有表情无自交 |
| 眼关节位置 | 最大 3.199 mm 校正 | 按拟合中性头部对齐 |
| 两视角照片覆盖 | 7,336 顶点有投影置信值；侧面混合超过 0.1 的 1,778 点 | 照片含原光照，非真正反照率；遮挡使用透视 Z-buffer |
| 独立服装 | 衬衫 8,426 顶点、8,336 四边面；鞋 1,594 顶点、1,532 四边面 | 22 个源骨映射至 GNM，绑定同一缓存 SHA；尚无布料碰撞/模拟 |
| 头部与皮肤 | 95,000 头发曲线、180 根眉毛、185 根睫毛 | 原生渲染曲线与独立眼球材质，非专业手工梳理 |
| 口腔 | 材料 ID 图确证蓝色 mouth_sock 遮挡下唇；内部最多后退 12 mm，58 个共享边界点不移动 | 有限渲染纠正，不是口腔物理模型或实测闭唇 |
| 稳定纹理 | 0/30/55 三个变形帧实际 mesh 的 rest_position、前/侧 UV 数组字节一致 | 非运动后的像素一致性保证 |
| 输出 | 1440×1440 肖像 96 spp；1280×720 全身 48 spp | 保存 PNG、BLEND；实际视觉仍有耳朵、颈接缝、头发形状与眼神问题 |

扫描参考的独立分支用 40 个人脸系数和空间留出集进行稳健拟合，739 留出点最近顶点距离中位数 4.155 → 3.702 mm、P95 8.546 → 7.769 mm。该数值仅为采样匹配指标，非真实身份或计量标定。

## 本地复现（已存在的本机素材）

```bash
export GNM_PYTHON="$HOME/Work/gnm/GNM/.venv/bin/python"
export PYTHONPATH="$PWD/assets/vendor/GNM:$PWD/scripts"
# 将自己持有并允许使用的同一角色正、侧照片放在 multiview 目录。
"$GNM_PYTHON" -B scripts/fit_photo_head.py --input assets/reference/multiview --landmarks vit_large --dest assets/reference/multi-fit
"$GNM_PYTHON" -B scripts/head_body_correspondence.py --photo-fit assets/reference/multi-fit/00-front.npz --dest assets/reference/photo-body-multi.npz
"$GNM_PYTHON" -B scripts/prepare_character.py --identity assets/reference/photo-body-multi.npz --audio output/kokoro.wav --cues output/kokoro-aligned.json --gaze-yaw .12 --gaze-pitch -.015 --acting-style natural --dest assets/character-photo-multi-natural-cache.npz
"$GNM_PYTHON" -B scripts/fit_garments.py --cache assets/character-photo-multi-natural-cache.npz --identity assets/reference/photo-body-multi.npz --dest assets/garment-photo-multi-natural-cache.npz
opts=(--cache assets/character-photo-multi-natural-cache.npz --garment-cache assets/garment-photo-multi-natural-cache.npz --groom-style natural --photo-fit assets/reference/multi-fit/00-front.npz --photo-reference assets/reference/multiview/00-front.png --photo-map assets/reference/photo-body-multi.npz --photo-side-fit assets/reference/multi-fit/01-threequarter.npz --photo-side-reference assets/reference/multiview/01-threequarter.png)
.blender-venv/bin/python -B scripts/blender_character.py "${opts[@]}" --frame 0 --shot portrait --size 1440 --samples 96 --hair 95000 --dest output/photo-multi-final
.blender-venv/bin/python -B scripts/blender_character.py "${opts[@]}" --frame 0 --shot body --size 1280 --samples 48 --hair 60000 --dest output/photo-multi-final
.blender-venv/bin/python -B scripts/blender_character.py "${opts[@]}" --animation --start 22 --end 70 --shot portrait --size 768 --samples 32 --hair 70000 --dest output/photo-multi-motion/frames
```

实际渲染输出保留在本机 output 目录。建议下一阶段：对口腔与耳颈进行多视角表面遮挡诊断，改善几何而非仅换色；重建专用 PBR 反照率、粗糙度与微法线；手工/导向发束而非均匀曲线；衣物碰撞与二级动态；用真实口型参考验证表情，与固定相机、灯光进行 A/B 审查。已独立对齐一份有许可的真人普通话 WAV，5.904 秒、39 phones 区间，旧角色全片实际解码为 142 帧（24 fps，960×540）；去掉 FFmpeg `-shortest` 防止截掉最后一帧。不能据此宣称新角色口型已经达到真人级。

回归：16 个 Python 测试、2 个 Node 测试通过。口腔内部纠正增加固定共享边界和拒绝异常拓扑测试；所有 Python 源文件 AST 解析、diff whitespace 检查通过。

连续片段验收：实际渲染源帧 22–69（48 张 PNG，768×768，32 spp，24 fps），PCM 24 kHz 从第 22 帧对应样本开始裁 48,000 样本，H.264/AAC MP4 全量视频解码恰好 48 帧、2.00 秒，音轨解码成功。抽查开口、眨眼和闭嘴时刻，口腔大块异常已消失，但眨眼闭合、牙齿暴露、耳颈及发际仍需改造，尚非照片级动作。不是整段实拍，也不是新角色的真人语音驱动验证。

## 后续解剖保真 A/B（同一天，追加）

双视角残差对耳区中位位移约 14.7 mm，导致耳缘不自然。新增 `scripts/refine_photo_anatomy.py` 作为可选后处理：左右各 527 顶点通过 proper rigid fit 保留 Body 耳廓自身形状，在距离耳区 16 mm 内渐变；保留颈部原生先验，并保持原零残差点不动。两个耳廓内部全点对距离最大变化分别为 0.000220、0.000207 mm（浮点数值验证），原零残差点最大改动为 0，所有三角形非退化；这不是耳廓实测尺寸精度。拒绝反射矩阵，并保留原照片拟合缓存可回退。

```bash
"$GNM_PYTHON" -B scripts/refine_photo_anatomy.py --source assets/reference/photo-body-multi.npz --dest assets/reference/photo-body-multi-anatomy.npz
# 用该 identity 重新 prepare_character、fit_garments，确保重生成两份同源缓存。
# photo-map 也使用 photo-body-multi-anatomy.npz，reference 路径保持原两张图。
# --photo-groom crop 可选择另一版短发，默认仍为 reference 风格。
```

实际同相机对比，耳缘扭曲和部分颈部褶皱减少。深棕虹膜选项、降低照片版头发轮廓光、前额投影渐变、发丝走向变化都已实际试渲染。另一轮连通发区蒙版在侧脸产生黑色拉伸；另一次肩部裁剪使衣领出现锯齿，均未保留。最终 1440×1440 / 96 spp 渲染路径保留在 `output/photo-anatomy-final`，仍存在发际线纹理、衣领、眼睑运动等缺陷；未宣称电影级。完整回归现在为 19 个 Python 测试和 2 个 Node 测试。

## 发际线专项修正（同日 13:35）

诊断：用同一旧版 BLEND/相机实渲染两次，首先仅隐藏 Scalp groom 发丝、其次停用 scalp_weight 染色。前者显示油亮的整块深色头皮，后者仍显示眉上与鬓角黑色发丝污染，说明照片投影与头皮染色分别造成不同缺陷，不能仅提高毛发数量。两个诊断 PNG 在本机 `output/photo-anatomy-final/`。

新增可选 `--photo-mattes configs/fictional-actor-skin-mattes.json`，明确绑定两张虚构参考原图 SHA-256 与像素尺寸。每视角单独手工标注只允许皮肤区域，边界仅向内羽化 13 px（耳廓、眉毛局部补区 9 px）。逐像素分别计算前、侧权重并重新归一化色彩，任一视角被排除时不会继续参与另一视角的颜色混合。补区用同样的投影置信值；相片与蒙版不匹配即拒绝。头皮过渡与曲线采样概率共享一个连续的静止空间密度场；发根附近发丝长度和高度逐步收缩，头皮染色系数最高 0.38，原生头皮/耳区范围仍保留。前脸皮肤采样的线性颜色中位数约 (0.60,0.38,0.29)，作为缺失区域艺术调色参考而不是实测反照率。源码配置不含图像。

复现：复用前节 ear anatomy 两个缓存和 photo-map，追加上面的 `--photo-mattes`，`--hair 120000 --frame 0 --size 1440 --samples 96 --shot portrait --dest output/photo-hairline-final`。实际保存 1440² 肖像与 900² 三分之二侧视（48 spp），读取 BLEND 验证 120,000 条原生曲线、头皮权重 min=0、max=0.38。额前大片发毛污染消失，侧视也可看到根部渐变；眉毛及被遮罩的侧头皮区域仍缺少真实细节，发型仍为简化程序梳理。不能宣称电影级或已验证动态穿透。21 个 Python 测试与 2 个 Node 测试通过。

## 发缝专项（同日 13:41）

用户要求再优化发缝；同相机俯视旧版暴露出宽、直的亮色条带。保留既有照片蒙版与 120,000 根总数，新增静止空间有弧度的分缝场：有符号距离、4.2 mm 高斯带、冠部渐变；该场同时调节局部根采样概率、根部上升曲线、两侧的离缝方向与少量交叠短发。分缝两侧的根阴影渐变更强、中央不加额外染色，避免用整条黑纹掩盖问题。实际读取最终 BLEND 仍为 120,000 根，头皮染色最大实际值 0.5173。保留旧版和两轮候选。

用完全一致的俯视机位、灯光、720²、32 spp 对比旧版与最终版，固定取显示图像 ROI `x=170:303,y=158:354`，显示亮度 >0.36 的像素由 2,026 降至 782（仅图像指标，受光照和局部根阴影共同影响，不能解释为物理裸露面积）。另实际生成 1440² 正面 96 spp 和 720² 三分之二侧视。图像和工程在 `output/photo-part-final/`，源码不包括渲染素材。曲率及带宽测试增加一项；22 个 Python 测试和 2 个 Node 测试通过。发型仍是程序毛发，尚无动态梳理仿真或电影级质量认证。

## 参考图匹配专项（同日 14:10）

用户指出当前三维人物与生成的参考图明显不一致。回查 Prediction 原始数据，发现此前只迁移 253 个身份参数，没有迁移 383 个拟合表情参数。正面拟合表情相对身份中性网格的最大顶点变位 6.149 mm；上唇中位 3.076 mm、最大 4.106 mm，下唇中位 2.407 mm、最大 3.246 mm，眼眶中位约 1.850 mm。新增可选 `--photo-expression-baseline` 迁移参考表情的绑定空间残差，依旧验证 17,821 双射顶点、35,324 三角面、110 零残差点与非退化面积。原身份拟合及旧版保留。该变换不是实测几何精度，且大表情基准不应直接叠加驱动。

实际 0 帧 A/B：旧版唇部可见大面积浅白露齿，新版参考表情基线明显改善。实际眨眼 30 帧，使用眼白标识绿色的材质 ID、相同旧相机、相同 AgX 色彩设置、900²、8 spp，固定 ROI x=275:581,y=390:453，绿色显著像素数为旧身份峰值0.85时560、旧身份峰值1.0时327、参考表达基准峰值1.0时6。仅限该帧和影像指标，不能推广为零穿透、真实睑缘测量或全部驱动安全。`--blink-peak` 限制合法 [0,1] 区间，避免超范围强推变形。

新增 `--photo-scan-detail`：在照片基色之上可选引入已授权 Lee Perry-Smith 扫描的高通 4K 高度、切线法线和镜面艺术重映射；保留照片颜色不应用其他身份的扫描颜色。实际映射中位最近距离 3.503 mm、P95 9.049 mm，7,077 顶点有详细层置信度，保护 2,982 眼口/眉等语义顶点；对相同近景 A/B 可见效果较轻，仍不等于真实 PBR 反照率恢复。与 `--scan-fit` 的完整扫描身份分支不同，只验证跨身份艺术细节映射。

新增 `--reference-look`（仅 portrait）：约束正面轻灰背景、曝光、光照与深炭色服饰风格；用网格三角形裁切和边插值制作独立圆领衣壳与随动领边，而不是照片衣服或更换脸皮。参考造型的头发较平、非对称毛流和调整后的高光。原有衣服、头发和镜头保留可回退。仍需更逼真专业发束、独立反照率和粗糙度、太阳穴与眉眼细节；绝不声称已达到照片级匹配。实际输出 `output/photo-reference-look-v2/portrait.png`，`output/reference-real-final/portrait.png`；对照图 `output/photo-reference-look-v2/reference-comparison.png` 左图明确是虚构设计参考，中间和右图实际三维渲染。

```bash
# 继续使用前述 GNM_PYTHON 和 PYTHONPATH。
"$GNM_PYTHON" -B scripts/head_body_correspondence.py --photo-fit assets/reference/multi-fit/00-front.npz --photo-expression-baseline --dest assets/reference/photo-body-expression.npz
"$GNM_PYTHON" -B scripts/refine_photo_anatomy.py --source assets/reference/photo-body-expression.npz --dest assets/reference/photo-body-expression-anatomy.npz
"$GNM_PYTHON" -B scripts/prepare_character.py --identity assets/reference/photo-body-expression-anatomy.npz --audio assets/mfa-real-corpus/speech.wav --cues output/real-aligned.json --gaze-yaw .025 --gaze-pitch -.010 --acting-style natural --blink-peak 1 --dest assets/character-reference-real-cache.npz
# renderer 使用新的 cache、photo-map，原有两张 photo-mattes；
# --photo-scan-detail assets/scan-identity-refined.npz --reference-look --groom-style natural 不使用旧 garment-cache。
# --animation --start 18 --end 66 --shot portrait --size 768 --samples 24 --hair 90000
```

真实普通话录音是有许可的 Common Voice zh-CN_22099416（见上游许可和上一阶段验证），角色是虚构人物，非录音人的肖像或声音克隆。真实音频峰值对齐绑定原 WAV SHA，参考角色 142 帧源缓存，实际渲染18–65帧=48张PNG；从48 kHz PCM第36,000个采样起截取96,000采样，H.264/AAC合成全量视频解码48帧/2秒，音频解码通过。切勿据此声称音素精确重建了真人的三维面部运动。

重绑定之前 CMU 真实动作的原关节旋转/根轨，用新参考表达中性网格与对应关节进行 GNM 原生蒙皮。缓存71帧、24 fps，根位移4.453936 m，脚部顶点与旧同一源运动中位差0.000068 mm、最大0.001431 mm，仅说明此次替换主要位于头部且旧数值轨迹保持，不是独立真实地面接触证明。全身渲染另验收，不将框架输出缓存当视频。新增两个圆领几何测试，24个 Python 和2个 Node 测试通过。

完整经验与下一次质量门禁沉淀：[digital-human-production-playbook.md](digital-human-production-playbook.md)。

全身重绑定验证后，实际连续生成源帧0–70共71张1280×720 PNG，16 spp，24 fps；H.264 全量解码71帧。仍使用上游授权的 CMU 08_03 步行动作，前后两版共享源旋转轨与根轨，服装为先前独立 CC0 衣物（不是参考近景的圆领壳），无真实接触/布料仿真保证。已验收新 `compare_visual.py` CLI 的同机位图像计数与输入哈希功能，25 个 Python + 2 个 Node 测试通过。

## 逐项细节精修（同日 14:26）

- 眉弓：可选 `--artist-brows`，使用前参考图绑定 SHA 的两条手工眉弓曲线，采样像素根点，通过源投影三角面的二维重心坐标回到三维皮肤。重叠候选取前方表面，离开合法三角形拒绝而非编造根。实际 800 根全部成功绑定；内粗外细，曲线沿眉弓生长。第一轮 1,100 根过于像硬描线，已减量增宽并比较。仍需自然密度和真实毛发材质标定。
- 眼球：可选 `--reference-eyes`，根据实际拟合的前图两眼虹膜投影环采样，明确将 Blender 返回的 sRGB 编码像素转换到线性，排除明亮的烘焙 catchlight 与深色瞳孔再估计平均颜色。实测线性 RGB (0.050516,0.026781,0.018512)，作为程序虹膜色调目标。独立眼白 UV、淡暖的径向色素与少量程序血管变化保留原生眼球和角膜几何，不是实测眼球纹理。
- 太阳穴：可选 `--skin-microtile`（要求已许可扫描 detail），从相同扫描的干净脸颊高通块提取 128² 色彩细节、512² 高度，镜像形成连续重复边界，绑定空间 box 投影。6,608 皮肤顶点存在非零权重，2,982 语义保护点为零。第一轮直接转移 RGB 带来明显红色斑痕，拒绝并改为仅低幅度亮度高频、减小微凸强度。新图的皮肤空白部分略有微纹理，不复制 donor 身份，不是物理标定的 PBR。
- 静息口唇：尝试原生 .18 lip_pressor，中心唇边间距代理仅从0.7878降至0.7825 mm，实际露齿反而增大，未保留。新可选 `--rest-lip-contact-mm 1.0` 是局部软组织绑定空间修正，靠近上下唇的皮肤分别朝内移动，嘴角和口腔内表面不移动；休息门控在开口与已有双唇音闭合时关断。与原真实录音缓存独立对照，99 个门控为零的帧顶点逐值完全一致，所有牙齿顶点不动，最大顶点修正0.7001 mm。实际高分辨率局部露齿减少，仍不保证全时段无碰撞。
- 另一个非对称刘海贝塞尔导向候选的实际轮廓变化不显著，且未能证明穿透改善，保留临时渲染但没有提交该候选。

输出 `output/reference-lip-contact/portrait.png` 1440²/96 spp，`detail-ab.png` 为同机位实际局部原图比较；`output/reference-details-blink/portrait.png` 为真实录音源第30帧 900²/32 spp，说话+闭眼位置眉毛随动。继续保留前版真实语音片段，未重新全长渲染该细节版。29 个 Python 测试与 2 个 Node 测试通过。

```bash
# 从前一批真实录音缀合的生成命令追加：
# prepare_character.py --rest-lip-contact-mm 1.0 --dest assets/character-reference-lip-contact-cache.npz
# blender_character.py 对应 --cache，参考风格其余选项不变再追加：
# --artist-brows --reference-eyes --skin-microtile
```

## 圆领与颈部诊断（同日 14:48）

新增仅在参考造型有效的可选 `--fitted-collar`，服装壳体裁切拓扑保持，独立悬浮的领边环替换为同一衣壳的连续绑定深度场和逐像素周期罗纹，高度基于同一裁切面。第一次候选存在小缺口，量化发现三个裁切顶点的面积加权法向模长低于旧 1e-8 截断阈值；在 2.2 mm 目标下实际最小外移仅约 0.025 mm。修复法向归一化（非退化法向严格单位化）后，真实语音缓存 142 帧、全部 238 个裁切边点的外移长度范围 2.199943–2.200057 mm，衣壳 17,330 三角面。距离正确不代表布料没有体积交叠；没有全帧碰撞证明。

均匀材质诊断 `output/neck-diagnostic/uniform-front.png` 和 `uniform-side.png` 显示部分颈部阴影来自现有几何/灯光。照片权重降低候选 `output/reference-fitted-collar/neck-color-trial.png` 损失低颈皮肤结构且未解决过渡问题，拒绝保留。耳、颈和毛发的本批几何保持不变。

复用上一批命令追加 `--fitted-collar`，正面 1440²/96 spp/120,000 根发丝；第55帧新姿态实际渲染 900²/48 spp/90,000 根，输出 `output/reference-fitted-collar-final-pose/portrait.png`。同机位正面和三分之二角度比较见 `output/reference-fitted-collar-final/collar-ab.png`，后者前后均 900²/48 spp。新图不是电影级验收完成。新增回归包含跨周期边界的纹理场及亚毫米裁切三角形单位法向，公开仅提交源码及验证记录。

最终视觉仍可见正面领口很小的黑点以及侧边浅缝：单位法向修复消除了已确认的数值错误，但没有证据证明所有视觉缺口来自该错误；仍需检查接触区域及壳体交叠。新方案总体降低旧悬浮环的塑料管观感，不宣称彻底消缝。31 个 Python 测试和 2 个 Node 测试通过。

## 导向发束四轮否决试验（同日 15:24）

同一原生根数 120,000，首先对沿椭球代理的长曲线做真实皮肤 BVH 采样纠正（55,942 个主动发根、671,304 个控制点，22,671 个低于 .18 mm 代理间隙，纠正后 14 个仍低于 -.1 mm，最大推回 21.997 mm；明显过长刘海，否决）。缩短弧长和冠部范围后的第二轮 39,971 个主动发根、479,652 控制点、1,657 个低于间隙、纠正后 0 个残余代理负值，仍明显帽状。第四轮保留双尺度锁束及 7,658 根从原根数拆分的略抬升高光纤维，总根数保持。

```bash
.blender-venv/bin/python -B scripts/audit_groom.py \
    output/reference-fitted-collar-final/portrait.blend \
    output/reference-guided-locks-v4/portrait.blend \
    output/reference-guided-locks-v4-pose/portrait.blend \
    --dest output/reference-guided-locks-v4/bind-and-pose-audit.json
```

实际根点最近三角面距离：基线与候选 5,218 根抽样中位 0.1200 mm，最大约 0.12013/0.12015 mm；第55帧 90k 根抽样 3,914 根最大 0.12013 mm。非根点代理低于 -.1 mm 的计数，基线 0/62,616，候选 1/62,616，第55帧候选 0/46,968。不同组拆分次序导致采样并不一一对应，不能推断每根一对一变化。候选新形状仍不符合参考图的细发丝审美且上述代理不满足不退化门槛，未合入主线。候选工程、四轮图像和源代码保存在本机 output/reference-guided-locks-v*/，第四轮 renderer.patch 及两份新源/测试在 experimental-source；只提交可复用曲线审计脚本与本次反例记录。该工具限固定肖像机位及姿态，非全段碰撞检测。
