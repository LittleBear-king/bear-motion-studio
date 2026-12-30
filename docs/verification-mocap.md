# 第三阶段：2026-12-30 本机验证

公开代码仓库不含任何原始媒体、模型权重、第三方纹理或捕捉数据。以下为已核验的项目本机资产与测试，不代表电影级交付。

## 真实动作捕捉

- CMU Graphics Lab Motion Capture Database, subject 8 trial 3 (walk), [目录](https://mocap.cs.cmu.edu/search.php?subjectnumber=8)，Bruce Hahne 的 2010 MotionBuilder-friendly BVH conversion，从 [NVIDIA nanolize 素材清单](https://github.com/NVlabs/nanolize/blob/8e7d3a89d32c5876847bc0dd93efb474f0e287f9/nano-code2video/harness/THIRD_PARTY_LICENSES.md) 的公开示例取得，SHA-256 341df8c3b8d99976e8fe320ddc3e1cd764f55ecac3165e69df07ef0e439b5ca5。CMU允许使用和改造、不得直接转售数据，即使转换格式。
- The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.
- 354 源帧包括1帧添加的校准T姿，剩余353帧约120 Hz；24fps 采样71帧。GNM 22 命名关节映射，保持未捕捉手指中立；IK前 FK 世界旋转矩阵最大误差 1.272e-6。单位比例按目标/源双侧大腿+小腿长度计算，约0.056528m/源单位，不是源演员的实际身高。
- 脚底指标是同一片段的启发式低速近地源踝部标记，不是地面真实接触。左19帧、右23帧标记；用相同掩码比较。旋转重定向后局部改进是艺术IK，无物理求解与接触标签。根位移4.4539m，最大骨盆下移5.58cm，IK不可达夹紧计数0。

| 足底代理 (仅同一段动画) | 左脚 before→after | 右脚 before→after |
|---|---:|---:|
| 鞋底近地标记时的中位高度 | 48.79→0.00013 mm | 69.37→8.16 mm |
| 相邻标记帧的水平速度中位数 | 0.10664→0.000132 m/s | 0.11316→0.04826 m/s |

最终 71 帧 1280×720、24fps H.264 视频完整解码，2.95s，无音轨。output/mocap-walk/walk.mp4，红利仅为该源动作代理指标，不代表所有动作都成功或绝对无滑动。

## 开放皮肤、发束和配准

来源 [MPFB许可证](https://github.com/makehumancommunity/mpfb2/blob/master/LICENSE.md) section C、[MakeHuman官方资产包](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html)，CC0 1.0。NVIDIA 示例 mesh、漫反射纹理 SHA-256 分别为 1532b7045fb2e4cf24e48248ee395f487d245a7658bdfe56d7838dfd72851b5d 和 f1bd85f571f2b7d95f03e44ddfca8212b7b86b34c0a859dea9027ba4e8d3dfe8。不是 GNM 原生资产；实际投影在 21,815 面，三维表面距离中位数约4.74mm，95百分位约21.48mm，不能用于真实身份还原。初次高采样图直接混合时出现眼周贴图错位，故增加 GNM 眼眶、眉区、唇周原生语义保护和距离羽化。旧图保留供对照，不将错误外观称为通过。90,000根发丝属于程序化造型实验。

## 口型

安装本地 Micromamba 2.10.0 与 Montreal Forced Aligner 3.3.10，项目自己的 assets/mfa-env、assets/mfa-root、assets/mfa-data，不修改系统。脚本可使用任何合法本地录音的长格式 TextGrid，哈希绑定准确的 WAV。MFA 资料：[安装](https://montreal-forced-aligner.readthedocs.io/en/v3.3.10/installation.html)、[普通话声学模型](https://mfa-models.readthedocs.io/en/latest/acoustic/Mandarin/index.html)、[普通话词典](https://mfa-models.readthedocs.io/en/latest/dictionary/Mandarin/index.html)。声学模型及字典 CC BY 4.0。

13个 Python 合成/离线测试通过（视觉映射、BVH通道顺序/父旋转、两骨长、范围夹紧、TextGrid缺口、重叠及时间边界）；2个 Node 测试通过。真正的外部人类录音时间对齐、专业 PBR 扫描纹理、原生可编辑骨骼控制及高精度布料/毛发仿真仍未验收。

### 实际口型对齐验收（区分音频时间与几何）

- MFA 3.3.10 在 Tree 上安装成功，受 GitHub API 限流后等待重置并下载官方模型，声学模型 SHA256 c4c91c499ada0de35346481d4af69c7328075ddb0ce16a8cfb19fc74d0401199，词典 SHA256 0881d4e338e26509d022992cb5b897ead24a176448f534481238cb3a7fe949f0。MFA 单文件入口触发上游分词器解包错误，改用已验收的语料目录 align 命令。未修改第三方安装目录。
- 4.50 秒 Kokoro 合成 WAV 得到40段独立音素区间，41个事件。MFA 的双唇事件：p 1.26–1.32s，m 1.96–2.03s；这是模型对齐而非人工逐帧金标准。用该 WAV 的 SHA-256 与完全不同的 WAV 做负向测试，已正确拒绝且未产生缓存。
- 真实录音：Mozilla Common Voice 15 zh-CN 22099416，CC0，[inclusionAI 公开演示说明](https://github.com/inclusionAI/Ming-3.0-asr/blob/main/examples/cases/README.md)；5.904s，48kHz，SHA256 978e46a482b8b2f3a2eb1ad1d5ee61b9eb0e3668e2627ec1b49d809a12bf21da，9个词典词均有匹配，39个音素区间，40个事件。驱动同一虚构人物产生142帧GNM网格。没有将录音发送到任何服务或克隆采集者的声音，亦不声称人物是其本人。

| 检查 | 旧闭唇映射 | 经GNM几何实算的闭唇映射 |
|---|---:|---:|
| p（第31帧，0基编号）中心唇缘距离代理 | 1.912mm | 0.138mm |
| m（第48帧） | 4.267mm | 0.137mm |
| 相邻开口复合元音（第35帧） | 19.684mm | 19.684mm |

静态参数搜索发现原 pressor 与 lips_toward 叠加过重，直接延长闭唇反而造成有符号过闭合。因此选择 jaw_drop=.02、左右 lip_pressor=.6、lips_toward=0，并将闭唇后的提前释放窗口缩到10ms。测量以模板中央各3个唇缘点间的质心距离为几何代理，无全唇碰撞认证或实人面部观测。用 scripts/verify_lip_geometry.py 可重放。四个受影响帧编号为30、31、47、48；其余104帧顶点不变。以上不是通用人物校准参数，需要对其他身份重新验证。

### 外观修复和动画场景

初版CC0纹理投影出现眼缘红斑，最终版本通过2982个眼缘、眉/唇周保护顶点剔除误投，7583个头部顶点采用非零混合，最大混合权重0.4824；1200像素、64 spp 的近景图实际检查眼周红斑消失。首次高质量渲染成功但最终报告变量重名导致退出错误，已修复并在384像素12 spp独立完整复跑。该图与90,000根新发束保存在 output/cc0-skin-parted/。贴图仍是1024漫反射，未声称真实皮肤微结构或商业级高保真。

真实动捕烘焙 Blender 场景 output/mocap-walk/walk-animation.blend 约38MB，71帧可拖动时间线；第1、36、71帧网格最大绝对误差 0、2.384e-7、4.768e-7m。镜头随根轨移动，未混入其他声音；不是原生可编辑骨架。14项Python单元测试和2项Node测试经复验。

最终经独立音素对齐、纹理与发束渲染的 1280×720/24fps 4.50s 合成语音视频完整解码108帧。由于原始渲染过程中完成闭唇校准，复制基线到新目录，仅重渲30、31、47、48四帧；逐一比较全部108 PNG 的 SHA-256，仅这4帧有变化，其他104帧字节不变。最终 output/cinematic-aligned-final/film.mp4；旧 output/cinematic-aligned/film.mp4 保留作基线。后续直接运行 run-aligned.sh 会使用校准后的新视素，不需分段手工修复。
