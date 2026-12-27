# 念影 3D · EchoSoul 3D Avatar

<p align="center">
  <strong>面向临终关怀与亲情陪伴的单图实时 3D 高斯数字人语音对话系统</strong><br/>
  <em>One-Shot Photorealistic 3D Gaussian Head Avatar &amp; Hands-Free Cloned-Voice Companion for Hospice Care &amp; Memorials</em>
</p>

<p align="center">
  <a href="#核心功能">核心功能</a> •
  <a href="#系统架构">系统架构</a> •
  <a href="#界面与交互设计">界面设计</a> •
  <a href="#五外部工具说明与自配置部署指南">快速部署</a> •
  <a href="#xr-头显演进路线">Pico / Vision Pro 路线图</a> •
  <a href="#伦理与隐私声明">伦理声明</a>
</p>

<p align="center">
  <img src="./assets/demo_screenshot.jpg" alt="EchoSoul 3D Avatar 系统效果截图" width="100%" />
</p>

---

## 一、项目背景与初心

在临终关怀与老年陪伴场景中，亲人之间常常面临两个深切的遗憾：
1. **病床上的老人渴望随时见到远方的子女**，但日常视频通话受限于时间、精力与网络；
2. **家属希望在亲人离世前留存一份有温度的数字形象**，让未来思念时仍能看到熟悉的面庞、听到熟悉的声音、聊一聊家里的日常。

但在真实医疗与家庭环境中，往往**没有专业动捕棚、也采集不到大量多视角数据**——可能只有一两张手机照片和一段十几秒的日常录音。

**EchoSoul 3D Avatar（念影 3D）** 正是为此打造的端到端开源原型：只需 **1 张正面照片 + 10 秒现场录音**，即可快速生成可 360° 自由旋转的 **3D 高斯立体头像（3D Gaussian Splatting）**，并结合 **零样本声音克隆 + 大语言模型记忆注入 + 全自动免手操语音对话（VAD）**，在网页端直接实现自然、低延迟的亲情对话体验，并原生兼容后续向 **Pico / Apple Vision Pro** 等空间计算头显的迁移。

---

## 二、核心功能

### 1. 单图快速重建 3D 立体头像（支持摄像头现场拍照）
* 支持**上传本地照片**或直接调用电脑**摄像头现场拍照**（内置椭圆人脸对齐引导框，自动正方形裁剪）。
* 基于 **LAM-20K（Large Avatar Model）** 与 **FLAME 参数化人脸跟踪**，单张照片即可在秒级~数十秒内重建出高写实 3D 高斯人头，并通过 Blender 自动绑定 **ARKit 52 维标准表情骨骼**，导出轻量化 WebGL 资产包（`.zip`，约 7MB）。

### 2. 10 秒零样本声音克隆（自动转写，无需手打参考文本）
* 点击录音直接对着麦克风说 5~10 秒日常话语。
* 后端自动通过 **SenseVoiceSmall** 识别参考文本，并注册到 **F5-TTS** 零样本语音克隆引擎，让 3D 头像真正用**本人（或亲人）的音色与语调**开口说话。

### 3. 全自动免手操自然语音对话（实时 VAD）
* 告别“按住说话 → 松开发送”的机械交互：只需点击一次 **「开启自然语音对话」**，浏览器端通过 Web Audio API 实时检测人声活动（带可视化音量条）。
* **开口自动录制 → 停顿约 1 秒自动识别与回复 → 回复播放时自动防回声静音 → 说完自动继续聆听下一句**，实现像真人聊天一样的连续自然对话（同时保留文字输入备用）。

### 4. 360° 立体 WebGL 实时渲染与同步口型微表情
* 右侧 3D 舞台基于 **3D Gaussian Splatting WebGL 渲染器**，在普通浏览器即可流畅渲染真人级立体头像。
* 支持**鼠标左键 360° 自由拖动旋转、滚轮缩放、双击复位视角**。
* 待机状态具备自然周期眨眼与柔和微笑；开口说话时，后端根据合成语音的频谱与能量实时生成 **30 FPS ARKit Blendshape 表情序列**，驱动下颌开合、唇形变化与眉眼微动。

### 5. 可定制角色记忆与温暖人设
* 左侧提供可实时编辑的**角色人设与家庭记忆输入框**，可填入亲人的称呼、性格、口头禅与共同回忆，由 **DeepSeek** 对话引擎生成口语化、克制且富有生活气息的回复（单轮端到端总延迟约 **2.5~3 秒**）。

---

## 三、系统架构

```mermaid
flowchart LR
    subgraph Browser["网页前端 (Browser / WebGL)"]
        A1["拍照 / 上传照片"]
        A2["现场录音 (声音样本)"]
        A3["VAD 全自动语音对话"]
        A4["3DGS WebGL 立体舞台\n360° 旋转 · 30FPS 口型驱动"]
    end

    subgraph GPU0["GPU 0 · 3D 头像生成引擎"]
        B1["FlameTracking\n人脸检测 / 抠图 / 关键点拟合"]
        B2["LAM-20K\n单图 3D 高斯重建"]
        B3["Blender 4.0\nARKit 52 骨骼绑定 & ZIP 导出"]
    end

    subgraph GPU1["GPU 1 · 语音与克隆引擎"]
        C1["SenseVoiceSmall\n高精度中英文语音识别 (ASR)"]
        C2["F5-TTS\n零样本声音克隆 (TTS)"]
        C3["Audio-to-ARKit\n30FPS 口型与微表情提取"]
    end

    subgraph LLM["对话大脑"]
        D1["DeepSeek API\n角色人设 · 家庭记忆 · 多轮对话"]
    end

    A1 -->|POST /api/generate_avatar| B1 --> B2 --> B3 -->|avatar.zip| A4
    A2 -->|POST /api/set_voice| C1 -->|ref_audio + ref_text| C2
    A3 -->|POST /api/chat| C1 --> D1 --> C2 --> C3 -->|WAV + Blendshapes| A4
```

### 核心技术栈
| 模块 | 技术选型 | 说明 |
| :--- | :--- | :--- |
| **单图 3D 头像生成** | [LAM-20K](https://github.com/aigc3d/LAM) + Blender 4.0 | 单图生成可驱动 3D 高斯人头，导出标准 ARKit 绑定资产 |
| **浏览器 3D 渲染** | `gaussian-splat-renderer-for-lam` + 自定义 360° 轨道相机 | WebGL 实时渲染 3DGS，支持旋转、缩放、双击复位 |
| **语音识别 (ASR)** | [FunASR / SenseVoiceSmall](https://github.com/FunAudioLLM/SenseVoice) | 本地 GPU 推理（~0.2s），支持中文、英文及多种口音 |
| **零样本声音克隆** | [F5-TTS](https://github.com/SWivid/F5-TTS) | 5~10 秒样本即可克隆音色，单句合成 ~2 秒 |
| **对话大脑 (LLM)** | DeepSeek API (`deepseek-chat`) | 支持自定义亲情人设与多轮对话记忆，响应 ~0.7 秒 |
| **服务端 & 前端** | FastAPI + 原生 HTML5 / Web Audio API (VAD) | 轻量无构建依赖，开箱即用 |

---

## 四、界面与交互设计

网页采用**深色沉浸式左右分栏布局**（适合长时间温和陪伴与高对比度 3D 展示）：

* **顶部状态栏**：实时显示 3D 头像引擎、语音识别、声音克隆三大模块的显存就绪状态指示灯。
* **左侧采集与控制面板（400px）**：
  1. **① 照片采集卡**：人像预览框 + `📁 选照片` / `📷 摄像头拍照`（带椭圆人脸对齐引导框）+ `生成 3D 立体头像` 与实时计时器。
  2. **② 声音克隆卡**：一键录音录入 5~10 秒声纹样本，自动显示识别文本与回放条。
  3. **③ 角色人设与记忆卡**：随时编辑身份、称呼、性格与家庭故事。
  4. **④ 对话记录区**：气泡式展示每轮对话内容与各环节耗时（ASR / LLM / TTS）。
* **右侧 3D 立体舞台（自适应全高）**：
  * 顶部悬浮状态胶囊（`待机中` / `自然对话中` / `正在听你说话` / `正在思考与合成` / `正在说话`）与操作提示。
  * 中央 3D 高斯渲染画布，支持 360° 自由旋转与缩放。
  * 底部固定交互栏：`🎙️ 开启自然语音对话` 按钮 + 实时音量条 + 文字输入框。

> 项目官网展示页已内置在 [`docs/index.html`](./docs/index.html)，开启 GitHub Pages（选择 `main` 分支 `/docs` 目录）即可自动发布在线介绍主页。

---

## 五、外部工具说明与自配置部署指南

本仓库只包含**轻量化整合框架（`webapp/backend.py` + `webapp/index.html`）**，不包含大模型权重和第三方底层库。使用前，请按下方清单**自行配置**以下 5 个核心外部组件：

| 功能模块 | 使用的开源工具 / 服务 | 需要自行配置的内容 | 对应环境变量 |
| :--- | :--- | :--- | :--- |
| **1. 单图 3D 头像重建** | **[aigc3d/LAM](https://github.com/aigc3d/LAM)** (`LAM-20K`) | 克隆代码、编译 4 个 CUDA 渲染扩展 + FaceBoxesV2、下载 `LAM-20K` 与 `LAM-assets` 权重 | `LAM_ROOT` |
| **2. 3D 骨骼绑定与导出** | **Blender 4.0.2** + **Autodesk FBX Python Wheel** + `sample_oac.tar` | 下载 Linux 版 Blender 4.0.2、安装 `fbx` wheel、解压 OpenAvatarChat 模板到 `LAM/assets/` | `BLENDER_PATH` |
| **3. 语音识别 (ASR)** | **[FunASR / SenseVoiceSmall](https://github.com/FunAudioLLM/SenseVoice)** | 安装 `funasr`，下载 `iic/SenseVoiceSmall` 权重 | `SENSEVOICE_DIR` |
| **4. 声音模拟 / 零样本克隆 (TTS)** | **[F5-TTS](https://github.com/SWivid/F5-TTS)** (`F5TTS_v1_Base`) | 安装 `f5-tts`（含 `vocos`、`rjieba`），下载 `model_1250000.safetensors` 与 `vocab.txt` | `F5_CKPT` / `F5_VOCAB` |
| **5. 对话大脑 (LLM)** | **[DeepSeek API](https://platform.deepseek.com/)**（兼容 OpenAI 接口） | 自行在 DeepSeek 开放平台申请 API Key | `DEEPSEEK_API_KEY` |
| **6. 音频转码与网页渲染** | **`ffmpeg`** + **`gaussian-splat-renderer-for-lam`** | 服务器需安装系统工具 `ffmpeg` 与 `zip`；前端 3D 渲染器通过 ESM CDN 自动加载，无需本地构建 | — |

---

### 硬件与系统要求
* **GPU**：NVIDIA GPU（建议 ≥ 16GB 显存；双卡 24GB/32GB 可分别部署 3D 生成与语音引擎）
* **系统**：Ubuntu 22.04 + CUDA 12.x + Conda (Python 3.10) + `ffmpeg` + `zip` + `libglm-dev`

### 分步配置教程

#### Step 1：基础环境与系统依赖
```bash
# 系统工具（音频转码、打包、GLM 头文件）
sudo apt-get update && sudo apt-get install -y ffmpeg zip libglm-dev

# 创建独立 Conda 环境
conda create -n avatar_demo python=3.10 -y
conda activate avatar_demo

# 安装 PyTorch 2.3 (CUDA 12.1) 与 xformers
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121
pip install xformers==0.0.26.post1 --index-url https://download.pytorch.org/whl/cu121

# 安装本框架基础依赖
pip install -r requirements.txt
```

#### Step 2：自行配置 3D 重建引擎（LAM + Blender 4.0.2）
```bash
# 1. 克隆 LAM 并安装 Python 依赖
git clone https://github.com/aigc3d/LAM.git
cd LAM
pip install --no-build-isolation chumpy
pip install -r requirements.txt

# 2. 编译人脸检测扩展（FaceBoxesV2）
cd external/landmark_detection/FaceBoxesV2/utils/ && sh make.sh && cd ../../../../

# 3. 编译 4 个 CUDA 3D 渲染扩展（如未随 requirements.txt 自动装完）
# diff-gaussian-rasterization / nvdiffrast(@backface-culling) / simple-knn / pytorch3d

# 4. 下载 LAM 核心权重与资产（ModelScope 国内高速源）
modelscope download --model Damo_XR_Lab/LAM-assets --local_dir ./tmp/
tar -xf ./tmp/LAM_assets.tar && tar -xf ./tmp/thirdparty_models.tar && rm -rf ./tmp/
modelscope download --model Damo_XR_Lab/LAM-20K --local_dir ./model_zoo/lam_models/releases/lam/lam-20k/step_045500/

# 5. 下载 OpenAvatarChat 骨骼导出模板、FBX wheel 与 Blender 4.0.2
wget https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/data/LAM/sample_oac.tar
tar -xf sample_oac.tar -C assets/ && rm sample_oac.tar

wget https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/data/LAM/fbx-2020.3.4-cp310-cp310-manylinux1_x86_64.whl
pip install fbx-2020.3.4-cp310-cp310-manylinux1_x86_64.whl

wget https://download.blender.org/release/Blender4.0/blender-4.0.2-linux-x64.tar.xz
tar -xf blender-4.0.2-linux-x64.tar.xz -C ../software/
cd ..
```

#### Step 3：自行配置语音识别（SenseVoiceSmall）与声音克隆（F5-TTS）
```bash
# 下载 SenseVoiceSmall 中文/多语种语音识别模型
modelscope download --model iic/SenseVoiceSmall --local_dir ./models/SenseVoiceSmall

# 下载 F5-TTS 零样本声音克隆模型
modelscope download --model AI-ModelScope/F5-TTS --include 'F5TTS_v1_Base/*' --local_dir ./models/F5-TTS
```
> **提示**：如遇到 `f5-tts` 与 `LAM` 的依赖版本冲突（例如 `gradio` 或 `protobuf`），建议固定 `torch==2.3.0`、`numpy==1.23.0`、`transformers==4.41.2`、`protobuf==4.25.8`，并使用 `pip install --no-deps f5-tts` 单独安装 `f5-tts` 本体及其运行时依赖（`vocos`、`rjieba`、`pypinyin`、`torchdiffeq`、`x_transformers`、`ema_pytorch`、`hydra-core`、`cached_path`）。

#### Step 4：配置 API Key 与环境变量并启动
```bash
export DEEPSEEK_API_KEY="your_deepseek_api_key"
export HF_ENDPOINT="https://hf-mirror.com"
export LAM_ROOT="/path/to/LAM"
export BLENDER_PATH="/path/to/software/blender-4.0.2-linux-x64/blender"
export SENSEVOICE_DIR="/path/to/models/SenseVoiceSmall"
export F5_CKPT="/path/to/models/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors"
export F5_VOCAB="/path/to/models/F5-TTS/F5TTS_v1_Base/vocab.txt"

python webapp/backend.py
```

若部署在远程 GPU 服务器上，在本地电脑执行 SSH 端口转发后打开 `http://localhost:8000`（`localhost` 下浏览器默认允许调用摄像头与麦克风）：
```bash
ssh -N -L 8000:127.0.0.1:8000 user@your-gpu-server
```

---

## 六、XR 头显演进路线（Roadmap）

- [x] 单图快速重建 3D 高斯头像（LAM-20K）并导出标准 ARKit 绑定资产
- [x] 浏览器摄像头采集、零样本声音克隆（F5-TTS）与全自动 VAD 自然对话
- [x] 360° 自由旋转 WebGL 立体舞台与 30FPS 音频同步口型驱动
- [ ] **非标准病床照 / 老照片 2D 预处理管线**：集成人脸超分（CodeFormer）与遮挡物温和修复
- [ ] **深度语音表情驱动**：接入 `LAM_Audio2Expression` 提升情绪微表情与唇形精度
- [ ] **Pico / Apple Vision Pro 客户端**：基于 Unity（OpenXR / PolySpatial）原生加载同一套 3DGS 资产与空间音频，实现 1:1 沉浸式跨时空陪伴

---

## 七、伦理与隐私声明

本项目面向**临终关怀、亲情陪伴与数字纪念**等正向社会价值场景，使用时请务必遵循以下原则：
1. **知情同意**：采集老人或亲属的肖像照片与声音样本前，必须获得本人及家属的明确授权与知情同意。
2. **心理安全边界**：系统定位为“立体纪念相册 / 跨时空情感陪伴窗”，不应诱导使用者产生认知混淆；建议在对话提示词中保持温和、真诚与克制。
3. **数据本地化**：所有照片、3D 模型资产与声音样本均保存在本地/私有服务器，严禁未经授权上传或用于商业用途。

---

## 致谢

本项目基于并致敬以下优秀开源工作：
* [aigc3d/LAM](https://github.com/aigc3d/LAM) — Large Avatar Model for One-shot Animatable Gaussian Head
* [FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice) — 多语言高精度语音识别
* [SWivid/F5-TTS](https://github.com/SWivid/F5-TTS) — 零样本流匹配语音克隆
* [DeepSeek](https://www.deepseek.com/) — 高情商中文对话引擎
