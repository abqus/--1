# 人工智能概论 · 课程作业记录

本仓库按作业编号整理网页、代码、实现过程、AI 工具使用情况和学习体会。

<div align="center">
  <h1>我的 AI 学习档案</h1>
  <p>把想法变成作品，在尝试中记录判断与收获。</p>
</div>

## 个人信息

- 姓名 / 学号：孙辰 / 2662404036
- 班级：2班
- GitHub 用户名：abqus
- 仓库地址：https://github.com/abqus/--1
- GitHub Pages 地址：<https://abqus.github.io/--1/>

## 1. 任务

第 1 次作业要求建立 GitHub 仓库并用 README 记录学习过程。我制作了个人介绍网页，介绍 AI 工具的使用情况和 Pokémon Showdown 网页对战脚本。

这次作业让我练习整理仓库结构和介绍项目。网页展示作业内容，README 记录任务与实现过程；后续作业也按相同方式放入仓库。

## 2. 我做了什么

我根据作业说明整理个人信息和 README 内容，并制作个人介绍页。页面包含个人档案、项目记录、AI 工具使用情况和学习反思，配有三张工具使用截图。

网页采用白、粉、蓝渐变背景和卡片布局，分为个人档案、学习方向、脚本记录和过程反思四部分。

### AI 工具使用截图

下图记录了我使用 DeepSeek Harness、ChatGPT 和 WorkBuddy 的过程。截图中可见的账号标识、余额和疑似密码区域已遮挡。

<div align="center">
  <img src="assets/dsh-session.png" alt="DeepSeek Harness 工具界面截图，隐去账号标识和余额" width="32%">
  <img src="assets/ai-planning.png" alt="使用 ChatGPT 梳理作业要求的过程截图" width="32%">
  <img src="assets/workbuddy.png" alt="WorkBuddy 操作界面截图，隐去无关个人记录和密码信息" width="32%">
</div>

第 1 次作业页面是 `homework-01.html`，课程主页是 `index.html`，配图放在 `assets/`。GitHub Pages 页面地址为 <https://abqus.github.io/--1/>。

## 3. 卡在哪 / 我的判断

网页展示项目内容，README 记录任务、实现过程、工具分工和学习体会。图片通过相对路径引用，仓库中的目录结构需要保持一致。

## 4. 分工

WorkBuddy 和 ChatGPT 用于梳理作业要求、整理 README 与网页内容；DSH 用于编写 Pokémon Showdown 网页对战辅助脚本。我确定作业内容和脚本目标，并根据课程要求整理页面。

脚本读取队伍和对战数据，再根据当前局面评估可选行动。代码包括队伍解析、属性相克、速度与伤害估算、首发和强制换人选择等逻辑；部分招式、特性、道具和天气也会参与判断。使用率数据不可用时，脚本会采用简化的预测方式。实现过程分为数据读取、状态分析、规则计算和行动选择几个部分。

AI 工具用于整理思路和形成内容初稿；作业目标、项目背景与最终取舍由我确定。程序逻辑需要结合输入数据和运行结果检查。

## 5. 收获

这次作业让我认识到，AI 可以加快资料整理和代码起步，但生成结果仍需核对。检查程序时，我会关注输入数据、特殊情况和实际运行结果。

后续项目中，我会记录遇到的问题、修改原因和验证结果，并先完成核心功能，再补充细节。

## 网页预览

打开仓库中的 `index.html` 进入课程作业主页；第 1 次作业页面为 `homework-01.html`。网站地址：<https://abqus.github.io/--1/>。

---

# 人工智能概论 · 第 2 次作业：MLP 参数学习与可视化

## 作业页面

- 课程作业主页：[`index.html`](index.html)
- 本次交互演示：[`mlp-xor.html`](mlp-xor.html)
- 教师提供的 PyTorch 实现：[`code/xor_pytorch.py`](code/xor_pytorch.py)
- 教师提供的 TensorFlow 实现：[`code/xor_tensorflow.py`](code/xor_tensorflow.py)

## 任务与实现

本次作业围绕 XOR 二分类问题，观察一个 2-2-1 多层感知机（MLP）如何通过训练学习参数。数据由四组输入构成：`(0,0)→0`、`(0,1)→1`、`(1,0)→1`、`(1,1)→0`。隐藏层与输出层使用 sigmoid 激活，训练目标是让预测概率逐渐接近对应标签。

教师给出的 PyTorch 和 TensorFlow 文件分别演示了模型参数定义、前向计算、二元交叉熵损失、梯度计算和 Adam 更新。网页把同一 XOR 任务做成可交互的训练过程展示：可以播放训练、逐轮前进、拖动轮数或重置，查看网络中的权重与偏置、四种输入的预测概率以及损失曲线。源码文件放在 `code/` 中，便于对照两种框架的实现。

网页中的 JavaScript 演示用于展示参数随训练轮数变化的过程；PyTorch 与 TensorFlow 的原始 Python 文件单独保留，作为框架实现对照。不同框架对数值细节和优化器默认值的处理可能略有差别，因此网页曲线用于呈现参数学习过程，Python 文件则保留各自框架下的训练实现。

## AI 协作与个人核对

我使用 WorkBuddy 和 ChatGPT 梳理作业要求、规划页面内容，并使用 DSH 协助编写交互演示脚本。模型结构、XOR 数据、训练步骤和展示方式对应老师提供的文件；PyTorch 与 TensorFlow 源文件保存在 `code/` 目录中，网页演示用于展示参数变化、预测结果和损失曲线。

通过本次实验，可以观察参数如何参与前向计算、损失如何反映预测误差，以及梯度和优化器如何逐轮调整参数。交互页面将训练过程拆分展示，便于对照两种框架中的实现步骤。

---

# 人工智能概论 · 第 3 次作业：AI 音乐创作台

## 作业页面与源码

- 课程作业主页：[`index.html`](index.html)
- 本次交互页面：[`homework-03.html`](homework-03.html)
- Node.js 后端：[`api/server.mjs`](api/server.mjs)
- API Key 配置模板：[`api/.env.example`](api/.env.example)

## 任务与实现

本次作业制作一个 AI 音乐生成网页。用户可以选择 AI 自动写词、输入自己的歌词或生成纯音乐，再设置曲风、情绪和编曲补充、人声倾向、目标时长及下载格式。页面向后端发送创作参数；后端调用 Mureka Music v9，收到结果后返回音频链接，网页提供试听和下载。

作品使用现成的预训练音乐生成模型，不在本项目内训练音乐模型。输入歌词模式将歌词、曲风和人声倾向发送给模型；自动写词模式由模型根据主题提示生成歌词和歌曲；纯音乐模式生成没有人声的配乐。模型返回的链接为临时地址，生成结果应及时下载保存。

## 本地运行与 API Key 配置

1. 安装 Node.js 20 或更新版本。
2. 将 `api/.env.example` 复制为 `api/.env`。
3. 打开 `api/.env`，把 `TOKENHUB_API_KEY=` 等号右侧替换成 TokenHub 控制台中的 API Key。不要加引号，不要把真实 Key 写进 HTML、JavaScript 或 README。
4. 在仓库根目录打开终端，运行 `node api/server.mjs`。
5. 浏览器访问 `http://localhost:4173/homework-03.html`。

`.gitignore` 已排除 `api/.env`，因此真实 Key 不会随常规 Git 提交上传。若曾经把 Key 粘贴到公开网页、聊天或仓库中，应到服务控制台撤销旧 Key 并创建新 Key。

GitHub Pages 只托管静态文件，服务端 API Key 需保存在后端。在线生成需要将 `api/server.mjs` 部署到支持 Node.js 的服务，在服务环境变量中设置 `TOKENHUB_API_KEY`，并将 `homework-03.html` 开头的 `API_BASE` 设为后端 HTTPS 地址。后端的 `ALLOWED_ORIGIN` 设为 `https://abqus.github.io`。后端部署前，页面显示未连接状态并停用生成按钮。本仓库包含本地运行页面和后端源码，在线后端尚未部署。

## 功能边界与费用

- Mureka Music v9 接口不提供精确歌曲时长控制。页面的时长选项会写入创作提示，实际时长由模型决定。
- 自动写词接口使用曲风枚举；歌词模式支持歌词及自由格式的曲风、人声提示。页面的人声选项是性别倾向，不是特定歌手音色克隆。
- MP3 使用默认音频链接；若接口同时返回 FLAC 链接，可以选择 FLAC。若没有 FLAC 链接，页面会回退到 MP3。
- 生成请求会消耗 TokenHub 模型额度。生成首数可以选择 1 或 2；提交前应确认账户的服务状态和计费设置。

## AI 工具使用

WorkBuddy 和 ChatGPT 用于梳理作业要求、页面结构与 API 接入方案。页面由创作表单、音乐生成 API 调用和结果播放器组成。实际生成的歌曲及其时长、格式和运行情况，可在本地调用后补充记录。

接口依据：腾讯云 TokenHub 的 [Mureka 音乐生成文档](https://cloud.tencent.com/document/product/1823/138805)。
