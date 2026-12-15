# 栖光 · 海獭数字人与 Web 前端

本目录收录 V32 的浏览器端代码、角色图集、软糯小海獭 A 的合成试听音频和前端测试。入口为 [companion/public/index.html](companion/public/index.html)。前端直接使用浏览器 ES 模块、WebGL、Canvas 和 Web Audio，无需安装 npm 依赖。

## 预览角色

在仓库根目录启动静态服务，端口可自行调整。

```bash
python3 -m http.server 18644 --bind 127.0.0.1 --directory digital-human/companion/public
```

浏览器打开 [本地预览](http://127.0.0.1:18644/)，可观察呼吸、眨眼、视线跟随和自主动作，点击星星灯或耳朵体验交互。请用 HTTP 服务打开页面，直接双击 HTML 会影响模块和贴图加载。

静态服务只提供页面和素材。没有对接后端时，页面会显示正在重连，浏览器会定期尝试连接。真实对话、语音、长期记忆和四层架构数据需要同源的本地服务。请勿在同一个端口重复启动预览和完整服务。

## 代码入口

| 路径（相对于 `companion/`） | 用途 |
| --- | --- |
| `rig.ts`、`build.mjs` | 海獭动作、眼神、情绪延续和口型控制，生成 `public/rig.js` |
| `public/render.js`、`public/art/` | 角色图集、定位数据、面部与身体渲染 |
| `public/scene.js`、`public/lake.js` | 湖景、星星灯、萤火虫、环境音和沉浸字幕 |
| `public/chat.js`、`public/audio.js` | 会话事件、流式音频排程和播放时钟 |
| `public/call.js`、`public/capture.js`、`public/turns.js` | 录音、语音通话、停顿判断和打断 |
| `public/inspector.js`、`public/book.js`、`public/preferences.js` | 四层架构、记忆簿和本机设置 |

## 联调约定

将 `companion/public/` 作为站点根目录，保留 `/art/` 和 `/puff.wav` 的相对位置。麦克风需要安全上下文和用户授权。

- `GET /health` 返回 `llm`、`tts`、`asr`、`expressive` 四项布尔状态。
- `/ws` 使用同源 WebSocket。服务先发送 `ready` 事件，客户端以 `user_message` 提交文字，以 `stop` 取消当前请求。
- 同一轮的 `trace`、`emotion`、`text`、`cue`、`done` 事件使用相同的 `id`。下行音频帧以 36 字节 ASCII 请求 ID 开头，后接单声道 PCM S16LE，采样率取自 `ready.rate`。客户端按实际播放时钟驱动字幕和口型。

本页只说明浏览器端。完整后端部署见 [部署指南](README.md)。下列前端测试不需要模型和麦克风。

## 构建与测试

仓库已包含生成的 `rig.js`。需要修改动作时编辑 `rig.ts`，用 Node.js 24 重新构建。以下命令从仓库根目录执行。

```bash
cd digital-human/companion
node build.mjs
for suite in acting autonomy lake preferences presence turns; do
  node "qa/$suite.mjs" || exit 1
done
```
