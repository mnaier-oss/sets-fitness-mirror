// AI 健身镜前端可靠性测试：用 Node 桩运行真实的 mirror.js（不依赖浏览器和摄像头）。
//
//   node --test test_mirror_reliability.mjs
//
// 桩：假 DOM、假摄像头（授权可以晚一点再给）、假 WebSocket（可以不回包）、可控时钟。
// 每个用例都新加载一份 mirror.js，所以互相不影响。
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SOURCE = fs.readFileSync(process.env.MIRROR_JS || path.join(HERE, 'mirror.js'), 'utf8');
const JPEG = Uint8Array.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46]);

const flush = () => new Promise((resolve) => setImmediate(resolve));
const flushN = async (n) => { for (let i = 0; i < n; i += 1) await flush(); };

// 可控时钟 + 定时器：时间只在 advance() 里前进，用例不用真的等
function createClock() {
  let now = 1000;
  let seq = 0;
  const timers = new Map();
  const schedule = (fn, ms, repeat) => { seq += 1; timers.set(seq, { fn, at: now + ms, ms, repeat }); return seq; };
  return {
    now: () => now,
    setTimeout: (fn, ms) => schedule(fn, ms, false),
    clearTimeout: (id) => { timers.delete(id); },
    setInterval: (fn, ms) => schedule(fn, ms, true),
    clearInterval: (id) => { timers.delete(id); },
    async advance(ms, step = 20) {
      for (let gone = 0; gone < ms; gone += step) {
        now += step;
        for (const [id, timer] of [...timers]) {
          if (!timers.has(id) || timer.at > now) continue;
          if (timer.repeat) timer.at = now + timer.ms; else timers.delete(id);
          timer.fn();
        }
        await flush();
      }
    },
  };
}

function makeElement(props = {}) {
  const listeners = new Map();
  const classes = new Set();
  return {
    hidden: false, disabled: false, textContent: '', style: {}, dataset: {}, attrs: {},
    width: 300, height: 150, offsetWidth: 200, offsetHeight: 160,
    parentElement: { clientWidth: 800, clientHeight: 600 },
    classList: { add: (c) => classes.add(c), remove: (c) => classes.delete(c), contains: (c) => classes.has(c) },
    setAttribute(name, value) { this.attrs[name] = value; },
    getAttribute(name) { return this.attrs[name] ?? null; },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    removeEventListener(type, fn) {
      listeners.set(type, (listeners.get(type) || []).filter((f) => f !== fn));
    },
    dispatch(type, event = {}) { [...(listeners.get(type) || [])].forEach((fn) => fn(event)); },
    click() { this.dispatch('click'); },
    getBoundingClientRect() { return { left: 0, top: 0, width: 640, height: 480 }; },
    ...props,
  };
}

function makeCanvasContext(onDraw) {
  const store = {};
  return new Proxy(store, {
    get(target, key) {
      if (key === 'drawImage') return (...args) => onDraw(args);
      return key in target ? target[key] : () => {};
    },
    set(target, key, value) { target[key] = value; return true; },
  });
}

function createWebSocketClass(clock, log) {
  return class FakeWebSocket {
    static OPEN = 1;

    constructor(url) {
      this.url = url; this.readyState = 0; this.bufferedAmount = 0;
      this.onmessage = null; this.onclose = null; this.sent = []; this.autoPose = false;
      log.sockets.push(this);
    }

    send(data) {
      this.sent.push(data);
      if (typeof data !== 'string' && this.autoPose) {  // 模拟后端：每收到一帧就回一条姿态
        const frameId = new DataView(data.buffer, data.byteOffset).getUint32(1);
        clock.setTimeout(() => this.deliverPose({ frame_id: frameId }), 30);
      }
    }

    close() {
      if (this.readyState === 3) return;
      this.readyState = 3;
      const onclose = this.onclose;
      this.onclose = null;
      if (onclose) onclose({ code: 1000 });
    }

    open() { this.readyState = 1; }

    deliver(message) {
      if (this.readyState === 1 && this.onmessage) this.onmessage({ data: JSON.stringify(message) });
    }

    deliverPose(overrides = {}) {
      this.deliver({
        type: 'pose_update', frame_id: 1, capture_ts: 0, infer_ms: 5, image: { w: 640, h: 480 },
        exercise: { left_state: 'BOTTOM', right_state: 'BOTTOM', bilateral_state: 'IDLE', rep_count: 0, reason: '',
          left_reason: '', right_reason: '' },
        valid_pose: true, reason: 'OK', keypoints: [], bbox: null, frame: null, ...overrides,
      });
    }

    drop() {  // 网络断开
      const onclose = this.onclose;
      this.readyState = 3;
      if (onclose) onclose({ code: 1006 });
    }
  };
}

// plan：主页当前的训练进度（没有就传 null）；reducedMotion：模拟系统要求「减少动态效果」；
// odometer：给一个假的滚动数字组件，用来检查健身镜是不是在用它、怎么用的；
// motion：给一个假的动画引擎，用来检查飞行动画的开始、落位和中途取消
function createApp({ health = { ready: true, state: 'READY' }, plan = null, reducedMotion = false, odometer = false, motion = false } = {}) {
  const clock = createClock();
  const log = { sockets: [], toasts: [], views: [], drawn: 0, prompts: [], streams: [], encodes: [],
    sounds: 0, setsCompleted: 0, odometers: [], anims: [] };  // sounds：发了几个音；setsCompleted：主页被叫去记了几次组
  log.workout = plan ? { ...plan } : null;
  const ids = ['mirrorOpen', 'mirrorClose', 'mirrorVideo', 'mirrorOverlay', 'mirrorVideoBox', 'mirrorCount',
    'mirrorCountInner', 'mirrorCountValue', 'mirrorCountTarget', 'mirrorSetValue', 'mirrorSetTotal', 'mirrorSetRow',
    'mirrorPlaceholder', 'mirrorStatus', 'mirrorPrimary', 'mirrorEnd',
    'mirrorDebug', 'mirrorDebugToggle', 'view-mirror'];
  const el = {};
  for (const id of ids) el[id] = makeElement({ id });
  const video = el.mirrorVideo;
  let srcObject = null;
  Object.defineProperty(video, 'srcObject', {
    get: () => srcObject,
    set: (stream) => {
      srcObject = stream;
      if (stream) clock.setTimeout(() => { video.readyState = 4; video.dispatch('loadedmetadata'); }, 5);
      else video.readyState = 0;
    },
  });
  Object.assign(video, { videoWidth: 640, videoHeight: 480, readyState: 0, play: async () => {} });
  el.mirrorOverlay.getContext = () => makeCanvasContext();
  const exercises = ['lateral_raise', 'shoulder_press'].map((name) => makeElement({ dataset: { exercise: name } }));
  const slashes = [1, 2].map(() => makeElement());

  // 假的主页桥接：workout 是「主页当前练到哪」；completeSet 和主页的「完成一组」一样，
  // 给当前动作多记一组，做满了换下一个动作（next），都做完就是全部完成
  const bridge = {
    showView: (name) => log.views.push(name), toast: (text) => log.toasts.push(String(text)),
    workout: () => (log.workout ? { ...log.workout } : null),  // 和主页一样：每次给一份当时的快照
    completeSet: () => {
      log.setsCompleted += 1;
      const w = log.workout;
      if (!w || w.complete) return;
      w.done += 1;
      if (w.done >= w.sets) log.workout = w.more ? { ...w.next } : { complete: true };
    },
    onWorkoutChange: (fn) => { log.workoutListener = fn; },
  };
  if (odometer) {
    bridge.createOdometer = (root, options) => {
      const fake = { root, options, calls: [], set(value, tail, opts) { this.calls.push([value, tail, opts]); root.textContent = value; } };
      log.odometers.push(fake);
      return fake;
    };
  }
  const FakeAudioContext = class {  // 假的声音：只数有几个音发了出去
    constructor() { this.currentTime = 0; this.state = 'running'; this.destination = {}; }
    createOscillator() { log.sounds += 1; return { type: '', frequency: {}, connect: (node) => node, start() {}, stop() {} }; }
    createGain() { return { gain: { setValueAtTime() {}, exponentialRampToValueAtTime() {} }, connect: (node) => node }; }
  };
  // 假的动画引擎：只记下每一次动画，什么时候放完由用例决定（log.anims[i].finish()）
  const FakeMotion = {
    animate(target, keyframes, options) {
      let resolve;
      const entry = { target, keyframes, options, stopped: false };
      log.anims.push(entry);
      const done = new Promise((r) => { resolve = r; });
      entry.finish = () => resolve();
      return {
        stop() { entry.stopped = true; resolve(); },
        then(onDone, onFail) { return done.then(onDone, onFail); },
      };
    },
  };

  const camera = {
    getUserMedia(constraints) {
      return new Promise((resolve, reject) => { log.prompts.push({ resolve, reject, constraints }); });
    },
    grant() {  // 用户点了「允许」
      const prompt = log.prompts.shift();
      const track = makeElement({ readyState: 'live' });
      track.stop = () => { track.readyState = 'ended'; };
      const stream = { tracks: [track], getTracks: () => [track] };
      log.streams.push(stream);
      prompt.resolve(stream);
      return stream;
    },
    liveStreams: () => log.streams.filter((s) => s.getTracks().some((t) => t.readyState === 'live')),
  };

  const sandbox = {
    console,
    setTimeout: clock.setTimeout, clearTimeout: clock.clearTimeout,
    setInterval: clock.setInterval, clearInterval: clock.clearInterval,
    performance: { now: clock.now },
    requestAnimationFrame: () => 1, cancelAnimationFrame: () => {},
    getComputedStyle: () => ({ paddingLeft: '0px', paddingRight: '0px', paddingTop: '0px', paddingBottom: '0px' }),
    AbortController: class { constructor() { this.signal = {}; } abort() {} },
    fetch: async () => ({ ok: true, json: async () => health }),
    location: { protocol: 'http:', origin: 'http://127.0.0.1:8765' },
    navigator: { mediaDevices: camera },
    WebSocket: createWebSocketClass(clock, log),
    SetsMirrorBridge: bridge,
    AudioContext: FakeAudioContext,
    isSecureContext: true, matchMedia: () => ({ matches: reducedMotion }), Motion: motion ? FakeMotion : null,
    addEventListener: () => {},
    document: {
      getElementById: (id) => el[id] ?? null,
      querySelectorAll: (selector) => (selector === '.mirror-ex' ? exercises : selector === '.mirror-slash' ? slashes : []),
      createElement: () => {
        const canvas = makeElement();
        canvas.getContext = () => makeCanvasContext(() => { log.drawn += 1; });
        canvas.toBlob = (callback, type, quality) => {  // 模拟 JPEG 编码：2 毫秒后给出一段假 JPEG
          log.encodes.push({ type, quality });
          clock.setTimeout(() => callback({ arrayBuffer: async () => JPEG.buffer.slice(0) }), 2);
        };
        return canvas;
      },
    },
  };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(SOURCE, sandbox, { filename: 'mirror.js' });
  // syncWorkout：模拟主页发来「训练进度变了」（主页重绘健身镜视图时会调用）
  return { clock, log, el, exercises, slashes, camera, debug: () => sandbox.__mirrorDebug(),
    syncWorkout: () => log.workoutListener && log.workoutListener() };
}

// ---- 小工具 ----
const commands = (socket) => socket.sent.filter((d) => typeof d === 'string').map((d) => JSON.parse(d));
const lastCommand = (socket) => commands(socket).at(-1);
const frames = (socket) => socket.sent.filter((d) => typeof d !== 'string');

function reply(socket, extra = {}) {  // 回复最近一条命令（默认成功）
  const command = lastCommand(socket);
  socket.deliver({
    type: 'ack', request_id: command.request_id, command: command.type, ok: true, ignored: false, error: null,
    message: null, state: 'COUNTING', exercise: command.exercise ?? null, rep_count: 0, ...extra,
  });
  return command;
}

async function openToReady(app) {  // 点「打开健身镜」并一路放行，停在「等待开始训练」
  app.el.mirrorOpen.click();
  await flushN(6);                 // 后端就绪，停在摄像头授权
  app.camera.grant();
  await app.clock.advance(30);     // 画面尺寸就绪，正在等识别服务
  const socket = app.log.sockets.at(-1);
  socket.open();
  socket.deliver({ type: 'server_ready', session_id: 's1', state: 'MIRROR_OPEN',
    exercises: ['lateral_raise', 'shoulder_press'], exercise: null });
  await flushN(3);
  assert.equal(app.debug().state, 'MIRROR_READY');
  return socket;
}

async function startCounting(app) {  // 选动作、点「开始自动计数」
  const socket = app.log.sockets.at(-1);
  app.exercises[0].click();
  reply(socket);
  await flushN(3);
  assert.equal(app.debug().exercise, 'lateral_raise');
  app.el.mirrorPrimary.click();
  reply(socket);
  await flushN(3);
  assert.equal(app.debug().state, 'TRAINING');
  return socket;
}

// ---- 原有行为（改动前后都必须成立）----
test('帧头格式：版本、帧编号、抓帧时间戳都是大端序，JPEG 紧跟在 13 字节头后面', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await app.clock.advance(1200);
  const frame = frames(socket)[0];
  assert.ok(frame, '应该已经发出探测帧');
  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  assert.equal(view.getUint8(0), 1);
  assert.equal(view.getUint32(1), 0);  // 第一帧
  const captureTs = view.getFloat64(5);
  assert.ok(captureTs >= 1000 && captureTs <= app.clock.now(), `抓帧时间戳 ${captureTs}`);
  assert.deepEqual([...frame.slice(13)], [...JPEG]);
  assert.equal(app.log.encodes[0].type, 'image/jpeg');
  assert.equal(app.log.encodes[0].quality, 0.8);
});

test('发帧节奏：未开始时慢速探测，开始计数后全速，暂停后停发，继续后恢复', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await app.clock.advance(2000);
  const probeFrames = frames(socket).length;
  assert.ok(probeFrames >= 2 && probeFrames <= 5, `2 秒内的探测帧：${probeFrames}`);
  await startCounting(app);
  const before = frames(socket).length;
  await app.clock.advance(2000);
  const fullFrames = frames(socket).length - before;
  assert.ok(fullFrames >= 20, `开始计数后 2 秒内的帧：${fullFrames}`);
  app.el.mirrorPrimary.click();  // 暂停
  reply(socket);
  await flushN(3);
  assert.equal(app.debug().state, 'PAUSED');
  const paused = frames(socket).length;
  await app.clock.advance(1500);
  assert.equal(frames(socket).length, paused, '暂停期间不应该发帧');
  app.el.mirrorPrimary.click();  // 继续
  reply(socket);
  await flushN(3);
  assert.equal(app.debug().state, 'TRAINING');
  await app.clock.advance(500);
  assert.ok(frames(socket).length > paused, '继续之后应该恢复发帧');
});

test('计数事件：同一个 event_id 只处理一次，次数以后端为准', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await startCounting(app);
  socket.deliver({ type: 'rep_completed', event_id: 'e1', exercise: 'lateral_raise', rep_count: 1 });
  socket.deliver({ type: 'rep_completed', event_id: 'e1', exercise: 'lateral_raise', rep_count: 1 });
  socket.deliver({ type: 'rep_completed', event_id: 'e2', exercise: 'lateral_raise', rep_count: 5 });
  assert.equal(app.debug().repCount, 5);
  assert.equal(app.el.mirrorCountValue.textContent, '5');
});

test('暂停之后收到的计数事件不处理', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await startCounting(app);
  app.el.mirrorPrimary.click();
  reply(socket);
  await flushN(3);
  socket.deliver({ type: 'rep_completed', event_id: 'e1', exercise: 'lateral_raise', rep_count: 1 });
  assert.equal(app.debug().repCount, 0);
});

test('关闭健身镜：停掉摄像头轨道、清空视频、关闭连接、回到主页', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  app.el.mirrorClose.click();
  assert.equal(lastCommand(socket).type, 'close_mirror');
  reply(socket);
  await flushN(5);
  assert.equal(app.debug().state, 'IDLE');
  assert.equal(app.debug().sendMode, 'none');
  assert.equal(app.debug().srcObject, false);
  assert.ok(app.log.streams.every((s) => s.getTracks().every((t) => t.readyState === 'ended')));
  assert.equal(socket.readyState, 3);
  assert.deepEqual(app.log.views, ['mirror', 'home']);
});

// ---- F1 初始化期间点关闭 ----
test('F1 摄像头授权期间点关闭：之后才拿到的摄像头必须立刻释放，不能再建立连接', async () => {
  const app = createApp();
  app.el.mirrorOpen.click();
  await flushN(6);
  assert.equal(app.log.prompts.length, 1, '应该停在摄像头授权');
  app.el.mirrorClose.click();  // 授权弹窗还开着，用户点了关闭
  await flushN(3);
  assert.equal(app.debug().state, 'IDLE');

  const stream = app.camera.grant();  // 用户之后才点了「允许」
  await app.clock.advance(100);
  assert.equal(app.camera.liveStreams().length, 0, '关闭之后才拿到的摄像头必须立刻停掉');
  assert.equal(app.debug().state, 'IDLE');
  await app.clock.advance(9000);
  assert.equal(app.log.sockets.length, 0, '关闭之后不应该再建立连接');
  assert.equal(app.debug().state, 'IDLE');
  assert.equal(app.debug().sendMode, 'none');
  assert.deepEqual(app.log.views, ['mirror', 'home']);
});

test('F1 等待识别服务时点关闭：之后建立的连接要立刻关掉，不报「连不上」', async () => {
  const app = createApp();
  app.el.mirrorOpen.click();
  await flushN(6);
  app.camera.grant();
  await app.clock.advance(30);  // 摄像头就绪，正在等后端说 server_ready
  const socket = app.log.sockets.at(-1);
  assert.equal(socket.readyState, 0);
  app.el.mirrorClose.click();
  await flushN(3);
  assert.equal(app.debug().state, 'IDLE');

  socket.open();
  socket.deliver({ type: 'server_ready', session_id: 's1', state: 'MIRROR_OPEN', exercises: [], exercise: null });
  await app.clock.advance(9000);
  assert.equal(app.debug().state, 'IDLE');
  assert.equal(app.debug().sendMode, 'none');
  assert.equal(socket.readyState, 3);
  assert.deepEqual(app.log.toasts, []);
});

// ---- F2 摄像头断开 ----
test('F2 摄像头断开：不抛异常，回到可重连的状态；重连后画面和发帧都恢复', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await startCounting(app);
  const track = app.log.streams[0].getTracks()[0];
  track.readyState = 'ended';  // 摄像头被拔掉或被别的程序抢占：浏览器会先把轨道置为 ended，再触发事件
  track.dispatch('ended');
  assert.equal(app.debug().state, 'MIRROR_READY');
  assert.equal(app.debug().disconnected, true);
  assert.equal(app.debug().sendMode, 'none');
  assert.equal(app.debug().ended, true);
  assert.match(app.debug().status, /摄像头断开/);
  assert.equal(socket.readyState, 3);
  assert.equal(app.debug().primary, '重新连接');

  app.el.mirrorPrimary.click();  // 重新连接
  await flushN(3);
  assert.equal(app.log.prompts.length, 1, '摄像头要重新获取');
  app.camera.grant();
  await app.clock.advance(30);
  const next = app.log.sockets.at(-1);
  assert.notEqual(next, socket);
  next.open();
  next.deliver({ type: 'server_ready', session_id: 's2', state: 'MIRROR_OPEN', exercises: [], exercise: null });
  await flushN(3);
  reply(next);  // 重连后重新选动作
  await flushN(3);
  assert.equal(app.debug().disconnected, false);
  assert.equal(app.debug().srcObject, true);
  assert.equal(app.camera.liveStreams().length, 1);
  await app.clock.advance(1200);
  assert.ok(frames(next).length >= 1, '重连之后要恢复发帧');
});

// ---- F3 命令失败与超时 ----
test('F3 结束训练被后端拒绝：恢复发帧，界面和实际状态一致', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await startCounting(app);
  app.el.mirrorEnd.click();
  reply(socket, { ok: false, error: 'internal_error', message: '本地识别出错了' });
  await flushN(3);
  assert.equal(app.debug().state, 'TRAINING');
  assert.equal(app.debug().sendMode, 'full');
  const before = frames(socket).length;
  await app.clock.advance(400);
  assert.ok(frames(socket).length > before, '被拒绝之后应该继续发帧');
});

test('F3 命令超时：按连接中断处理——停发帧、放开旧连接、给出重新连接入口', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await startCounting(app);
  app.el.mirrorPrimary.click();  // 暂停，后端一直不回
  assert.equal(lastCommand(socket).type, 'pause_counting');
  await app.clock.advance(7000);  // 超过 6 秒超时
  assert.equal(app.debug().state, 'MIRROR_READY');
  assert.equal(app.debug().disconnected, true);
  assert.equal(app.debug().sendMode, 'none');
  assert.equal(socket.readyState, 3);
  assert.equal(app.debug().primary, '重新连接');
});

// ---- F4 看门狗 ----
test('F4 看门狗：计数中后端不再回结果时先提示，再按中断处理', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await startCounting(app);
  await app.clock.advance(4500);  // 看门狗每秒看一次：3 秒的阈值最晚在 4 秒多被发现
  assert.equal(app.debug().state, 'TRAINING');
  assert.match(app.debug().status, /没有响应/);
  await app.clock.advance(7500);  // 累计超过 10 秒
  assert.equal(app.debug().state, 'MIRROR_READY');
  assert.equal(app.debug().disconnected, true);
  assert.equal(app.debug().sendMode, 'none');
  assert.equal(socket.readyState, 3);
});

test('F4 看门狗只在等结果的时候工作：后端正常回结果、暂停期间都不会误报', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  socket.autoPose = true;
  await startCounting(app);
  await app.clock.advance(15000);  // 15 秒，后端每一帧都回
  assert.equal(app.debug().state, 'TRAINING');
  assert.doesNotMatch(app.debug().status, /没有响应/);
  app.el.mirrorPrimary.click();  // 暂停
  reply(socket);
  await flushN(3);
  await app.clock.advance(15000);  // 暂停 15 秒：不发帧、没有结果是正常的
  assert.equal(app.debug().state, 'PAUSED');
  assert.equal(app.debug().disconnected, false);
  assert.doesNotMatch(app.debug().status, /没有响应/);
});

// ---- F5 重复的失误提示 ----
test('F5 同一个失误第二次出现时仍然要提示', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await startCounting(app);
  const pose = (reason) => socket.deliverPose({
    exercise: { left_state: 'BOTTOM', right_state: 'BOTTOM', bilateral_state: 'WAITING_RESET', rep_count: 0,
      reason, left_reason: reason, right_reason: '' },
  });
  pose('LEFT_ABORTED_BEFORE_TOP');
  assert.match(app.debug().status, /左臂没有到位/);
  await app.clock.advance(4000);
  pose('');
  assert.doesNotMatch(app.debug().status, /左臂没有到位/);
  pose('LEFT_ABORTED_BEFORE_TOP');
  assert.match(app.debug().status, /左臂没有到位/);
});

// ---- F3 重新连接时的短暂退避 ----
test('F3 重新连接时后端还没清理旧会话：稍等后重试，第三次成功', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  socket.drop();  // 连接意外断开
  await flushN(3);
  assert.equal(app.debug().disconnected, true);
  app.el.mirrorPrimary.click();  // 重新连接
  await flushN(3);
  assert.equal(app.log.prompts.length, 0, '摄像头还在，不用重新获取');
  const first = app.log.sockets.at(-1);
  assert.notEqual(first, socket);
  first.open();
  first.deliver({ type: 'error', code: 'session_exists', fatal: true, message: '健身镜已经在另一个页面打开了' });
  await app.clock.advance(400);
  const second = app.log.sockets.at(-1);
  assert.notEqual(second, first, '第一次被拒后应该重试');
  second.open();
  second.deliver({ type: 'error', code: 'session_exists', fatal: true, message: '健身镜已经在另一个页面打开了' });
  await app.clock.advance(700);
  const third = app.log.sockets.at(-1);
  assert.notEqual(third, second, '第二次被拒后还应该再试一次');
  third.open();
  third.deliver({ type: 'server_ready', session_id: 's2', state: 'MIRROR_OPEN', exercises: [], exercise: null });
  await flushN(3);
  assert.equal(app.debug().disconnected, false);
  assert.equal(app.debug().state, 'MIRROR_READY');
});

// ---- 后端报了非致命的识别错误 ----
test('后端报了非致命的识别错误：界面上看得到，计数和连接不受影响', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await startCounting(app);
  socket.deliver({ type: 'error', code: 'internal_error', message: '本地识别出错了',
    detail: 'ValueError: boom', fatal: false });
  assert.ok(app.log.toasts.some((text) => text.includes('识别出错') && text.includes('ValueError: boom')));
  assert.equal(app.debug().state, 'TRAINING');
  assert.equal(app.debug().socket, 1);
});

// ---- 摄像头出新画面才发帧、调试信息、低帧率提醒 ----
function withFrameCallbacks(app) {  // 给假摄像头装上「出了新画面」的通知，返回「出一个新画面」的函数
  const callbacks = [];
  app.el.mirrorVideo.requestVideoFrameCallback = (cb) => { callbacks.push(cb); };
  return () => { const next = callbacks.shift(); assert.ok(next, '应该在等下一个画面'); next(); };
}

test('摄像头出新画面才发帧：8 帧/秒的摄像头不再被重复发 15 帧/秒', async () => {
  const app = createApp();
  const newFrame = withFrameCallbacks(app);
  const socket = await openToReady(app);
  await startCounting(app);
  const before = frames(socket).length;
  for (let i = 0; i < 16; i += 1) {     // 两秒多，每 125 毫秒出一个新画面
    await app.clock.advance(125);
    newFrame();
    await app.clock.advance(2);         // 编码完成
  }
  const sent = frames(socket).length - before;
  assert.ok(sent >= 16 && sent <= 18, `每个新画面发一次，共 ${sent} 帧（原来会发 30 多帧；多出来的两帧是开头还没出新画面时发的）`);
  assert.ok(app.debug().perf.repeats > 0, '定时器碰上已经发过的画面应该跳过');
});

test('新画面一到就发，不等下一个定时器', async () => {
  const app = createApp();
  const newFrame = withFrameCallbacks(app);
  const socket = await openToReady(app);
  await startCounting(app);
  await app.clock.advance(100);
  newFrame();                           // 离上一帧不到一个间隔：先不发
  await app.clock.advance(140);         // 定时器把这一个画面发出去，后面再碰到的都是旧画面
  const count = frames(socket).length;
  newFrame();                           // 新画面，而且离上一帧已经够久：立刻发
  await flushN(2);
  await app.clock.advance(2);
  assert.equal(frames(socket).length, count + 1, '新画面应该马上发出');
});

test('摄像头一直不出新画面时照常定时发帧（后台标签页可能收不到通知）', async () => {
  const app = createApp();
  withFrameCallbacks(app);
  const socket = await openToReady(app);
  await startCounting(app);
  await app.clock.advance(1000);
  const before = frames(socket).length;
  await app.clock.advance(1000);        // 一个新画面都没有
  assert.ok(frames(socket).length - before >= 10, '不能因为等新画面而断流');
});

test('调试信息里能看到端到端延迟和画面里检测到几个人', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  for (let i = 0; i < 20; i += 1) {     // 后端的时间戳单位是秒
    socket.deliverPose({ capture_ts: (app.clock.now() - (i < 10 ? 55 : 105)) / 1000, persons: 2 });
  }
  assert.equal(app.debug().persons, 2);
  assert.equal(app.debug().latency.p50, 55);
  assert.equal(app.debug().latency.p95, 105);
});

test('摄像头帧率低（多半是光线不足）时提醒开灯，只提醒一次', async () => {
  const app = createApp();
  const newFrame = withFrameCallbacks(app);
  await openToReady(app);
  for (let i = 0; i < 56; i += 1) {     // 7 秒多，不到 8 帧/秒（假时钟每步 20 毫秒，间隔被凑成 140 毫秒）
    await app.clock.advance(125);
    newFrame();
  }
  const hints = app.log.toasts.filter((text) => text.includes('帧/秒'));
  assert.equal(hints.length, 1, `提醒次数：${JSON.stringify(app.log.toasts)}`);
  assert.match(hints[0], /约 7 帧\/秒/);
});

test('摄像头帧率正常时不提醒', async () => {
  const app = createApp();
  const newFrame = withFrameCallbacks(app);
  await openToReady(app);
  const start = app.clock.now();
  while (app.clock.now() - start < 7000) {  // 25 帧/秒
    await app.clock.advance(40);
    newFrame();
  }
  assert.equal(app.log.toasts.filter((text) => text.includes('帧/秒')).length, 0);
});

// ---- 计数器：跟着健身镜会话走（阶段 1）----
const counter = (app) => app.debug().counter;
const inCorner = (app) => app.el.mirrorCount.classList.contains('is-corner');

// 走到「第 1 组做完、收尾动画放完」：计划默认 3 组 × 3 次，从第 0 组开始。
// 中间不休息：同一个动作还有下一组时识别没停，这时已经在数第 2 组
async function toNextSet(plan = { name: '哑铃侧平举', sets: 3, reps: 3, done: 0, at: 0, more: false }) {
  const app = createApp({ plan });
  const socket = await openToReady(app);
  await app.clock.advance(800);  // 计数器落位
  await startCounting(app);
  for (let i = 1; i <= plan.reps; i += 1) socket.deliver({ type: 'rep_completed', event_id: 'r' + i, rep_count: i });
  if (plan.done + 1 >= plan.sets) reply(socket, { state: 'TRAINING_ENDED', rep_count: plan.reps });  // 这个动作的最后一组：这一轮结束
  await app.clock.advance(1300);  // 完成反馈 → 组数加一 → 次数归零 → 接着数下一组（或等用户开始下一个动作）
  return { app, socket };
}

test('打开健身镜：计数器立刻出现（不等选动作），摄像头出画面后飞到右下角落位', async () => {
  const app = createApp({ motion: true });
  app.el.mirrorOpen.click();
  await flushN(6);                 // 停在摄像头授权
  assert.equal(counter(app).hidden, false, '一点开就显示');
  assert.equal(counter(app).targetText, '—', '没有训练计划：不替用户编目标');
  assert.equal(counter(app).setsText, '0 / —');
  assert.equal(counter(app).landed, false);
  app.camera.grant();
  await app.clock.advance(30);
  const socket = app.log.sockets.at(-1);
  socket.open();
  socket.deliver({ type: 'server_ready', session_id: 's1', state: 'MIRROR_OPEN', exercises: [], exercise: null });
  await flushN(3);
  assert.equal(app.debug().state, 'MIRROR_READY');
  assert.equal(counter(app).landed, false, '在正中央至少停 0.7 秒');
  assert.equal(app.log.anims.filter((a) => a.keyframes && 'x' in a.keyframes).length, 0, '还没起飞');
  await app.clock.advance(800);
  const flight = app.log.anims.find((a) => a.keyframes && 'x' in a.keyframes);
  assert.ok(flight, '摄像头出画面后开始飞');
  assert.equal(flight.target, app.el.mirrorCountInner);
  assert.equal(flight.keyframes.x, 262);  // 画面 640×480、计数器 200×160、缩到 0.4、离边 18px
  assert.equal(flight.keyframes.y, 190);
  assert.equal(flight.keyframes.scale, 0.4);
  assert.equal(counter(app).landed, false, '飞行途中还没落位');
  assert.equal(counter(app).style.willChange, 'transform', '飞行期间提升成合成层');
  flight.finish();                 // 动画放完
  await flushN(3);
  assert.equal(counter(app).landed, true);
  assert.ok(inCorner(app));
  assert.equal(counter(app).style.transform, '');
  assert.equal(counter(app).style.willChange, '', '落位后撤掉 will-change');
  assert.equal(app.debug().primary, '开始自动计数');
});

test('选动作、开始计数：计数器不消失也不重建，一直贴在右下角', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await app.clock.advance(800);
  app.exercises[0].click();  // 选动作
  reply(socket);
  await flushN(3);
  assert.equal(app.debug().exercise, 'lateral_raise');
  assert.equal(counter(app).hidden, false);
  assert.ok(inCorner(app), '选动作之后还应该在右下角');
  assert.equal(counter(app).targetText, '—');
  app.el.mirrorPrimary.click();  // 开始自动计数
  reply(socket);
  await flushN(3);
  assert.equal(app.debug().state, 'TRAINING');
  assert.equal(counter(app).hidden, false);
  assert.ok(inCorner(app));
  assert.equal(counter(app).style.transform, '', '落位后不留行内 transform');
  assert.equal(counter(app).style.willChange, '');
});

test('有训练计划时：一打开就读出当前动作的目标次数和组数', async () => {
  const app = createApp({ plan: { name: '哑铃推肩', sets: 3, reps: 2, done: 1, at: 0, more: false } });
  await openToReady(app);
  assert.equal(counter(app).targetText, '2');
  assert.equal(counter(app).setsText, '1 / 3');
  assert.match(counter(app).label, /本组 0 次，目标 2 次；已完成 1 组，共 3 组/);
});

test('每个有效事件只加一次数字、只响一次声音；重复的事件被忽略', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await startCounting(app);
  socket.deliver({ type: 'rep_completed', event_id: 'e1', rep_count: 1 });
  socket.deliver({ type: 'rep_completed', event_id: 'e1', rep_count: 1 });
  socket.deliver({ type: 'rep_completed', event_id: 'e2', rep_count: 2 });
  assert.equal(app.el.mirrorCountValue.textContent, '2');
  assert.equal(app.log.sounds, 4, '每个事件两个音：重复的事件不再响');
});

test('位数变化（9 → 10 → 11）和归零（11 → 0）显示的数字都对', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await startCounting(app);
  for (const n of [9, 10, 11]) socket.deliver({ type: 'rep_completed', event_id: 'e' + n, rep_count: n });
  assert.equal(app.el.mirrorCountValue.textContent, '11');
  app.el.mirrorEnd.click();  // 结束训练，再重新开始：数字从 11 归零
  reply(socket, { state: 'TRAINING_ENDED', rep_count: 11 });
  await app.clock.advance(2500);  // 等统计、收尾
  assert.equal(app.el.mirrorCountValue.textContent, '11', '结束后数字留着');
  app.el.mirrorPrimary.click();
  reply(socket);
  await flushN(3);
  assert.equal(app.el.mirrorCountValue.textContent, '0');
});

test('一组做完：记一组 → 已完成组数加一 → 次数滚回 0 → 不停，直接接着数下一组；不用点按钮、不结束后端', async () => {
  const { app, socket } = await openToFirstSetDone();
  const c0 = counter(app);
  assert.equal(c0.phase, 'counting', '收尾动画放完，已经在数下一组');
  assert.equal(c0.setsText, '1 / 3');
  assert.equal(app.el.mirrorCountTarget.textContent, '3', '目标次数不变');
  assert.equal(app.debug().state, 'TRAINING', '没有「休息」这一步');
  assert.equal(app.debug().primary, '暂停', '不用再点任何按钮就开始了下一组');
  assert.equal(app.el.mirrorPrimary.disabled, false);
  assert.equal(commands(socket).filter((cmd) => cmd.type === 'end_training').length, 0, '同一个动作还有下一组：后端这一轮不结束');
  const sent = frames(socket).length;
  await app.clock.advance(1000);
  assert.ok(frames(socket).length > sent, '识别没停，一直在发帧');
  socket.deliver({ type: 'rep_completed', event_id: 'r5', rep_count: 5 });
  assert.equal(app.el.mirrorCountValue.textContent, '2', '后端这一轮的第 5 次 = 本组第 2 次');
  socket.deliver({ type: 'rep_completed', event_id: 'r3', rep_count: 3 });  // 上一组的事件又来一遍
  assert.equal(app.el.mirrorCountValue.textContent, '2');
});

// 做完第 1 组的全过程，逐步检查：先确认完成 → 组数加一 → 次数归零 → 接着数下一组
async function openToFirstSetDone() {
  const app = createApp({ plan: { name: '哑铃侧平举', sets: 3, reps: 3, done: 0, at: 0, more: false } });
  const socket = await openToReady(app);
  await app.clock.advance(800);
  await startCounting(app);
  for (let i = 1; i <= 3; i += 1) socket.deliver({ type: 'rep_completed', event_id: 'r' + i, rep_count: i });
  assert.equal(lastCommand(socket).type, 'start_counting', '到了目标次数：识别不停，后端这一轮不结束');
  assert.equal(counter(app).phase, 'closing');
  assert.equal(app.debug().state, 'TRAINING');
  assert.equal(app.log.setsCompleted, 1, '只记一次组');
  assert.equal(app.el.mirrorSetValue.textContent, '0', '先做完成反馈，组数还没加');
  assert.equal(app.el.mirrorCountValue.textContent, '3');
  assert.equal(app.el.mirrorPrimary.disabled, true, '收尾动画放完才能点');
  socket.deliver({ type: 'rep_completed', event_id: 'r4', rep_count: 4 });  // 做得快：收尾期间已经做完了下一组的第 1 个
  assert.equal(app.el.mirrorCountValue.textContent, '3', '先不动数字：要等它滚回 0');
  assert.equal(counter(app).reps, 1, '但已经记成下一组的了，不会丢');
  assert.equal(app.log.sounds, 8, '这一下照常响铃（4 个事件各两个音）');
  await app.clock.advance(400);
  assert.equal(app.el.mirrorSetValue.textContent, '1', '已完成组数加一');
  assert.equal(app.el.mirrorCountValue.textContent, '3', '此时本组次数还没归零');
  await app.clock.advance(400);
  assert.equal(app.el.mirrorCountValue.textContent, '0', '本组次数滚回 0');
  assert.equal(app.el.mirrorSetValue.textContent, '1');
  await app.clock.advance(400);  // 归零之后，再把收尾期间那一下补上
  assert.equal(app.el.mirrorCountValue.textContent, '1');
  return { app, socket };
}

test('连着做几组：每组到点就进一、本组归零，中间不停；最后一组做完才结束后端这一轮、去总结页', async () => {
  const { app, socket } = await toNextSet();  // 第 1 组（3 次）做完，已经在数第 2 组
  assert.equal(counter(app).hidden, false);
  assert.ok(inCorner(app), '换组时计数器不重建');
  assert.equal(counter(app).phase, 'counting');
  assert.equal(counter(app).setsText, '1 / 3');
  for (const n of [4, 5, 6]) socket.deliver({ type: 'rep_completed', event_id: 'r' + n, rep_count: n });  // 第 2 组
  await app.clock.advance(1300);
  assert.equal(counter(app).setsText, '2 / 3');
  assert.equal(app.el.mirrorCountValue.textContent, '0');
  assert.equal(app.debug().state, 'TRAINING', '还在数，没有停');
  for (const n of [7, 8, 9]) socket.deliver({ type: 'rep_completed', event_id: 'r' + n, rep_count: n });  // 第 3 组：最后一组
  assert.equal(lastCommand(socket).type, 'end_training', '最后一组做完，这一轮才结束');
  reply(socket, { state: 'TRAINING_ENDED', rep_count: 9 });
  await app.clock.advance(1300);
  assert.equal(app.log.setsCompleted, 3);
  assert.equal(counter(app).setsText, '3 / 3');
  assert.equal(app.el.mirrorCountValue.textContent, '3', '最后一组不归零：留的是本组的 3 次，不是这一轮的 9 次');
  assert.equal(commands(socket).filter((cmd) => cmd.type === 'start_counting').length, 1, '整个过程只开始过一次');
  assert.equal(commands(socket).filter((cmd) => cmd.type === 'end_training').length, 1);
  await app.clock.advance(1500);
  assert.equal(lastCommand(socket).type, 'close_mirror');
  reply(socket);
  await flushN(5);
  assert.deepEqual(app.log.views, ['mirror', 'done']);
});

test('目标次数是 1、做得很快：收尾动画还没放完下一组就做完了，每组都记上，不丢也不重', async () => {
  const app = createApp({ plan: { name: '哑铃推肩', sets: 5, reps: 1, done: 0, at: 0, more: false } });
  const socket = await openToReady(app);
  await app.clock.advance(800);
  await startCounting(app);
  for (const n of [1, 2, 3]) socket.deliver({ type: 'rep_completed', event_id: 'r' + n, rep_count: n });
  await app.clock.advance(400);
  assert.equal(app.el.mirrorSetValue.textContent, '3', '三组都记上了');
  await app.clock.advance(900);
  assert.equal(app.log.setsCompleted, 3);
  assert.equal(counter(app).setsText, '3 / 5');
  assert.equal(app.el.mirrorCountValue.textContent, '0');
  assert.equal(counter(app).phase, 'counting');
  assert.equal(app.el.mirrorSetValue.textContent, '3', '之后不会再被改回去');
  assert.equal(commands(socket).filter((cmd) => cmd.type === 'end_training').length, 0);
});

test('最后一组做完：次数不归零，放完完成动画去主页看整套训练的总结', async () => {
  const app = createApp({ plan: { name: '哑铃侧平举', sets: 1, reps: 2, done: 0, at: 0, more: false } });
  const socket = await openToReady(app);
  await startCounting(app);
  socket.deliver({ type: 'rep_completed', event_id: 'f1', rep_count: 1 });
  socket.deliver({ type: 'rep_completed', event_id: 'f2', rep_count: 2 });
  reply(socket, { state: 'TRAINING_ENDED', rep_count: 2 });
  await app.clock.advance(1200);
  assert.equal(counter(app).hidden, false);
  assert.equal(counter(app).setsText, '1 / 1');
  assert.equal(app.el.mirrorCountValue.textContent, '2', '最后一组不归零');
  assert.match(app.debug().status, /^这套训练全部完成。$/);
  assert.equal(app.debug().primary, '已完成', '完成动画期间按钮锁住');
  assert.equal(app.el.mirrorPrimary.disabled, true);
  assert.equal(counter(app).target, 2, '目标沿用最后一个动作的');
  assert.deepEqual(app.log.views, ['mirror'], '动画还没放完，先不跳走');
  await app.clock.advance(1500);  // 累计 2.7 秒
  assert.equal(lastCommand(socket).type, 'close_mirror');
  reply(socket);
  await flushN(5);
  assert.deepEqual(app.log.views, ['mirror', 'done']);
  assert.equal(app.debug().state, 'IDLE');
  assert.equal(app.debug().srcObject, false, '摄像头放掉');
});

test('计数器只有两行：次数 / 目标、已完成组数 / 总组数；没有第三行说明文字', () => {
  const page = fs.readFileSync(path.join(HERE, 'index.html'), 'utf8');
  const inner = page.slice(page.indexOf('id="mirrorCountInner"'), page.indexOf('id="mirrorStatus"'));
  assert.equal((inner.match(/class="mirror-ratio /g) || []).length, 2);
  assert.doesNotMatch(inner, /mirror-count-note|mirrorCountNote/);
  assert.doesNotMatch(fs.readFileSync(path.join(HERE, 'mirror.css'), 'utf8'), /mirror-count-note|data-rest/);
});

test('没有目标次数（主页的「只数组数」模式）：按钮是「完成本组」，点了记一组、本组归零，接着数下一组，不停', async () => {
  const app = createApp({ plan: { name: '动作 1', sets: 15, reps: null, done: 0, at: 0, more: false } });
  const socket = await openToReady(app);
  await app.clock.advance(800);
  await startCounting(app);
  assert.equal(app.el.mirrorCountTarget.textContent, '—', '不替用户编目标');
  assert.equal(counter(app).setsText, '0 / 15');
  assert.equal(app.el.mirrorEnd.textContent, '完成本组');
  for (let i = 1; i <= 15; i += 1) socket.deliver({ type: 'rep_completed', event_id: 'm' + i, rep_count: i });
  assert.equal(app.el.mirrorCountValue.textContent, '15');
  assert.equal(lastCommand(socket).type, 'start_counting', '没有目标：到 15 次也不会自己结束这一组');
  app.el.mirrorEnd.click();  // 完成本组
  assert.equal(lastCommand(socket).type, 'start_counting', '不用结束后端：这一轮接着用');
  assert.equal(counter(app).phase, 'closing');
  await app.clock.advance(1300);
  assert.equal(app.log.setsCompleted, 1);
  assert.equal(counter(app).phase, 'counting');
  assert.equal(counter(app).setsText, '1 / 15');
  assert.equal(app.el.mirrorCountValue.textContent, '0');
  assert.equal(app.el.mirrorCountTarget.textContent, '—', '下一组仍然没有目标');
  assert.equal(app.el.mirrorEnd.textContent, '完成本组');
  socket.deliver({ type: 'rep_completed', event_id: 'm16', rep_count: 16 });
  assert.equal(app.el.mirrorCountValue.textContent, '1', '下一组从 0 数起');
});

test('没有目标次数、一次都没计到：点按钮只是结束这一轮，不记组', async () => {
  const app = createApp({ plan: { name: '动作 1', sets: 15, reps: null, done: 0, at: 0, more: false } });
  const socket = await openToReady(app);
  await startCounting(app);
  assert.equal(app.el.mirrorEnd.textContent, '完成本组');
  app.el.mirrorEnd.click();
  assert.equal(lastCommand(socket).type, 'end_training');
  reply(socket, { state: 'TRAINING_ENDED', rep_count: 0 });
  await app.clock.advance(2500);
  assert.equal(app.log.setsCompleted, 0, '没有计到次数，不算完成一组');
  assert.equal(counter(app).setsText, '0 / 15');
  assert.equal(counter(app).phase, 'idle');
});

test('最后一组做完（有动画）：停两秒 → 飞回正中央 → 消散 → 去总结页；飞回去的起点就是它落在右下角的位置', async () => {
  const app = createApp({ motion: true, plan: { name: '哑铃侧平举', sets: 1, reps: 2, done: 0, at: 0, more: false } });
  const socket = await openToReady(app);
  await app.clock.advance(2200);  // 飞行、落位
  assert.equal(counter(app).landed, true);
  await startCounting(app);
  socket.deliver({ type: 'rep_completed', event_id: 'f1', rep_count: 1 });
  socket.deliver({ type: 'rep_completed', event_id: 'f2', rep_count: 2 });
  reply(socket, { state: 'TRAINING_ENDED', rep_count: 2 });
  await flushN(3);
  app.el.mirrorCount.getBoundingClientRect = () => ({ left: 420, top: 320, width: 200, height: 160 });  // 落在右下角时的位置
  const flights = () => app.log.anims.filter((a) => a.keyframes && 'x' in a.keyframes);
  await app.clock.advance(1900);
  assert.equal(flights().length, 1, '前两秒不动');
  assert.equal(lastCommand(socket).type, 'end_training', '还没离开');
  await app.clock.advance(150);
  const back = flights()[1];
  assert.ok(back, '飞回正中央');
  assert.equal(back.target, app.el.mirrorCountInner);
  // 画面中心 (320, 240)，计数器落位时的中心 (520, 400)
  assert.deepEqual([back.keyframes.x[0], back.keyframes.y[0], back.keyframes.scale[0]], [200, 160, 0.4]);
  assert.deepEqual([back.keyframes.x[1], back.keyframes.y[1], back.keyframes.scale[1]], [0, 0, 1]);
  assert.equal(inCorner(app), false);
  assert.equal(app.el.mirrorCountValue.textContent, '2', '飞回去的时候还是最后的数字');
  back.finish();
  await flushN(3);
  const fade = app.log.anims.at(-1);
  assert.equal(fade.target, app.el.mirrorCountInner);
  assert.deepEqual([fade.keyframes.opacity[0], fade.keyframes.opacity[1]], [1, 0]);
  assert.ok(fade.keyframes.filter, '消散：变模糊');
  assert.equal(commands(socket).some((c) => c.type === 'close_mirror'), false, '消散放完才离开');
  fade.finish();
  await flushN(5);
  assert.equal(lastCommand(socket).type, 'close_mirror');
  reply(socket);
  await flushN(5);
  assert.deepEqual(app.log.views, ['mirror', 'done']);
  assert.equal(app.el.mirrorCountInner.style.filter, '', '消散用的模糊不留到下次');
});

test('最后一组做完（引擎一直不说动画放完了）：到时间照样飞回去、消散、去总结页', async () => {
  const app = createApp({ motion: true, plan: { name: '哑铃侧平举', sets: 1, reps: 1, done: 0, at: 0, more: false } });
  const socket = await openToReady(app);
  await app.clock.advance(2200);
  await startCounting(app);
  socket.deliver({ type: 'rep_completed', event_id: 'f1', rep_count: 1 });
  reply(socket, { state: 'TRAINING_ENDED', rep_count: 1 });
  await flushN(3);
  await app.clock.advance(4500);  // 两秒 + 飞行兜底 1.15 秒 + 消散兜底 0.8 秒，一次都不调用 finish()
  assert.equal(lastCommand(socket).type, 'close_mirror');
  reply(socket);
  await flushN(5);
  assert.deepEqual(app.log.views, ['mirror', 'done']);
  assert.equal(app.el.mirrorCount.hidden, true);
});

test('收尾动画进行中关掉健身镜：立刻关，不留过期的行内样式，也不会再跳去总结页', async () => {
  const app = createApp({ motion: true, plan: { name: '哑铃侧平举', sets: 1, reps: 1, done: 0, at: 0, more: false } });
  const socket = await openToReady(app);
  await app.clock.advance(2200);
  await startCounting(app);
  socket.deliver({ type: 'rep_completed', event_id: 'f1', rep_count: 1 });
  reply(socket, { state: 'TRAINING_ENDED', rep_count: 1 });
  await flushN(3);
  await app.clock.advance(2100);  // 刚开始飞回正中央
  app.el.mirrorClose.click();
  reply(socket);
  await flushN(6);
  assert.equal(app.debug().state, 'IDLE');
  assert.deepEqual(app.log.views, ['mirror', 'home']);
  assert.equal(app.el.mirrorCountInner.style.transform, '');
  assert.equal(app.el.mirrorCountInner.style.willChange, '');
  await app.clock.advance(3000);
  assert.deepEqual(app.log.views, ['mirror', 'home'], '迟到的收尾不会再把页面带走');
});

test('一个动作的组全做完、后面还有动作：结束后端这一轮，计数器换成下一个动作的目标和组数，等用户选动作、开始', async () => {
  const { app, socket } = await toNextSet({ name: '哑铃侧平举', sets: 1, reps: 2, done: 0, at: 0, more: true,
    next: { name: '哑铃推肩', sets: 3, reps: 12, done: 0, at: 1, more: false } });
  const c = counter(app);
  assert.equal(c.phase, 'idle');
  assert.equal(c.targetText, '12');
  assert.equal(c.setsText, '0 / 3');
  assert.equal(c.reps, 0);
  assert.equal(app.el.mirrorCountValue.textContent, '0');
  assert.equal(app.debug().state, 'MIRROR_READY');
  assert.equal(commands(socket).filter((cmd) => cmd.type === 'end_training').length, 1, '换动作要重新开始一轮');
  assert.match(app.debug().status, /^「哑铃侧平举」全部完成，接下来是「哑铃推肩」。选好动作后点「开始自动计数」。$/);
  assert.equal(app.debug().primary, '开始自动计数');
  await app.clock.advance(5000);
  assert.match(app.debug().status, /接下来是「哑铃推肩」/, '提示留着，等用户操作');
  assert.deepEqual(app.log.views, ['mirror'], '不是整套训练的最后一下，不跳去总结页');
});

test('结束训练（这一组没做完）：不记组，数字留着，计数器不收起', async () => {
  const app = createApp({ plan: { name: '哑铃侧平举', sets: 3, reps: 15, done: 0, at: 0, more: false } });
  const socket = await openToReady(app);
  await startCounting(app);
  socket.deliver({ type: 'rep_completed', event_id: 'e1', rep_count: 4 });
  app.el.mirrorEnd.click();
  reply(socket, { state: 'TRAINING_ENDED', rep_count: 4 });
  await app.clock.advance(2500);  // 等统计、收尾
  assert.equal(app.log.setsCompleted, 0);
  assert.equal(counter(app).hidden, false);
  assert.ok(inCorner(app));
  assert.equal(app.el.mirrorCountValue.textContent, '4');
  assert.equal(app.debug().sendMode, 'none', '这一轮已经结束，不再发帧');
  app.el.mirrorPrimary.click();  // 重新开始：数字归零
  reply(socket);
  await flushN(3);
  assert.equal(app.el.mirrorCountValue.textContent, '0');
});

test('飞行途中关健身镜：计数器收起、动画停掉，不留过期的行内样式', async () => {
  const app = createApp({ motion: true });
  const socket = await openToReady(app);
  await app.clock.advance(800);  // 起飞
  const flight = app.log.anims.find((a) => a.keyframes && 'x' in a.keyframes);
  assert.ok(flight, '应该在飞');
  assert.equal(counter(app).landed, false);
  app.el.mirrorCountInner.style.transform = 'translateX(262px)';  // 引擎正在写的行内样式
  app.el.mirrorCountInner.style.willChange = 'transform';
  app.el.mirrorClose.click();
  reply(socket);
  await flushN(5);
  assert.equal(counter(app).hidden, true);
  assert.equal(counter(app).style.transform, '');
  assert.equal(counter(app).style.opacity, '');
  assert.equal(counter(app).style.willChange, '');
  assert.equal(flight.stopped, true, '飞行动画被停掉');
  flight.finish();  // 引擎之后才通知「放完了」：也不能再落位
  await flushN(3);
  await app.clock.advance(2000);  // 之前排好的飞行不会再执行
  assert.equal(counter(app).hidden, true);
  assert.equal(counter(app).landed, false);
  assert.ok(!app.el.mirrorVideoBox.classList.contains('is-corner'));
});

test('动画引擎迟迟不通知「放完了」（后台标签页）：到时间照样落位，不留过期的位移', async () => {
  const app = createApp({ motion: true });
  await openToReady(app);
  await app.clock.advance(800);  // 起飞
  const flight = app.log.anims.find((a) => a.keyframes && 'x' in a.keyframes);
  assert.ok(flight, '应该在飞');
  app.el.mirrorCountInner.style.transform = 'translateX(262px)';  // 引擎写到一半的位移
  await app.clock.advance(1200);  // 不调用 finish()：引擎一直不说放完了
  assert.equal(counter(app).landed, true);
  assert.equal(flight.stopped, true, '没放完的飞行动画被停掉');
  assert.equal(counter(app).style.transform, '');
  assert.equal(counter(app).style.willChange, '');
  assert.ok(inCorner(app));
});

test('初始化失败（摄像头被拒）：计数器随健身镜一起收起', async () => {
  const app = createApp();
  app.el.mirrorOpen.click();
  await flushN(6);
  assert.equal(counter(app).hidden, false);
  app.log.prompts[0].reject(Object.assign(new Error('NotAllowedError'), { name: 'NotAllowedError' }));
  await flushN(6);
  assert.equal(app.debug().state, 'IDLE');
  assert.equal(counter(app).hidden, true);
  assert.deepEqual(app.log.views, ['mirror', 'home']);
});

test('系统要求「减少动态效果」：计数器直接落在右下角', async () => {
  const app = createApp({ reducedMotion: true });
  app.el.mirrorOpen.click();
  await flushN(6);
  assert.equal(counter(app).hidden, false);
  assert.equal(counter(app).landed, true);
  assert.ok(inCorner(app));
});

test('没有训练计划（桥接读不到训练）：计数器显示 0 / —，不替用户编目标；这时点按钮只是结束这一轮，不记组', async () => {
  const app = createApp();
  const socket = await openToReady(app);
  await app.clock.advance(800);
  assert.equal(counter(app).targetText, '—');
  assert.equal(counter(app).setsText, '0 / —');
  assert.equal(app.el.mirrorEnd.textContent, '结束训练', '没有进行中的训练，不算「完成本组」');
  await startCounting(app);
  socket.deliver({ type: 'rep_completed', event_id: 'n1', rep_count: 1 });
  app.el.mirrorEnd.click();
  assert.equal(lastCommand(socket).type, 'end_training');
  reply(socket, { state: 'TRAINING_ENDED', rep_count: 1 });
  await app.clock.advance(2500);
  assert.equal(app.log.setsCompleted, 0);
  assert.deepEqual(app.log.views, ['mirror']);
});

test('主页的训练进度变了（别的标签页改了）：还没开始时计数器跟着同步', async () => {
  const app = createApp({ plan: { name: '哑铃侧平举', sets: 3, reps: 3, done: 0, at: 0, more: false } });
  await openToReady(app);
  app.log.workout = { name: '哑铃侧平举', sets: 5, reps: 3, done: 2, at: 0, more: false };
  app.syncWorkout();
  assert.equal(app.el.mirrorSetTotal.textContent, '5');
  assert.equal(app.el.mirrorSetValue.textContent, '2');
});

test('正在数的这一组不因为主页进度变了而改动；这一组做完，按主页最新的进度显示', async () => {
  const { app, socket } = await toNextSet();  // 第 1 组做完，正在数第 2 组
  app.log.workout = { name: '哑铃侧平举', sets: 5, reps: 3, done: 1, at: 0, more: false };
  app.syncWorkout();
  assert.equal(app.el.mirrorSetTotal.textContent, '3', '数的过程中总组数不动');
  for (const n of [4, 5, 6]) socket.deliver({ type: 'rep_completed', event_id: 'r' + n, rep_count: n });
  await app.clock.advance(1300);
  assert.equal(app.el.mirrorSetTotal.textContent, '5');
  assert.equal(app.el.mirrorSetValue.textContent, '2');
  assert.equal(counter(app).setsText, '2 / 5');
});

test('数字用的是主页的滚动数字组件，并且开着「位数变化也滚动」', async () => {
  const app = createApp({ odometer: true, plan: { name: '哑铃推肩', sets: 3, reps: 12, done: 0, at: 0, more: false } });
  await openToReady(app);
  assert.equal(app.log.odometers.length, 2, '次数和组数各一个');
  assert.ok(app.log.odometers.every((o) => o.options && o.options.flex === true));
  assert.deepEqual(app.log.odometers.map((o) => o.root), [app.el.mirrorCountValue, app.el.mirrorSetValue]);
});

for (const failure of ['断线', '拒绝', '超时']) {
  test('最后一组在结束命令前已经保存，' + failure + '也只记一次', async () => {
    const app = createApp({ plan: { name: '侧平举', sets: 1, reps: 1, done: 0, at: 0 } });
    const socket = await openToReady(app);
    await startCounting(app);
    socket.deliver({ type: 'rep_completed', event_id: 'final', rep_count: 1 });
    assert.equal(lastCommand(socket).type, 'end_training');
    assert.equal(app.log.setsCompleted, 1);
    socket.deliver({ type: 'rep_completed', event_id: 'late', rep_count: 2 });
    if (failure === '断线') socket.drop();
    if (failure === '拒绝') reply(socket, { ok: false });
    await flushN(3);
    await app.clock.advance(11000);
    assert.equal(app.log.setsCompleted, 1);
    assert.deepEqual(app.log.views, ['mirror', 'done']);
    assert.equal(app.camera.liveStreams().length, 0);
  });
}

test('换计划动作后必须明确选择识别器', async () => {
  const { app, socket } = await toNextSet({ name: '侧平举', sets: 1, reps: 1, done: 0, at: 0, more: true,
    next: { name: '推肩', sets: 2, reps: 8, done: 0, at: 1 } });
  assert.equal(app.debug().exercise, null);
  assert.equal(app.el.mirrorPrimary.disabled, true);
  app.exercises[1].click();
  reply(socket);
  await flushN(3);
  app.el.mirrorPrimary.click();
  assert.equal(lastCommand(socket).exercise, 'shoulder_press');
});

test('另一个标签页换了计划，旧的动作不能记到新计划', async () => {
  const { app, socket } = await toNextSet();
  app.log.workout = { name: '推肩', sets: 4, reps: 1, done: 0, at: 0 };
  app.syncWorkout();
  socket.deliver({ type: 'rep_completed', event_id: 'late', rep_count: 4 });
  assert.equal(app.log.workout.done, 0);
  assert.equal(app.debug().disconnected, true);
  assert.equal(counter(app).targetText, '1');
});
