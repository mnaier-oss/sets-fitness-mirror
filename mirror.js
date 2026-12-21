/* ============================================================
   AI 健身镜：摄像头、WebSocket、图像帧传输、界面状态
   ============================================================
   分工：浏览器只负责采集画面、发送帧、显示后端返回的结果。
   动作是否完成、计了几次，全部以 Python 后端为准，这里不自己判断动作，也不自己累加次数。

   发给后端的每一帧 = 13 字节帧头 + JPEG：
     protocol_version  1 字节 uint8     当前为 1
     frame_id          4 字节 uint32    大端序，逐帧加一
     capture_timestamp 8 字节 float64   大端序，抓帧那一刻的 performance.now()（毫秒）
   后端按同样的格式解析（backend/frame_protocol.py）。两边的实现必须保持一致。

   界面状态：
     IDLE → INITIALIZING → MIRROR_READY ⇄ TRAINING ⇄ PAUSED → STOPPING → IDLE
   打开健身镜和开始计数是两个动作：打开之后只低频发探测帧用来提示站位，点了「开始自动计数」才全速发帧。
*/
(() => {
  'use strict';

  const tr = window.SetsI18n?.tr || ((key, ...values) => key?.replace(/\{(\d+)\}/g, (_, i) => values[i]));
  const PROTOCOL_VERSION = 1;
  const SEND_INTERVAL_MS = 1000 / 15;          // 计数时每 66 毫秒最多发一帧（初始参数，按实测调整）
  const PROBE_INTERVAL_MS = 1000 / 2;          // 还没开始训练时每 500 毫秒发一帧
  const JPEG_QUALITY = 0.8;
  const MAX_SIDE = 640;                        // 发给后端的画面最长边，保持原始宽高比
  const MAX_BUFFERED_BYTES = 512 * 1024;       // WebSocket 发送缓存超过这个数就跳过这一帧
  const COMMAND_TIMEOUT_MS = 6000;
  const RECONNECT_ATTEMPTS = 3;             // 重新连接时，后端还没清理完旧会话会回 session_exists：最多试这么多次
  const RECONNECT_BACKOFF_MS = 300;         // 每次重试前等的时间（逐次加长）
  const POSE_WARN_MS = 3000;                // 看门狗：计数中这么久没收到识别结果，先提示
  const POSE_DEAD_MS = 10000;               // 这么久还没有，按连接中断处理
  const REPEAT_FRAME_MAX_AGE_MS = 250;        // 摄像头超过这么久没出新画面，就不再等它，照常定时发帧
  const SLOW_CAMERA_FPS = 12;                 // 摄像头帧率低于它时提醒一次：多半是光线不足
  const LAND_FALLBACK_MS = 1150;              // 飞行动画 0.85 秒：这么久还没收到引擎的完成通知就直接落位
  const EXIT_DELAY_MS = 2000;                 // 整套训练做完后停多久再收尾：让人看清最后的数字
  const DEFAULT_RATIO = 4 / 3;                // 摄像头出画面之前，画面区域先按这个比例摆好（请求的就是 640×480）
  const DEFAULT_ORIGIN = 'http://127.0.0.1:8765';  // 用 file:// 直接打开网页时，后端按这个地址找
  const EXERCISE_NAMES = { learned: '自定义动作', lateral_raise: '哑铃侧平举', shoulder_press: '哑铃推肩' };
  const START_HINTS = { lateral_raise: '请从双臂自然下垂开始', shoulder_press: '请从哑铃放在耳边开始' };
  const BONES = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [11, 12], [5, 11], [6, 12], [11, 13], [13, 15],
    [12, 14], [14, 16], [0, 1], [1, 3], [0, 2], [2, 4]];
  const GREEN = '#bdf34b', RED = '#ff7a7a', ORANGE = '#ffb454';

  const STATE = {
    IDLE: 'IDLE', INITIALIZING: 'INITIALIZING', MIRROR_READY: 'MIRROR_READY',
    TRAINING: 'TRAINING', PAUSED: 'PAUSED', STOPPING: 'STOPPING',
  };

  const $ = (id) => document.getElementById(id);
  const el = {
    view: $('view-mirror'), open: $('mirrorOpen'), close: $('mirrorClose'),
    video: $('mirrorVideo'), overlay: $('mirrorOverlay'), box: $('mirrorVideoBox'),
    count: $('mirrorCount'), countInner: $('mirrorCountInner'), countValue: $('mirrorCountValue'),
    countTarget: $('mirrorCountTarget'), setValue: $('mirrorSetValue'), setTotal: $('mirrorSetTotal'),
    setRow: $('mirrorSetRow'), slashes: Array.from(document.querySelectorAll('.mirror-slash')),
    placeholder: $('mirrorPlaceholder'), status: $('mirrorStatus'),
    primary: $('mirrorPrimary'), end: $('mirrorEnd'),
    exercises: Array.from(document.querySelectorAll('.mirror-ex')),
    debug: $('mirrorDebug'), debugToggle: $('mirrorDebugToggle'),
  };
  if (!el.view || !el.open || !el.video || !el.count || !el.countTarget || !el.setTotal) return;  // 网页结构不对时什么都不做

  const bridge = window.SetsMirrorBridge;  // index.html 里暴露的两个入口：切换视图、提示条
  const motion = window.Motion && typeof window.Motion.animate === 'function' ? window.Motion.animate : null;
  const reducedMotion = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };
  const animate = (target, keyframes, options) => {
    if (!motion || reducedMotion.matches || !target) return null;
    try { return motion(target, keyframes, options) || null; } catch (err) { return null; }
  };
  const settleEase = [0.22, 1, 0.36, 1];
  const travelEase = [0.38, 0.04, 0.18, 1];
  const poseTransform = (x,y,scale) => 'translate('+x+'px,'+y+'px) scale('+scale+')';
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const toast = (text, ms) => { if (bridge) bridge.toast(text, ms); };

  class UserError extends Error {
    constructor(code, detail) { super(code); this.code = code; this.detail = detail || ''; }
  }
  // 「打开 / 重连」流程的代次。关闭健身镜会让它加一；挂起的流程发现代次变了，
  // 就放弃并释放刚拿到的资源，不能再把界面拉回健身镜
  let openGeneration = 0;
  const stale = (generation) => generation !== openGeneration;
  class Cancelled extends Error {}  // 流程已经被「关闭健身镜」作废
  const withTimeout = (promise, ms, error) => new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(error), ms);
    promise.then((value) => { clearTimeout(timer); resolve(value); }, (err) => { clearTimeout(timer); reject(err); });
  });

  // ---- 运行时状态 ----
  let state = STATE.IDLE;
  let busy = false;             // 有命令在等后端确认：按钮暂时不可点，挡住快速双击
  let stream = null;            // 摄像头
  let ws = null;                // WebSocket
  let exercise = null;          // 用户选的动作
  let repCount = 0;             // 后端这一轮的总次数，唯一的计数来源
  let seenEvents = new Set();   // 已经处理过的 event_id
  let pending = new Map();      // request_id → { resolve, reject, timer }
  let requestSeq = 0;
  let frameId = 0;
  let sendRun = null;           // 当前这一轮发帧的令牌。换一个新对象就等于叫停上一轮
  let sendMode = 'none';        // none | probe | full | paused
  let latestPose = null, latestMetrics = null, pendingSummary = null;
  let lastDrawnFrame = -1, rafId = 0;
  let ended = false;            // 这一轮训练已经结束，要重新点「开始自动计数」
  let disconnected = false;     // 后端连接意外断开
  let debugOn = false;
  let lastPoseAt = 0;         // 最近一次收到识别结果的时刻（看门狗用）
  let latestVideoFrameAt = 0;   // 摄像头最近一次出新画面的时刻
  let lastCaptureAt = 0;        // 最近一次抓帧的时刻：定时器和「出新画面」共用这一条节流
  let lastCapturedFrameAt = 0;  // 上次抓到的是哪个画面
  let encoding = false;         // 上一帧还在编码：先不抓新的
  let cameraOpenedAt = 0, slowCameraWarned = false;
  let audio = null;
  let corner = null;            // 计数器飞行途中记着终点；true = 已经落到右下角
  let counterOn = false;        // 计数器现在是否显示着（从打开健身镜到关掉）
  let landed = false;           // 计数器是否已经落位
  let flightTimer = 0;          // 等着飞向右下角的定时器
  let landTimer = 0;            // 飞行开始后兜底用的定时器
  let flightMotion = null;      // 还在飞的那个动画（兜底落位时要把它停掉）
  let counterShownAt = 0;       // 计数器什么时候出现的
  let counterDirty = false;     // 飞行途中攒下的内容更新，落位后再做
  let counterMotions = [];      // 计数器上还在跑的动画：关闭时要停掉，不留过期的行内样式
  // 这一组的进度。健身镜只负责显示和走流程：次数以后端为准，组和记录以主页为准。
  // token 每开始一轮加一；异步的收尾流程都带着发起时的 token，这一轮过去了就不再执行（也挡住上一轮迟到的计数事件）
  // base：开始这一组时后端这一轮已经记到的次数。本组次数 = 后端这一轮的总次数 − base，
  // 所以组与组之间不停识别、不重新开始一轮：做完一组直接接着数下一组，中间不休息
  const set = { token: 0, phase: 'idle', reps: 0, base: 0, target: null, plan: null, setsDone: 0, setsTotal: null,
    closingText: '' };  // phase: idle | counting | closing | finished
  let setTimers = [];           // 一组结束那一串动画的定时器
  let tipText = '', tipUntil = 0;
  // 前端自己的性能计数（只用于显示）
  const perf = {
    cameraStamps: [], encodeMs: 0, encoded: 0, encodeFailed: 0, sentTimes: [], skipped: 0, repeats: 0, bytes: 0, serverErrors: 0,
    latencies: [],  // 每一帧从抓帧到结果回到页面用了多久（毫秒），只留最近一批
  };

  /* ============================================================
     小工具
     ============================================================ */
  function setState(next) {
    if ((state === STATE.TRAINING) !== (next === STATE.TRAINING)) {
      bridge?.timing?.(next === STATE.TRAINING);
    }
    state = next;
    if(next!==STATE.PAUSED)progress();
    else if($("trip"))setText("tripState","已暂停");
    el.view.dataset.state = next;
    if ([STATE.TRAINING,STATE.PAUSED].includes(next)) {
      animate(el.primary,{scale:[.978,1]},{duration:.23,ease:settleEase});
    }
    syncButtons();
    renderStatus();
  }

  function setBusy(on) {
    busy = on;
    syncButtons();
  }

  function setStatus(text) {
    if (el.status.textContent !== text) el.status.textContent = text;
  }

  function backendOrigin() {
    return /^https?:$/.test(location.protocol) ? location.origin : DEFAULT_ORIGIN;
  }
  const socketUrl = () => backendOrigin().replace(/^http/, 'ws') + '/ws';
  const exerciseName = (name) => tr(EXERCISE_NAMES[name]) || name || '';
  const percentile = (values, q) => {
    if (!values.length) return null;
    const sorted = [...values].sort((a, b) => a - b);
    return Math.round(sorted[Math.min(sorted.length - 1, Math.floor(q * (sorted.length - 1)))]);
  };
  const prunePerf = (now) => {  // 调试面板和帧率检查共用：只留最近两秒的记录
    while (perf.cameraStamps.length && perf.cameraStamps[0] < now - 2000) perf.cameraStamps.shift();
    while (perf.sentTimes.length && perf.sentTimes[0] < now - 2000) perf.sentTimes.shift();
  };

  function describeError(err) {
    switch (err && err.code) {
      case 'offline': return tr('本地 AI 服务没有启动。请先双击 启动本地服务.bat，等浏览器自动打开后再试。');
      case 'model_error': return tr('本地 AI 模型加载失败：') + err.detail;
      case 'model_timeout': return tr('本地 AI 服务一直没有准备好，请看 启动本地服务.bat 的窗口里有没有报错。');
      case 'unsupported': return tr('这个浏览器不支持调用摄像头，请用新版 Chrome 或 Edge。');
      case 'insecure': return tr('浏览器不允许在这个页面使用摄像头，请用 http://127.0.0.1:8765/ 打开网页。');
      case 'camera_denied': return tr('摄像头权限被拒绝了。请在浏览器地址栏的权限设置里允许摄像头，再重新打开健身镜。');
      case 'camera_missing': return tr('没有找到摄像头。');
      case 'camera_busy': return tr('摄像头打不开，可能正被其他程序占用（比如会议软件）。关掉占用摄像头的程序再试。');
      case 'camera_timeout': return tr('摄像头画面一直没出来，请重新打开健身镜。');
      case 'camera_lost': return tr('摄像头断开了，请检查连接后重新打开健身镜。');
      case 'socket_failed': return tr('连不上本地识别服务，请确认 启动本地服务.bat 的窗口还开着。');
      case 'session_exists': return tr('健身镜已经在另一个页面打开了，请先关闭那边的健身镜。');
      case 'model_not_ready': return tr('本地 AI 模型还没准备好，请稍等几秒再打开健身镜。');
      case 'command_failed': return tr('本地识别服务没有响应，请看 启动本地服务.bat 的窗口。');
      default: return tr('打开健身镜失败') + (err && err.name ? '（' + err.name + '）' : '') + '。';
    }
  }

  function cameraError(err) {
    const name = err && err.name;
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
      return new UserError(window.isSecureContext ? 'camera_denied' : 'insecure');
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') return new UserError('camera_missing');
    if (name === 'NotReadableError' || name === 'TrackStartError' || name === 'AbortError') return new UserError('camera_busy');
    const error = new Error(name || 'camera');
    error.name = name;
    return error;
  }

  /* ============================================================
     按钮和提示
     ============================================================ */
  const face=window.SetsFace;
  let lessonStage='', lessonHint='', learned=false, prepTimer, checkTimer;
  let guidePhase='', guideCount=0, prepUntil=0;
// Visual feedback only. A full bar never issues a repetition.
  const unit = v=>Math.max(0,Math.min(1,v));
  const visiblePoint = p=>p && p[2]>=.5 && Number.isFinite(p[0]) && Number.isFinite(p[1]);
  function visualRange(pose) {
    if(!pose.valid_pose) return null;
    if(exercise==='learned')return Number.isFinite(pose.progress)?unit(pose.progress):null;
    // Preset decision bands may span only a few degrees. For display use the
    // whole excursion, from hanging to horizontal or ear level to overhead.
    const p=pose.keypoints, f=pose.frame;
    if(!p||!f?.ey||!f.ex||!(f.shoulder_width>0))return null;
    const project=(dx,dy,axis)=>dx*axis[0]+dy*axis[1];
    const sides=[];
    for(const j of [5,6]){
      const a=p[j], b=p[j+(exercise==='lateral_raise'?2:4)];
      if(!visiblePoint(a)||!visiblePoint(b))return null;
      const dx=b[0]-a[0],dy=b[1]-a[1];
      const down=project(dx,dy,f.ey);
      if(exercise==='lateral_raise'){
        if(Math.hypot(dx,dy)<.12*f.shoulder_width)return null;
        const out=(j===5?-1:1)*project(dx,dy,f.ex);
        sides.push(unit((Math.atan2(out,down)*180/Math.PI-10)/80));
      }else if(exercise==='shoulder_press'){
        sides.push(unit((-down/f.shoulder_width-.5)/1.05));
      }else return null;
    }
    return (sides[0]+sides[1])/2;
  }
  // Smooth small fluctuations at rest. Keep large changes and direction
  // reversals responsive even when the detector's frame rate varies.
  let shown=null, measuredAt=0, missingTimer;
  const pct=v=>Math.round(v*100)+'%';
  function setText(id,value){const node=$(id);if(node.textContent!==value)node.textContent=value}
  function progress(pose) {
    if (!$('trip')) return;
    const teaching=!!lessonStage;
    const n=lessonStage==='checking'?5:guideCount;
    const active=!!pose && state===STATE.TRAINING && pose.exercise?.exercise===exercise;
    const now=performance.now();
    const p=teaching?n/5:active?visualRange(pose):null;
    const track=$('tripFill');
    const meter=$('trip');
    if(active&&!teaching){
      if(!Number.isFinite(p)){
        if(shown!==null && now-measuredAt<250)return;
        setText('tripState','等待关节入镜');setText('tripValue','—');
        meter.classList.add('uncertain');
        return;
      }
      const dt=now-measuredAt, diff=p-(shown??p);
      if(shown===null||dt>250||p===0||p===1||Math.abs(diff)>.065)shown=p;
      else if(Math.abs(diff)>.004){
        const tau=65-52*unit(Math.abs(diff)/.065);
        shown+=diff*(1-Math.exp(-Math.max(8,dt)/tau));
      }
      measuredAt=now;
      clearTimeout(missingTimer);
      missingTimer=setTimeout(()=>{
        if(state!==STATE.TRAINING||lessonStage)return;
        meter.classList.add('uncertain');setText('tripState','等待画面');setText('tripValue','—');
      },400);
    }else{
      clearTimeout(missingTimer);shown=null;measuredAt=0;
    }
    meter.classList.remove('uncertain');
    const value=teaching?p:shown;
    setText('tripTitle',teaching?'示范收集':'往返进度');
    setText('tripValue',teaching?n+' / 5':value===null?'—':pct(value));
    track.style.transform='scaleX('+(value??0)+')';
    const a=active?pose.home||0:0,b=active?pose.turn||1:1;
    $('tripHome').style.left=pct(a);$('tripTurn').style.left=pct(b);
    setText('tripStart',teaching?'4 次学习':'起点'+(a?' '+pct(a):''));
    setText('tripEnd',teaching?'1 次验证':'折返'+(b<1?' '+pct(b):''));
    const phases={BOTTOM:'起势',RISING:'去程',LIFTING:'去程',PRESSING:'去程',TOP:'折返',LOWERING:'回程',COMPLETED:'回到起点'};
    setText('tripState',teaching?(lessonStage==='checking'?'正在核对':lessonStage==='prep'?'准备起势':
      guidePhase==='locate'?'定位起势':n>=4?'验证中':'学习中'):
      state===STATE.PAUSED?'已暂停':!active?(learned&&exercise==='learned'?'已学会':'等待开始'):
      pose.lesson_reason==='DEVIATION'?'偏离示范路径':phases[pose.phase||pose.exercise.left_state]||'识别中');
  }

  // Keep the cue on the image short enough to read from a training distance.
  // Only a pose result can announce readiness, never the countdown alone.
  function showCue(text, ready=false){
    const cue=$('teachCue');
    if(!cue)return;
    el.box.classList.toggle('is-teaching',!!text);
    cue.hidden=!text;
    cue.dataset.ready=String(ready);
    if(cue.textContent===text)return;
    setText('teachCue',text);
    if(text)animate(cue,{opacity:[.72,1],y:[3,0]},{duration:.18,ease:settleEase});
  }
  function updateGuide(g){
    if(!g || g.phase==='prepare' || lessonStage!=='teach')return;
    const n=g.accepted;
    lessonHint=g.hint;
    if(g.phase===guidePhase && n===guideCount)return;
    guidePhase=g.phase;guideCount=n;
    const next=n===4?'验证 · 再做 1 次':'示范 '+(n+1)+' / 4';
    const cues={locate:'保持起势半秒',ready:n?next:'起势已锁定 · 开始',
      moving:next,return:'回到起势',relocate:'再做一次确认起势',hold:'保持起势',verify:'正在核对'};
    showCue(cues[g.phase]||next,['ready','moving','return'].includes(g.phase));
    syncButtons();
  }
  function clearLesson(){
    clearInterval(prepTimer);clearInterval(checkTimer);lessonStage='';lessonHint='';
    prepUntil=0;guidePhase='';guideCount=0;showCue('');
  }
  function lessonEvent(m){
    if(!lessonStage)return;
    clearInterval(checkTimer);
    if(m.stage==='checking'){
      lessonStage='checking';stopSending();
      stopPose();face?.waiting?.('');
      showCue('正在核对第 5 次');
      let sec=0;
      checkTimer=setInterval(()=>{setStatus('正在核对第 5 次 · '+(++sec)+' 秒')},1000);
    }else if(m.stage==='teach'){
      lessonStage='teach';updateGuide(m);startSending('full');
    }else{
      clearLesson();startSending('full');
      if(m.stage==='done'){
        learned=true;
        lessonHint=m.warning?'已学会 · 请再做几次，核对计数':'已学会 · 回到示范起势后开始计次';
      }
    }
    if(m.hint)lessonHint=m.hint;
    syncButtons();renderStatus();progress(lessonStage?latestPose:null);fitBox();
  }
  async function teach(relock=false){
    if(busy||disconnected||state!==STATE.MIRROR_READY||lessonStage==='checking')return;
    delete el.status.dataset.sticky;ended=false;
    if(lessonStage && !relock){
      clearLesson();syncButtons();
      try{await sendCommand('lesson',{op:'cancel'})}catch{enterDisconnected()}
      progress();renderStatus();return;
    }
    clearLesson();
    const gen=openGeneration, until=performance.now()+Number($('prepTime').value)*1000;
    prepUntil=until;
    lessonStage='prep';syncButtons();progress();
    const tick=()=>{
      const remaining=Math.ceil((until-performance.now())/1000);
      if(remaining>0){
        showCue('准备起势 · '+remaining);
        lessonHint='摆好动作的起始姿势，停稳半秒。看到“开始”再动。';
        setStatus(lessonHint);return
      }
      clearInterval(prepTimer);
      lessonStage='teach';lessonHint='请保持起势，等待锁定';
      showCue('正在定位起势');renderStatus();syncButtons();
      if(latestPose?.capture_ts>=until/1000)updateGuide(latestPose.guide);
    };
    prepTimer=setInterval(tick,120);tick();
    try{
      const ack=await sendCommand('lesson',{op:'teach',start_at:until/1000});
      if(gen!==openGeneration||prepUntil!==until)return;
      if(!ack.ok){clearLesson();syncButtons();renderStatus();toast('暂时无法开始示范');return}
      startSending('full');
    }catch{if(gen===openGeneration&&prepUntil===until)enterDisconnected()}
  }

  function syncButtons() {
    const training = state === STATE.TRAINING, paused = state === STATE.PAUSED;
    const ready = state === STATE.MIRROR_READY;
    const locked = busy || state === STATE.INITIALIZING || state === STATE.STOPPING || state === STATE.IDLE
      || set.phase === 'finished';  // 整套训练做完、正在放完成动画：按钮先锁住
    const closing = set.phase === 'closing';  // 一组刚做完，收尾动画还在放：放完才能点
    el.end.hidden = !(training || paused);
    const endLabel = set.plan && set.target == null ? tr('完成本组') : tr('结束训练');  // 没有目标次数：这一组做没做完由用户说了算
    if (el.end.textContent !== endLabel) el.end.textContent = endLabel;
    el.exercises.forEach((button) => {
      button.setAttribute('aria-checked', button.dataset.exercise === exercise ? 'true' : 'false');
      button.disabled = locked || training || paused || closing || !!lessonStage;
    });
    el.primary.disabled = locked || closing || (ready && !disconnected && !exercise);
    el.primary.textContent = training ? tr('暂停') : paused ? tr('继续')
      : ready && disconnected ? tr('重新连接')
      : set.phase === 'finished' ? tr('已完成') : tr('开始自动计数');
    if($('mirrorKicker')){
      setText('mirrorKicker',disconnected?'连接中断':lessonStage==='checking'?'正在核对':
        lessonStage==='prep'?'准备起势':lessonStage?(guideCount>=4?'最后一次验证':'动作示范'):
        training?'训练中':paused?'已暂停':ended?'训练结束':exercise==='learned'?(learned?'已学会动作':'动作示教'):'准备训练');
    }
    if($('teachRow')){
      const custom=ready&&!disconnected&&exercise==='learned';
      $('teachRow').hidden=!custom;
      $('teachAgain').hidden=!learned||!!lessonStage;
      if($('teachRelock'))$('teachRelock').hidden=lessonStage!=='teach'||guideCount>0;
      $('prepTime').disabled=!!lessonStage;
      if(custom){
        el.primary.textContent=lessonStage==='checking'?'正在核对…':lessonStage?'取消示范':learned?'开始自动计数':'开始示范';
        if(lessonStage==='checking')el.primary.disabled=true;
      }
      requestAnimationFrame(fitBox);
    }
    el.close.disabled = state === STATE.STOPPING;
  }

  const POSE_HINTS = {
    NO_PERSON: '没有检测到人，请站到摄像头前',
    SHOULDER_NOT_VISIBLE: '有肩膀没识别到，请正对摄像头，让双肩都在画面里',
    TOO_FAR_OR_TURNED: '请靠近一点、正对摄像头',
    SHOULDERS_TILTED: '请站正，或者把摄像头摆正',
    SHOULDER_TOO_NARROW: '请靠近一点、正对摄像头',
    TRUNK_TOO_SHORT: '请靠近一点、正对摄像头',
    TURNED_TOO_FAR: '请正对摄像头',
    TRUNK_TILTED: '请站正',
    FRAME_SKEWED: '请站正、正对摄像头',
  };
  const REJECT_HINTS = [
    [/^LEFT_.*NOT_STARTED|^LEFT_ARM_INCOMPLETE/, () => tr('左臂没有跟上，这次不算')],
    [/^RIGHT_.*NOT_STARTED|^RIGHT_ARM_INCOMPLETE/, () => tr('右臂没有跟上，这次不算')],
    [/_ABORTED_BEFORE_TOP$/, (code) => (code[0] === 'L' ? tr('左臂') : tr('右臂')) + tr('没有到位，这次不算')],
    [/_TOO_FAST$/, () => tr('动作太快，这次不算')],
    [/_TOO_SLOW$/, () => tr('动作太慢或中途停住，这次不算')],
    [/_KEYPOINT_LOST$/, () => tr('手臂没识别到，这次不算')],
    [/SYNC_EXCEEDED$/, () => tr('两臂不同步，这次不算')],
  ];

  function trainingHint() {
    const pose = latestPose;
    if (!pose || !pose.exercise) return tr('正在识别…');
    const now = performance.now();
    const info = pose.exercise;
    if(exercise==='learned'){
      if(/VIEW|SIDE_FLIP/.test(pose.lesson_reason))return '请回到示范时的朝向';
      if(!pose.valid_pose||pose.progress==null)return '请让运动关节保持可见';
      if(pose.lesson_reason==='DEVIATION')return '请沿示范路径运动';
      if(/GUARD|PHASE|REFERENCE/.test(pose.lesson_reason))return '请保持示范时的关节姿态';
      if(pose.phase==='BOTTOM'&&info.right_state==='BOTTOM'){
        if(pose.progress<=pose.home&&info.left_reason==='BOTTOM_CONFIRMED'&&info.right_reason==='BOTTOM_CONFIRMED')return '起势已就位，可以开始';
        if(pose.progress<=pose.home)return '已回到起势';
      }
      return ({TOP:'已到折返点，回到起势',LOWERING:'回程中',RISING:'去程中'})[pose.phase]||'请回到示范起势';
    }
    if (info.reason && info.reason !== 'COUNTED') {
      if (info.reason !== tipSource) {
        tipSource = info.reason;
        const hit = REJECT_HINTS.find(([pattern]) => pattern.test(info.reason));
        tipText = hit ? hit[1](info.reason) : '';
        tipUntil = now + 3200;
      }
      if (tipText && now < tipUntil) return tipText;
    } else {
      tipSource = '';  // 这一回结束了：同一个失误下次再出现，要重新提示
    }
    if (!pose.valid_pose) return tr('识别不到完整人体：') + (tr(POSE_HINTS[pose.reason]) || tr('请调整站位'));
    const rising = exercise === 'shoulder_press' ? 'PRESSING' : 'LIFTING';
    const states = [info.left_state, info.right_state];
    if (states.includes('TOP')) return exercise === 'shoulder_press' ? tr('已推到顶点，慢慢放回耳边') : tr('已抬到位，慢慢放下');
    if (states.includes('LOWERING')) return tr('正在放下…');
    if (states.includes(rising)) return exercise === 'shoulder_press' ? tr('正在上推…') : tr('正在抬起…');
    return tr(START_HINTS[exercise]) || tr('请从起始姿势开始');
  }
  let tipSource = '';

  function readyHint() {
    const pose = latestPose;
    if (disconnected) return null;                       // 断线提示由断线处理那边负责，不覆盖
    if (ended && el.status.dataset.sticky === '1') return null;  // 训练结束后的成绩提示保留到下一次动作
    if(exercise==='learned')return lessonHint || (learned?'回到起势后开始计次':'从动作自己的起势开始，双手可以抬起。示范 4 次，再做 1 次验证。');
    if (!pose && face) return '正在准备识别…';
    if (!pose) return exercise ? tr('正在检查站位…') : tr('请选择动作');
    if (!pose.valid_pose) return tr(POSE_HINTS[pose.reason]) || tr('请调整站位');
    return exercise ? tr('已就位，可以开始训练') : tr('已就位。请选择动作');
  }

  // 一组做完、这一轮已经结束（要换动作，或者整套做完）：这时没有在发帧，提示只说下一步。
  // 同一个动作的下一组不用等：识别没停，提示照常是识别情况。计数器上只有两行数字，这些都写在这里
  function closingHint() {
    if (disconnected) return null;  // 断线提示由断线处理那边负责，不覆盖
    if (set.phase === 'idle') return null;
    return set.closingText;
  }

  function renderStatus() {
    if (state === STATE.PAUSED) { setStatus(tr('已暂停。点「继续」后从起始姿势重新开始。')); return; }
    if (state === STATE.TRAINING) { setStatus(trainingHint()); return; }
    if (state === STATE.MIRROR_READY) { const hint = set.phase === 'idle' ? readyHint() : closingHint(); if (hint !== null) setStatus(hint); }
  }

  /* ============================================================
     摄像头
     ============================================================ */
  function releaseStream(media) {
    media.getTracks().forEach((track) => { track.removeEventListener('ended', onTrackEnded); track.stop(); });
  }

  async function openCamera(generation) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new UserError('unsupported');
    if (!window.isSecureContext) throw new UserError('insecure');
    // 用 ideal 而不是强制：摄像头满足不了某个建议值时，仍然会用它支持的格式打开
    const constraints = { video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 30 } }, audio: false };
    let media;
    try {
      media = await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err) {
      if (err && err.name === 'OverconstrainedError') {
        media = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      } else {
        throw cameraError(err);
      }
    }
    if (stale(generation)) { releaseStream(media); throw new Cancelled(); }  // 等待授权期间健身镜被关闭：立刻释放刚拿到的摄像头
    stream = media;
    stream.getTracks().forEach((track) => track.addEventListener('ended', onTrackEnded));

    const video = el.video;
    video.srcObject = stream;
    if (video.readyState < 1) {  // 必须等画面尺寸确定下来才能开始采集
      await withTimeout(new Promise((resolve) => video.addEventListener('loadedmetadata', resolve, { once: true })),
        10000, new UserError('camera_timeout'));
    }
    if (stale(generation)) throw new Cancelled();  // 等待画面期间被关闭：资源已由关闭流程释放
    if (!video.videoWidth || !video.videoHeight) throw new UserError('camera_timeout');
    try { await video.play(); } catch (err) { /* 播放被浏览器拦下也不影响采集 */ }
    fitBox();
    stageReady();  // 画面区域的尺寸定了：计数器可以飞向右下角了
    cameraOpenedAt = performance.now();
    countCameraFrames();
    if (el.placeholder) el.placeholder.hidden = true;
    face?.waiting?.("正在定位…");
  }

  function countCameraFrames() {
    if (!el.video.requestVideoFrameCallback) return;
    const tick = () => {
      if (state === STATE.IDLE) return;
      latestVideoFrameAt = performance.now();  // 摄像头出了一个新画面
      perf.cameraStamps.push(latestVideoFrameAt);
      captureIfDue();                         // 新画面一到就发，不等下一个定时器
      el.video.requestVideoFrameCallback(tick);
    };
    el.video.requestVideoFrameCallback(tick);
  }

  function onTrackEnded() {
    if (state === STATE.IDLE || state === STATE.STOPPING) return;
    stopSending();
    const wasTraining = state === STATE.TRAINING || state === STATE.PAUSED;
    ended = ended || wasTraining;
    abandonSet();
    teardownSocket();  // 摄像头没了，这条识别连接没有意义了：关掉，重新连接时会建一条新的
    setState(STATE.MIRROR_READY);
    disconnected = true;  // 摄像头没了：主按钮变成「重新连接」，点它会重新走一遍打开流程
    setStatus(tr('摄像头断开了，请检查连接后点「重新连接」。'));
    syncButtons();
  }

  // 画面区域按视频的真实宽高比来定大小：不拉伸、不裁切，骨架层和视频严格重合。
  // 摄像头还没出画面时先按 4:3 摆好：计数器和状态提示从一打开就有地方待
  function fitBox() {
    const video = el.video;
    const stage = el.box.parentElement;
    if (!stage) return;
    const style = getComputedStyle(stage);
    const availW = stage.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    const availH = stage.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom);
    const ratio = video.videoWidth && video.videoHeight ? video.videoWidth / video.videoHeight : DEFAULT_RATIO;
    let width = availW, height = width / ratio;
    if (height > availH) { height = availH; width = height * ratio; }
    el.box.style.width = Math.round(width) + 'px';
    el.box.style.height = Math.round(height) + 'px';
    // Keep the meter close to the picture on narrow, tall displays.
    if ($('trip')) {
      el.view.style.setProperty('--preview-width', Math.round(width)+'px');
      el.view.style.setProperty('--preview-space', Math.max(0,Math.round((availH-height)/2))+'px');
    }
  }

  /* ============================================================
     WebSocket 和控制命令
     ============================================================ */
  function parseMessage(data) {
    try {
      const message = JSON.parse(data);
      return message && typeof message === 'object' ? message : null;
    } catch (err) { return null; }
  }

  function connectSocket(generation) {
    return new Promise((resolve, reject) => {
      let socket;
      if (stale(generation)) { reject(new Cancelled()); return; }  // 等待期间健身镜被关闭：不要再建连接
      try { socket = new WebSocket(socketUrl()); } catch (err) { reject(new UserError('socket_failed')); return; }
      ws = socket;
      let ready = false;
      const settle = (err, message) => {
        clearTimeout(timer);
        socket.onmessage = null;
        if (err) { socket.onclose = null; try { socket.close(); } catch (e) { /* 已经关了 */ } if (ws === socket) ws = null; reject(err); }
        else resolve(message);
      };
      const timer = setTimeout(() => settle(new UserError('socket_failed')), 8000);
      socket.onmessage = (event) => {
        const message = parseMessage(event.data);
        if (!message) return;
        if (message.type === 'server_ready') {
          if (stale(generation)) { settle(new Cancelled()); return; }  // 等待期间被关闭：关掉这条刚建立的连接
          ready = true;
          clearTimeout(timer);
          socket.onmessage = onMessage;   // 之后的消息按常规处理
          socket.onclose = onSocketClosed;
          resolve(message);
        } else if (message.type === 'error') {
          settle(new UserError(message.code === 'session_exists' || message.code === 'model_not_ready' ? message.code : 'socket_failed'));
        }
      };
      socket.onclose = () => { if (!ready) settle(new UserError('socket_failed')); };
    });
  }

  function sendCommand(type, fields, timeoutMs = COMMAND_TIMEOUT_MS) {
    return new Promise((resolve, reject) => {
      if (!ws || ws.readyState !== WebSocket.OPEN) { reject(new UserError('socket_failed')); return; }
      const requestId = 'c' + (++requestSeq);
      const timer = setTimeout(() => { pending.delete(requestId); reject(new UserError('command_failed')); }, timeoutMs);
      pending.set(requestId, { resolve, reject, timer });
      ws.send(JSON.stringify(Object.assign({ type, request_id: requestId }, fields || {})));
    });
  }

  function failPending(error) {
    pending.forEach(({ reject, timer }) => { clearTimeout(timer); reject(error); });
    pending.clear();
  }

  function onMessage(event) {
    const message = parseMessage(event.data);
    if (!message) return;
    switch (message.type) {
      case 'ack': {
        const entry = pending.get(message.request_id);
        if (entry) { pending.delete(message.request_id); clearTimeout(entry.timer); entry.resolve(message); }
        break;
      }
      case 'lesson': lessonEvent(message);break;
      case 'pose_update':
        if (!!message.preview_only !== (state === STATE.PAUSED)) break;
        if(lessonStage==='teach')updateGuide(message.guide);
        if (!message.preview_only) progress(message);
        latestPose = message; lastPoseAt = performance.now();
        perf.latencies.push(lastPoseAt - message.capture_ts * 1000);  // 抓帧 → 结果回到页面（后端的时间戳单位是秒）
        if (perf.latencies.length > 240) perf.latencies.shift();
        if (state === STATE.TRAINING || state === STATE.MIRROR_READY) renderStatus();
        break;
      case 'rep_completed': onRepCompleted(message); break;
      case 'metrics': latestMetrics = message; break;
      case 'session_summary': pendingSummary = message; break;
      case 'error': onServerError(message); break;
      default: break;
    }
  }

  // 数字滚动、提示音、震动都由同一个经过校验的 rep_completed 触发，不从别处加次数
  function onRepCompleted(message) {
    // 换组的动画还在放、识别没停：这时到达的次数是下一组的，先记下，等数字滚回 0 再显示
    const nextSet = state === STATE.TRAINING && set.phase === 'closing' && sendMode === 'full';
    if (state !== STATE.TRAINING || (set.phase !== 'counting' && !nextSet)) return;  // 暂停、这一轮已经结束：都不再计数
    if (!message.event_id || seenEvents.has(message.event_id)) return;  // 同一个事件只处理一次
    seenEvents.add(message.event_id);
    repCount = message.rep_count;                                        // 次数以后端为准，不在前端自己加
    set.reps = repCount - set.base;
    if (!nextSet) rollNumber('reps', set.reps, true);
    playSound();
    if (navigator.vibrate) navigator.vibrate(12);
    labelCounter();
    if (set.target != null && set.reps >= set.target) completeSet();     // 到了目标：这一组结束
  }

  // 这一组没法继续了（断线、摄像头断了）：做到一半的数字留在计数器上，重新开始时再归零
  function abandonSet() {
    if (set.phase === 'counting' || set.phase === 'closing') set.phase = 'idle';
  }

  // 停下识别之后把骨架清掉：不发帧就不会有新的结果，留着上一帧的骨架看起来像卡住了
  // When a set ends, resume preview on the same socket to keep the protected view live.
  async function restorePreview() {
    if(!face||disconnected||state!==STATE.MIRROR_READY)return;
    const generation=openGeneration, socket=ws;
    try{
      const ack=await sendCommand('lesson',{op:'preview'});
      if(ack.ok&&!stale(generation)&&state===STATE.MIRROR_READY&&ws===socket)startSending('full');
    }catch{if(!stale(generation)&&ws===socket)enterDisconnected()}
  }

  function stopPose() {
    latestPose = null;
    lastDrawnFrame = -1;
    overlayCtx.clearRect(0, 0, el.overlay.width, el.overlay.height);
  }

  function onServerError(message) {
    perf.serverErrors += 1;
    if (message.code === 'internal_error' && !message.fatal) {
      toast(tr('识别出错，已恢复：') + (tr(message.detail) || ''), 4000);  // 后端放弃了这一下动作，让用户知道这一下为什么没算
    }
    if (message.fatal) {                                  // 后端明确说这次会话不能再用
      stopSending();
      ended = ended || state === STATE.TRAINING || state === STATE.PAUSED;
      abandonSet();
      teardownSocket();
      disconnected = true;
      setState(STATE.MIRROR_READY);
      setStatus(tr(message.message) || tr('后端出错，连接已断开。'));
      syncButtons();
    }
  }

  function onSocketClosed() {
    if (ws) ws = null;
    failPending(new UserError('socket_failed'));
    enterDisconnected();
  }

  // 连接断了、命令超时、后端长时间不回结果，都走这里：后端执行到哪一步不知道，统一按「连接中断」处理——
  // 停发帧、放开旧连接、回到等待界面，让用户点「重新连接」重新开始
  function enterDisconnected() {
    if (state === STATE.IDLE || state === STATE.STOPPING) return;
    if (disconnected && state === STATE.MIRROR_READY) return;  // 已经处理过，别把更具体的提示盖掉
    stopSending();
    const wasTraining = state === STATE.TRAINING || state === STATE.PAUSED;
    ended = ended || wasTraining;
    abandonSet();  // 计数器不收起：它是健身镜会话的一部分，做到一半的数字留着
    clearLesson();learned=false;progress();
    disconnected = true;
    setState(STATE.MIRROR_READY);
    setStatus(wasTraining
      ? tr('后端连接断开，训练已中断。本组已计数 {0} 次。', set.reps)
      : tr('后端连接断开。'));
    syncButtons();
  }

  // 暂停时保留实时取景。贴纸帧迟到时退回动态模糊画面，避免定格。
  function watchdog() {
    const silent = performance.now() - lastPoseAt;
    if (sendMode === 'paused') {
      if (silent > 950 && latestPose) {
        stopPose();
        face?.waiting?.('');
      }
      return;
    }
    if(sendMode!=='full'||(state!==STATE.TRAINING&&!(face&&state===STATE.MIRROR_READY)))return;
    if (silent >= POSE_DEAD_MS) { teardownSocket(); enterDisconnected(); return; }
    if(face && silent>950){
      face.waiting?.('正在同步画面…');
      overlayCtx.clearRect(0,0,el.overlay.width,el.overlay.height);
    }
    if (silent >= POSE_WARN_MS) setStatus(face?'正在准备识别，请稍候…':tr('后端好像没有响应，再等一会儿…'));
  }

  // 摄像头帧率低时光线通常不够：曝光被拉长，画面和骨架一起卡，动作快了还会漏计。每次打开健身镜只提醒一次
  function checkCameraSpeed() {
    if (slowCameraWarned || !cameraOpenedAt || state === STATE.IDLE || state === STATE.STOPPING) return;
    const now = performance.now();
    if (now - cameraOpenedAt < 4000 || document.visibilityState === 'hidden') return;
    const fps = perf.cameraStamps.filter((t) => t > now - 2000).length / 2;
    if (fps > 0 && fps < SLOW_CAMERA_FPS) {
      slowCameraWarned = true;
      toast(tr('摄像头只有约 {0} 帧/秒，请增加正面照明以减少卡顿。', Math.round(fps)), 7000);
    }
  }

  function teardownSocket() {
    if (!ws) return;
    const socket = ws;
    ws = null;
    socket.onclose = socket.onmessage = null;
    try { socket.close(); } catch (err) { /* 已经关了 */ }
    failPending(new UserError('socket_failed'));
  }

  /* ============================================================
     图像帧：Canvas → JPEG → 二进制 WebSocket 消息
     ============================================================ */
  const captureCanvas = document.createElement('canvas');
  const captureCtx = captureCanvas.getContext('2d');

  function captureSize() {
    const width = el.video.videoWidth, height = el.video.videoHeight;
    const ratio = Math.min(1, MAX_SIDE / Math.max(width, height));
    return [Math.round(width * ratio), Math.round(height * ratio)];
  }

  function startSending(mode) {
    stopSending();
    sendMode = mode;
    if (mode !== 'probe') lastPoseAt = performance.now();  // 从现在起应该开始收到识别结果
    const token = sendRun = {};
    lastCaptureAt = 0;  // 刚切换发送模式：第一帧立刻发
    (async () => {
      while (sendRun === token) {
        captureIfDue();
        await sleep(sendInterval());
      }
    })();
  }

  const sendInterval = () => (sendMode === 'probe' ? PROBE_INTERVAL_MS : SEND_INTERVAL_MS);

  // 定时器每到一个间隔调用一次，摄像头出新画面时也调用一次，发多快只在这里决定。
  // 不发的情况：离上一帧太近、上一帧还在编码、要发的还是上次发过的那个画面（省掉重复的推理）。
  // 摄像头很久没出新画面时（后台标签页可能收不到通知）就照常发，不让后端以为断线
  function captureIfDue() {
    if (sendMode === 'none' || encoding) return;
    const now = performance.now();
    if (now - lastCaptureAt < sendInterval()) return;
    const sameFrame = latestVideoFrameAt && latestVideoFrameAt === lastCapturedFrameAt
      && now - latestVideoFrameAt < REPEAT_FRAME_MAX_AGE_MS;
    if (sameFrame) { perf.repeats += 1; return; }
    lastCaptureAt = now;
    lastCapturedFrameAt = latestVideoFrameAt;
    encoding = true;
    captureAndSend().finally(() => { encoding = false; });
  }

  function stopSending() {
    sendRun = null;
    sendMode = 'none';
  }

  async function captureAndSend() {
    const socket = ws;
    const token = sendRun;
    if (!socket || socket.readyState !== WebSocket.OPEN || el.video.readyState < 2) { perf.skipped += 1; return; }
    if (socket.bufferedAmount > MAX_BUFFERED_BYTES) { perf.skipped += 1; return; }  // 发送缓存太大：跳过这一帧，不堆积
    const [width, height] = captureSize();
    if (captureCanvas.width !== width || captureCanvas.height !== height) {
      captureCanvas.width = width;
      captureCanvas.height = height;
    }
    const captureTs = performance.now();
    captureCtx.drawImage(el.video, 0, 0, width, height);   // 原始画面，没有镜像
    const encodeStart = performance.now();
    const blob = await new Promise((resolve) => captureCanvas.toBlob(resolve, 'image/jpeg', JPEG_QUALITY));
    perf.encodeMs += performance.now() - encodeStart;
    if (!blob) { perf.encodeFailed += 1; return; }
    const bytes = new Uint8Array(await blob.arrayBuffer());
    if (!token || token !== sendRun || ws !== socket) return; // 暂停前后在途的帧不能混用
    const payload = new Uint8Array(13 + bytes.length);
    const view = new DataView(payload.buffer);             // 和后端约定：大端序
    view.setUint8(0, PROTOCOL_VERSION);
    view.setUint32(1, frameId, false);
    view.setFloat64(5, captureTs, false);
    payload.set(bytes, 13);
    if (socket.readyState !== WebSocket.OPEN || socket.bufferedAmount > MAX_BUFFERED_BYTES) { perf.skipped += 1; return; }
    face?.store(frameId,captureCanvas);
    socket.send(payload);
    frameId = (frameId + 1) >>> 0;
    perf.encoded += 1;
    perf.bytes += payload.length;
    perf.sentTimes.push(performance.now());
  }

  /* ============================================================
     计数器：健身镜打开期间一直在。打开时在画面正中央出现、飞到右下角，
     之后选动作、计数、换组都不消失、不重建，关健身镜才收起。
     内容：当前组次数 / 目标、已完成组数 / 总组数，只有这两行。数字沿用主页的滚动数字。
     ============================================================ */
  const CORNER_SCALE = 0.4;   // 落到右下角时缩到这么大，和样式里 .is-corner 的字号保持一致
  const ACCENT = '#bdf34b';   // 完成时数字亮一下的颜色，和主页的强调色（--acc）一致
  const odometers = { reps: null, sets: null };

  const track = (controls) => { if (controls) counterMotions.push(controls); return controls; };

  // 定时器挂在当前这一组上：换了组（或关了健身镜）就不再执行
  function later(ms, fn) {
    const token = set.token;
    setTimers.push(setTimeout(() => { if (set.token === token && state !== STATE.IDLE) fn(); }, ms));
  }
  const clearSetTimers = () => { setTimers.forEach(clearTimeout); setTimers = []; };

  // 滚动数字沿用主页那一套（同一种字体、同样的滚动效果）；原页面的脚本没加载时退回到普通数字
  function rollNumber(kind, value, withMotion) {
    const root = kind === 'reps' ? el.countValue : el.setValue;
    if (!odometers[kind] && bridge && bridge.createOdometer) odometers[kind] = bridge.createOdometer(root, { flex: true });
    if (odometers[kind]) odometers[kind].set(String(value), null, { animate: withMotion && !reducedMotion.matches });
    else root.textContent = String(value);
  }

  // 训练进度以主页为准：当前练到哪个动作、目标多少次、做完了几组。没设计划次数就没有目标，不替用户编一个
  function readWorkout() {
    set.plan = bridge && bridge.workout ? bridge.workout() : null;
    if (!set.plan) set.target = null; // 训练全部做完时沿用最后一个动作的目标，屏幕上的数字不动
    else if (!set.plan.complete) set.target = set.plan.reps ? set.plan.reps : null;
  }

  function labelCounter() {
    const target = set.target == null ? tr('不限') : set.target + tr(' 次');
    const sets = set.setsTotal == null ? tr('没有组数目标') : tr('共 {0} 组', set.setsTotal);
    el.count.setAttribute('aria-label', tr('本组 {0} 次，目标 {1}；已完成 {2} 组，{3}', set.reps, target, set.setsDone, sets));
  }

  // 把训练进度画到计数器上。飞行途中不改内容（宽度一变落点就不准），先记下，落位后再更新
  function renderCounter(withMotion = false) {
    if (!landed && counterOn) { counterDirty = true; return; }
    const plan = set.plan;
    if (!plan) { set.setsDone = 0; set.setsTotal = null; }
    else if (!plan.complete) { set.setsDone = plan.done; set.setsTotal = plan.sets; }
    el.countTarget.textContent = set.target == null ? '—' : String(set.target);
    el.setTotal.textContent = set.setsTotal == null ? '—' : String(set.setsTotal);
    rollNumber('sets', set.setsDone, withMotion);
    labelCounter();
  }

  // 主页那边的训练进度变了（别的标签页改了计划、撤销了一组）：同步到计数器。
  // 计数中、收尾中只更新数据，不动屏幕上的数字
  function syncWorkout() {
    if (set.phase === 'closing' || set.phase === 'finished') return;
    if (set.phase === 'counting') {
      const latest = bridge?.workout?.();
      const changed = ['startedAt', 'at', 'name', 'done', 'reps'].some(k => latest?.[k] !== set.plan?.[k]);
      if (!changed) return;
      teardownSocket();
      enterDisconnected();
      exercise = null;
      setStatus(tr('其他页面已更改训练，请重新连接并选择动作。'));
      syncButtons();
    }
    readWorkout();
    renderCounter(true);
  }

  function computeCorner() {
    const box = el.box.getBoundingClientRect();
    const width = el.countInner.offsetWidth, height = el.countInner.offsetHeight;  // 布局尺寸，不受缩放影响
    const margin = 18;
    return {
      scale: CORNER_SCALE,
      x: box.width / 2 - margin - (width * CORNER_SCALE) / 2,   // 从舞台中心到右下角的位移
      y: box.height / 2 - margin - (height * CORNER_SCALE) / 2,
    };
  }

  const stopMotion = (controls) => { try { controls.stop(); } catch (err) { /* 已经结束 */ } };

  // 计数器上还在跑的动画全部停掉（关闭健身镜时用）
  function stopCounterMotion() {
    counterMotions.forEach(stopMotion);
    counterMotions = [];
    flightMotion = null;
  }

  function landInCorner() {
    clearTimeout(landTimer);
    landTimer = 0;
    if (flightMotion) {  // 兜底定时器先到：飞行动画还没放完，把它停掉
      stopMotion(flightMotion);
      flightMotion = null;
    }
    // 飞行结束后交给样式接管：计数器贴着右下角对齐，之后位数变多时向左生长，不会在角落里抖动
    el.count.classList.add('is-corner');
    el.box.classList.add('is-corner');  // 状态提示据此让到左下角
    el.countInner.style.transform = '';
    el.countInner.style.opacity = '';
    el.countInner.style.willChange = '';
    corner = true;
    landed = true;
    // 引擎在动画结束之后还会把终点位移补写回行内样式（样式里的 !important 已经让它不起作用）。
    // 等它写完再清一次，不留过期的 transform
    setTimeout(() => { if (landed) el.countInner.style.transform = ''; }, 150);
    if (counterDirty) { counterDirty = false; renderCounter(false); }
  }

  function showCounter() {
    corner = null;
    landed = false;
    counterDirty = false;
    readWorkout();           // 有训练计划的话，马上读出当前动作的目标次数
    rollNumber('reps', 0, false);  // 上一次留在滚动数字里的次数清掉
    renderCounter(false);
    counterOn = true;
    el.count.hidden = false;
    el.count.classList.remove('is-corner');
    el.box.classList.remove('is-corner');
    el.countInner.style.transform = '';
    el.countInner.style.opacity = '0';
    if (el.placeholder) el.placeholder.hidden = true;  // 计数器就在正中央，不和「摄像头还没打开」叠在一起
    counterShownAt = performance.now();
  }

  // 出现：在画面正中央淡入并微微放大；斜杠同时从下往上「画」出来，之后它是计数器的固定结构
  function appearCounter() {
    el.countInner.style.willChange = 'transform';  // 只在动画期间提升成合成层，动画结束就撤掉
    if (!motion || reducedMotion.matches) { el.countInner.style.opacity = '1'; landInCorner(); return; }
    const intro = animate(el.countInner, {
      opacity:[0,1], transform:['translateY(6px) scale(.91)','translateY(0px) scale(1)']
    }, {duration:.36,ease:settleEase});
    if (intro) track(intro);
    else el.countInner.style.opacity='1';
    el.slashes.forEach((slash,i) => track(animate(slash, {
      opacity:[0,1], transform:['scaleY(.25)','scaleY(1)']
    }, {duration:.32,delay:.06+i*.035,ease:settleEase})));
  }

  // 画面区域的尺寸定下来（摄像头出了画面）之后才飞，落点按真实尺寸量。在正中央至少停 0.7 秒，和原来的节奏一样
  function stageReady() {
    if (landed || !counterOn || flightTimer || state === STATE.IDLE || state === STATE.STOPPING) return;
    if (!el.video.videoWidth) return;  // 摄像头还没出画面：区域大小还会变，先不飞
    const generation = openGeneration;
    flightTimer = setTimeout(() => {
      flightTimer = 0;
      if (stale(generation) || landed || !counterOn) return;
      const target = computeCorner();  // 起飞前量好终点：之后即使布局变了也按这个飞
      corner = target;
      // Motion composits translation and scale on one transform track in the browser.
      const travel = el.countInner.animate
        ? {transform:[poseTransform(0,0,1),poseTransform(target.x,target.y,target.scale)]}
        : {x:target.x,y:target.y,scale:target.scale};
      const moving = animate(el.countInner, travel, {duration:.72,ease:travelEase});
      if (!moving) { landInCorner(); return; }
      track(moving);
      flightMotion = moving;
      Promise.resolve(moving).catch(() => {}).then(() => {
        if (stale(generation) || !counterOn || flightMotion!==moving) return;
        flightMotion = null;
        landInCorner();
      });
      landTimer = setTimeout(() => {  // 后台标签页里引擎的完成通知可能迟迟不来：到时间照样落位
        landTimer = 0;
        if (!stale(generation) && counterOn) landInCorner();
      }, LAND_FALLBACK_MS);
    }, Math.max(0, 700 - (performance.now() - counterShownAt)));
  }

  function hideCounter() {
    clearTimeout(flightTimer);
    clearTimeout(landTimer);
    flightTimer = 0;
    landTimer = 0;
    clearSetTimers();
    counterOn = false;
    counterDirty = false;
    stopCounterMotion();
    el.count.hidden = true;
    corner = null;
    landed = false;
    el.count.classList.remove('is-corner');
    el.box.classList.remove('is-corner');
    // 不留过期的行内样式：下次出现时从头来。引擎在动画被停掉之后还会再写一两帧，所以稍后再清一次
    clearCounterStyles();
    setTimeout(() => { if (!counterOn) clearCounterStyles(); }, 150);
  }

  function clearCounterStyles() {
    [el.count, el.countInner, el.countValue, el.setValue, el.setRow, ...el.slashes].forEach((node) => {
      if (!node || !node.style) return;
      node.style.transform = '';
      node.style.opacity = '';
      node.style.willChange = '';
      node.style.color = '';
      node.style.filter = '';
    });
  }

  // 完成反馈：数字轻轻放大一点、亮一下强调色再回来。不做全屏动画
  function highlight(target) {
    track(animate(target, { scale: [1, 1.06, 1] }, { duration: 0.5, ease: [0.65, 0, 0.35, 1] }));
    track(animate(target, { color: [ACCENT, '#f5f5f7'] }, { duration: 0.9, ease: [0.22, 1, 0.36, 1] }));
  }

  // 等一个动画放完再做下一步。后台标签页里引擎的完成通知可能迟迟不来：
  // 等满 fallback 毫秒就把动画停掉，照样往下走。换了组、或者健身镜正在关，就不再做
  function afterMotion(controls, fallbackMs, fn) {
    const token = set.token;
    let settled = false;
    const next = (timedOut) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (set.token !== token || !counterOn || state === STATE.STOPPING) return;
      if (timedOut) stopMotion(controls);
      fn();
    };
    const timer = setTimeout(() => next(true), fallbackMs);
    Promise.resolve(controls).catch(() => {}).then(() => next(false), () => next(false));
  }

  // 整套训练做完的收尾：计数器从右下角飞回画面正中央 → 消散 → 离开健身镜去总结页。
  // 飞回去和飞出来是同一段位移，只是方向反过来
  function returnFlight(duration){
    // Fly the anchor itself. Its children keep their corner layout through the exit.
    if(!landed||!el.count.animate||reducedMotion.matches)return null;
    const box=el.box.getBoundingClientRect(), here=el.count.getBoundingClientRect();
    const x=box.left+box.width/2-here.left-here.width/2;
    const y=box.top+box.height/2-here.top-here.height/2;
    const a=animate(el.count,{
      transform:[poseTransform(0,0,1),poseTransform(x,y,1/CORNER_SCALE),poseTransform(x,y,1.035/CORNER_SCALE)],
      opacity:[1,1,0],filter:['blur(0px)','blur(0px)','blur(5px)']
    },{duration:duration/1000,times:[0,.74,1],ease:[travelEase,[.4,0,.9,.5]]});
    if(!a)return null;
    track(a);
    return Promise.race([Promise.resolve(a).catch(()=>{}),sleep(duration+100)]);
  }

  function finishMirror() {
    if (!counterOn || state === STATE.STOPPING) return;
    const backHome=returnFlight(1150);
    if(backHome){
      const generation=openGeneration;
      backHome.then(()=>{if(!stale(generation)&&counterOn)closeMirror('done')});
      return;
    }
    if (!landed || !motion || reducedMotion.matches) { closeMirror('done'); return; }
    setStatus('');  // 状态提示不用跟着挪位置：马上就要离开了
    // 先量：计数器现在贴在右下角，它的中心离画面中心多远
    const box = el.box.getBoundingClientRect(), here = el.count.getBoundingClientRect();
    const x = here.left + here.width / 2 - (box.left + box.width / 2);
    const y = here.top + here.height / 2 - (box.top + box.height / 2);
    // 撤回正中央、恢复原来的字号，并在同一帧里写上刚量到的位移：看起来还停在右下角
    el.count.classList.remove('is-corner');
    el.box.classList.remove('is-corner');
    corner = null;
    landed = false;
    el.countInner.style.willChange = 'transform';
    el.countInner.style.transform = 'translate(' + x + 'px, ' + y + 'px) scale(' + CORNER_SCALE + ')';
    const back = animate(el.countInner, { x: [x, 0], y: [y, 0], scale: [CORNER_SCALE, 1] }, { duration: 0.85, ease: [0.22, 1, 0.36, 1] });
    if (!back) { closeMirror('done'); return; }
    track(back);
    flightMotion = back;
    afterMotion(back, LAND_FALLBACK_MS, () => {
      flightMotion = null;
      el.countInner.style.transform = '';  // 已经回到正中央，不再需要位移
      el.countInner.style.willChange = 'opacity, transform';
      // 消散：变模糊、放大一点、淡出
      const fade = animate(el.countInner, { opacity: [1, 0], scale: [1, 1.12], filter: ['blur(0px)', 'blur(14px)'] }, { duration: 0.6, ease: [0.55, 0, 1, 0.45] });
      if (!fade) { closeMirror('done'); return; }
      track(fade);
      afterMotion(fade, 800, () => closeMirror('done'));
    });
  }

  // 一组结束：做满了目标次数，或者没有目标时用户点了「完成本组」。
  // 顺序 = 先确认完成（数字亮一下）→ 已完成组数加一 → 本组次数滚回 0 → 直接接着数下一组，中间不休息。
  // 整个过程里计数器不消失、不重建，只有数字在滚。
  // 同一个动作的组与组之间不停识别、不结束后端这一轮（本组次数 = 后端这一轮的总次数 − base），
  // 所以换组那一瞬间做的动作不会丢。只有这个动作的组数做齐了——要换动作，或者整套做完——才结束后端这一轮
  async function completeSet() {
    const token = set.token;
    const plan = set.plan;
    if (!plan) return;
    const last = plan.done + 1 >= plan.sets;  // 做完这一组，这个动作的组数就齐了
    clearSetTimers();         // 上一次收尾还没放完的步骤作废（目标次数很少、做得又快时会接着来）
    set.phase = 'closing';    // 动画期间到达的次数算下一组的，等数字滚回 0 再显示
    set.base = repCount;
    syncButtons();
    // 有效动作已经确认。先保存成绩，结束命令只负责停止后端这一轮。
    if (last) {
      stopSending();
      stopPose();
      bridge?.timing?.(false);
    }
    delete el.status.dataset.sticky;
    highlight(el.countValue);
    bridge?.completeSet?.();
    readWorkout();
    if (last) {
      try {
        const ack = await sendCommand('end_training');
        if (!ack.ok) throw new UserError('command_failed');
      } catch (err) {
        if (set.token !== token || state === STATE.IDLE || state === STATE.STOPPING) return;
        teardownSocket();
        disconnected = true;
        set.phase = 'closing';
        toast(tr('本组已记录，识别服务未确认结束。'), 4000);
      }
      if (set.token !== token || state === STATE.IDLE || state === STATE.STOPPING) return;
      ended = true;
    }
    const next = set.plan;
    const finished = !!next && next.complete;                  // 整套训练都做完了
    const moved = !finished && !!next && next.at !== plan.at;  // 这个动作做完了，主页换到了下一个动作
    const named = plan.name ? '「' + plan.name + '」' : tr('这个动作');
    if (!last && (finished || moved)) {  // 主页认为这一轮该结束了（和预判的不一样）：补上，别让识别带着旧动作接着跑
      stopSending();
      stopPose();
      ended = true;
      sendCommand('end_training').catch(() => {});
    }
    if (finished) set.phase = 'finished';  // 完成动画期间不能再开始新的一组
    set.closingText = finished ? tr('这套训练全部完成。')
      : moved ? tr('{0}全部完成，接下来是「{1}」。选好动作后点「开始自动计数」。', named, next.name) : '';
    if (moved) exercise = null;  // 自定义名称不一定对应识别器，必须重新选择
    if (finished || moved) {
      setState(STATE.MIRROR_READY);
      if (moved) {el.status.dataset.sticky = '1';restorePreview()}  // 换动作的提示留到用户操作
    }
    later(350, () => {  // 步骤二：已完成组数加一，斜杠轻轻亮一下
      set.setsDone = plan.done + 1;
      rollNumber('sets', set.setsDone, true);
      labelCounter();
      el.slashes.forEach((slash) => track(animate(slash, { opacity: [0.35, 1] }, { duration: 0.45, ease: [0.22, 1, 0.36, 1] })));
    });
    if (finished) {
      highlight(el.setValue);
      later(EXIT_DELAY_MS, finishMirror);  // 最后一组不归零：停两秒，飞回正中央消散，再去主页看整套训练的总结
      return;
    }
    later(700, () => {  // 步骤三：本组次数滚回 0，目标不变
      if (moved && el.setRow) track(animate(el.setRow, { opacity: 0 }, { duration: 0.16, ease: [0.55, 0, 0.85, 0.35] }));
      if (set.phase !== 'closing') return;  // 中途断线或关掉了：数字留着
      set.reps = repCount - set.base;       // 动画期间已经数进下一组的次数
      rollNumber('reps', 0, true);
      labelCounter();
      if (set.reps > 0) later(300, () => {  // 让人看到归了零，再把这一下补上
        if (state === STATE.TRAINING && set.phase === 'counting') rollNumber('reps', set.reps, true);
      });
    });
    later(900, () => {  // 步骤四：换动作的话，目标和组数在这里换成下一个动作的，等用户开始；否则直接接着数
      if (set.phase !== 'closing') return;
      if (moved && el.setRow) track(animate(el.setRow, { opacity: [0, 1], y: [3, 0] }, { duration: 0.4, ease: [0.16, 1, 0.3, 1] }));
      set.phase = state === STATE.TRAINING || state === STATE.PAUSED ? 'counting' : 'idle';
      readWorkout();            // 目标和组数以主页为准：刚记完一组，别的标签页也可能改过
      renderCounter(false);
      syncButtons();
    });
  }

  /* ============================================================
     音效：用 Web Audio 现场合成，不需要音频文件
     ============================================================ */
  function ensureAudio() {
    if (audio) return;
    const Ctor = window.AudioContext || window.webkitAudioContext;
    if (!Ctor) return;
    try { audio = new Ctor(); } catch (err) { audio = null; }
  }

  function playSound() {
    if (!audio) return;
    if (audio.state === 'suspended') audio.resume().catch(() => {});
    const now = audio.currentTime;
    [[880, 0], [1320, 0.09]].forEach(([frequency, delay]) => {
      const osc = audio.createOscillator(), gain = audio.createGain();
      osc.type = 'sine';
      osc.frequency.value = frequency;
      gain.gain.setValueAtTime(0.0001, now + delay);
      gain.gain.exponentialRampToValueAtTime(0.2, now + delay + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + delay + 0.17);
      osc.connect(gain).connect(audio.destination);
      osc.start(now + delay);
      osc.stop(now + delay + 0.2);
    });
  }

  /* ============================================================
     骨架叠加层：坐标就是后端收到的那一帧里的像素坐标
     ============================================================ */
  const overlayCtx = el.overlay.getContext('2d');

  function drawOverlay() {
    rafId = requestAnimationFrame(drawOverlay);
    const pose = latestPose;
    if (!pose || !pose.image) return;
    if (el.overlay.width !== pose.image.w || el.overlay.height !== pose.image.h) {
      el.overlay.width = pose.image.w;
      el.overlay.height = pose.image.h;
      lastDrawnFrame = -1;
    }
    if (pose.frame_id === lastDrawnFrame) return;   // 没有新的姿态就不重画
    lastDrawnFrame = pose.frame_id;
    if(face && !face.paint(pose,performance.now()))return;
    const ctx = overlayCtx, points = pose.keypoints || [];
    const unit = el.overlay.width / 640;
    const visible = visiblePoint;
    ctx.clearRect(0, 0, el.overlay.width, el.overlay.height);
    ctx.lineCap = 'round';
    ctx.lineWidth = Math.max(2, 2.5 * unit);
    ctx.strokeStyle = GREEN;
    for (const [a, b] of BONES) {
      if (a>=5 && b>=5 && visible(points[a]) && visible(points[b])) {
        ctx.beginPath();
        ctx.moveTo(points[a][0], points[a][1]);
        ctx.lineTo(points[b][0], points[b][1]);
        ctx.stroke();
      }
    }
    points.forEach((point,i) => {
      if(face && i<5)return;
      if (!visible(point)) return;
      ctx.beginPath();
      ctx.arc(point[0], point[1], (visible(point) ? 3.5 : 2.5) * unit, 0, Math.PI * 2);
      ctx.fillStyle = visible(point) ? GREEN : RED;
      ctx.fill();
    });
    const frame = pose.frame;
    if (debugOn && frame && frame.shoulder_mid && frame.ex && frame.ey) {  // 人体局部坐标轴：肩中点出发
      const [sx, sy] = frame.shoulder_mid;
      ctx.strokeStyle = ORANGE;
      ctx.lineWidth = Math.max(2, 2 * unit);
      for (const [axis, length] of [[frame.ex, frame.shoulder_width * 0.6], [frame.ey, frame.trunk_length || frame.shoulder_width * 1.2]]) {
        if (!axis || !(length > 0)) continue;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(sx + axis[0] * length, sy + axis[1] * length);
        ctx.stroke();
      }
    }
  }

  /* ============================================================
     调试信息：每秒更新一次
     ============================================================ */
  function renderDebug() {
    if (state === STATE.IDLE) { el.debug.textContent = ''; return; }
    const now = performance.now();
    prunePerf(now);
    if (!debugOn) return;
    const perSecond = (stamps) => stamps.filter((t) => t > now - 1000).length;
    const m = latestMetrics;
    const ms = (value) => (value == null ? '--' : value);
    el.debug.textContent = [
      tr('摄像头 ') + perSecond(perf.cameraStamps) + tr(' fps   编码 ') + (perf.encoded ? (perf.encodeMs / perf.encoded).toFixed(1) : '--') + ' ms',
      tr('延迟 p50 ') + ms(percentile(perf.latencies, 0.5)) + ' ms   p95 ' + ms(percentile(perf.latencies, 0.95)) + tr(' ms   （抓帧 → 结果回到页面）'),
      tr('发送 ') + perSecond(perf.sentTimes) + tr(' fps   已发 ') + perf.encoded + tr('   重复画面跳过 ') + perf.repeats + tr('   前端跳过 ') + perf.skipped,
      tr('检测到 ') + (latestPose && latestPose.persons != null ? latestPose.persons : '--') + tr(' 人（含背景里的人物照片）'),
      tr('WS 缓存 ') + (ws ? Math.round(ws.bufferedAmount / 1024) : 0) + tr(' KB   帧 ') + frameId,
      m ? tr('后端 收 ') + m.received_fps + tr(' fps   处理 ') + m.processed_fps + tr(' fps   待处理 ') + m.pending_frames : tr('后端 等待指标…'),
      m ? tr('推理 p50 ') + ms(m.infer_ms.p50) + ' ms   p95 ' + ms(m.infer_ms.p95) + ' ms' : '',
      m ? tr('排队 p50 ') + ms(m.queue_wait_ms.p50) + ' ms   p95 ' + ms(m.queue_wait_ms.p95) + ' ms' : '',
      m ? tr('后端丢弃 ') + m.dropped_frames + tr('   拒绝 ') + m.rejected_frames + tr('   忽略 ') + m.ignored_frames : '',
    ].filter(Boolean).join('\n');
  }

  /* ============================================================
     动作流程
     ============================================================ */
  async function fetchHealth(timeoutMs = 2500) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(backendOrigin() + '/api/health', { cache: 'no-store', signal: controller.signal });
      return response.ok ? await response.json() : null;
    } catch (err) {
      return null;
    } finally {
      clearTimeout(timer);
    }
  }

  async function waitBackendReady(generation) {
    let health = await fetchHealth();
    if (!health) throw new UserError('offline');
    const deadline = performance.now() + 90000;
    while (!health.ready && !health.error && performance.now() < deadline) {  // 模型还在加载或预热：如实显示，等它
      if (stale(generation)) return null;  // 等待期间健身镜被关闭
      setStatus(health.state === 'MODEL_WARMING_UP' ? tr('本地 AI 模型预热中…') : tr('本地 AI 模型加载中…'));
      await sleep(500);
      health = (await fetchHealth()) || health;
    }
    if (stale(generation)) return null;
    if (health.error) throw new UserError('model_error', health.error);
    if (!health.ready) throw new UserError('model_timeout');
    return health;
  }

  async function openMirror() {
    if (state !== STATE.IDLE) return;
    const generation = ++openGeneration;
    resetSession();
    if (bridge) bridge.showView('mirror'); else el.view.hidden = false;
    showCounter();            // 计数器立刻出现：不等摄像头，也不等选动作（顺便读出有没有训练计划）
    setState(STATE.INITIALIZING);  // 先把按钮定下来，画面区域的高度才稳定
    fitBox();                 // 画面区域按最终的高度摆好，计数器才有地方出现
    appearCounter();
    setStatus(tr('正在连接本地 AI 服务…'));
    try {
      if (!await waitBackendReady(generation)) return;  // 1. 后端就绪了吗（等待期间被关闭就直接退出）
      setStatus(tr('等待摄像头授权…'));
      await openCamera(generation);                // 2. 摄像头
      setStatus(tr('正在连接识别服务…'));
      await connectSocket(generation);             // 3. WebSocket，等到后端说 server_ready
      if (stale(generation)) return;
      setState(STATE.MIRROR_READY);
      if(face)await sendCommand('lesson',{op:'preview'});
      if(stale(generation))return;
      startSending(face?'full':'probe');
      rafId = requestAnimationFrame(drawOverlay);
    } catch (err) {
      if (err instanceof Cancelled || stale(generation)) return;  // 健身镜已经关了：不提示、不碰界面
      const message = describeError(err);
      await releaseEverything();
      if (bridge) bridge.showView('home'); else el.view.hidden = true;
      setState(STATE.IDLE);
      toast(message, 5200);
    }
  }

  // 重新连接时，旧会话在后端有时还没清理完，会回 session_exists：稍等再试，最多 RECONNECT_ATTEMPTS 次
  async function connectWithRetry(generation) {
    for (let attempt = 1; ; attempt += 1) {
      try {
        return await connectSocket(generation);
      } catch (err) {
        const transient = err instanceof UserError && err.code === 'session_exists';
        if (!transient || attempt >= RECONNECT_ATTEMPTS || stale(generation)) throw err;
        await sleep(RECONNECT_BACKOFF_MS * attempt);
      }
    }
  }

  async function reconnect() {
    if (busy) return;
    const generation = ++openGeneration;
    setBusy(true);
    setStatus(tr('正在重新连接本地识别服务…'));
    try {
      if (!stream || stream.getTracks().every((track) => track.readyState !== 'live')) await openCamera(generation);
      if (stale(generation)) return;
      await connectWithRetry(generation);
      if (stale(generation)) return;
      disconnected = false;
      ended = false;
      setState(STATE.MIRROR_READY);
      if (exercise) await sendCommand('select_exercise', { exercise }).catch(() => {});
      if (stale(generation)) return;
      if(face)await sendCommand('lesson',{op:'preview'});
      if(stale(generation))return;
      startSending(face?'full':'probe');
    } catch (err) {
      if (err instanceof Cancelled || stale(generation)) return;  // 健身镜已经关了
      toast(describeError(err), 4200);
    } finally {
      setBusy(false);
    }
  }

  async function selectExercise(button) {
    if (state !== STATE.MIRROR_READY || disconnected || busy) return;
    const name = button.dataset.exercise;
    if (!name || name === exercise || lessonStage) return;
    animate(button,{scale:[.98,1]},{duration:.21,ease:settleEase});
    lessonHint='';
    if(name==='learned'){
      exercise=name;ended=false;delete el.status.dataset.sticky;
      syncButtons();renderStatus();progress();return
    }
    setBusy(true);
    try {
      const ack = await sendCommand('select_exercise', { exercise: name });
      if (ack.ok) {
        exercise = name;
        progress();
        ended = false;
        delete el.status.dataset.sticky;
        tipSource = '';
        renderStatus();
      } else {
        toast(tr(ack.message) || tr('选择动作没有成功，请重试'));
      }
    } catch (err) {
      toast(describeError(err));
    } finally {
      setBusy(false);
    }
  }

  async function startCounting() {
    if (state !== STATE.MIRROR_READY || busy) return;
    if (disconnected) { reconnect(); return; }
    if (!exercise) return;
    if(exercise==='learned'&&(!learned||lessonStage))return teach();
    setBusy(true);
    ensureAudio();                        // 声音要在用户点了按钮之后才能播放
    const token = set.token + 1;         // 这一组的事件凭证：后端确认之后才生效
    try {
      const ack = await sendCommand('start_counting', { exercise });  // 等后端确认了才开始发帧
      if (!ack.ok) { toast(tr(ack.message) || tr('没能开始计数，请重试')); return; }
      repCount = 0;
      set.base = 0;             // 新的一轮：后端从 0 数起，这一组也从 0 算
      ended = false;
      pendingSummary = null;
      delete el.status.dataset.sticky;
      tipSource = '';
      clearSetTimers();
      // 新的一组从现在算起。事件 id 整个健身镜会话都记着（后端给的是全局唯一的 id）：
      // 上一组的事件不管什么时候再到，都不会算进这一组
      set.token = token;
      set.phase = 'counting';
      set.reps = 0;
      rollNumber('reps', 0, true);  // 计数器不动：上一组的结果（或做到一半的数字）滚回 0
      renderCounter(false);         // 目标和组数换成这一组的
      setState(STATE.TRAINING);
      readWorkout();  // 首次开始时主页已建立本轮会话
      renderCounter(false);
      startSending('full');
    } catch (err) {
      toast(describeError(err));
    } finally {
      setBusy(false);
    }
  }

  async function pauseCounting() {
    if (state !== STATE.TRAINING || busy) return;
    setBusy(true);
    stopSending(); // 先截断训练帧，等后端确认切换后再发送预览帧
    try {
      const ack = await sendCommand('pause_counting', {live_preview: !!face});
      if (ack.ok) {
        setState(STATE.PAUSED);
        if (ack.live_preview) startSending('paused');
        else { stopPose(); face?.waiting?.(''); }
      }
      else { startSending('full'); toast(tr(ack.message) || tr('暂停没有成功')); }
    } catch (err) {
      teardownSocket();  // 超时或发送失败：不猜后端执行没执行，按连接中断处理
      enterDisconnected();
    } finally {
      setBusy(false);
    }
  }

  async function resumeCounting() {
    if (state !== STATE.PAUSED || busy) return;
    setBusy(true);
    const previousMode = sendMode;
    stopSending();
    try {
      const ack = await sendCommand('resume_counting');   // 后端确认恢复了才继续发帧
      if (ack.ok) { setState(STATE.TRAINING); startSending('full'); }
      else {
        if (previousMode === 'paused') startSending('paused');
        toast(tr(ack.message) || tr('继续没有成功'));
      }
    } catch (err) {
      teardownSocket();
      enterDisconnected();
    } finally {
      setBusy(false);
    }
  }

  async function endTraining() {
    if ((state !== STATE.TRAINING && state !== STATE.PAUSED) || busy) return;
    // 没有目标次数（比如主页的「只数组数」模式）：一组做没做完由用户说了算。
    // 计过次数就按「完成本组」处理，走和做满目标一样的流程；一次都没计到就只是结束这一轮
    if (set.plan && set.target == null && set.phase === 'counting' && set.reps > 0) return completeSet();
    setBusy(true);
    const previousMode = sendMode;
    stopSending();
    try {
      const ack = await sendCommand('end_training');
      if (!ack.ok) {
        if (previousMode !== 'none') startSending(previousMode);
        toast(tr(ack.message) || tr('结束没有成功'));
        return;
      }
      stopPose();             // 不再发帧：把上一帧的骨架清掉，不然看起来像卡住了
      ended = true;
      set.phase = 'idle';     // 这一组没做完，不记入训练记录；数字留在计数器上，重新开始时归零
      setState(STATE.MIRROR_READY);
      let summary = pendingSummary;
      for (let i = 0; i < 20 && !summary; i += 1) { await sleep(50); summary = pendingSummary; }  // 统计紧跟在确认后面到
      const count = summary ? summary.rep_count : ack.rep_count;
      el.status.dataset.sticky = '1';
      setStatus(count > 0
        ? tr('训练结束：本次完成 {0} 次{1}', count, exerciseName(ack.exercise || exercise))
        : tr('训练结束：本次没有计到有效的{0}', exerciseName(ack.exercise || exercise)));
      toast(tr('本次完成 {0} 次', count), 3200);
      await restorePreview();
    } catch (err) {
      teardownSocket();
      enterDisconnected();
    } finally {
      setBusy(false);
    }
  }

  // next：关掉之后回哪个视图。默认回主页；整套训练做完去看总结
  async function closeMirror(next = 'home') {
    if (state === STATE.IDLE || state === STATE.STOPPING) return;
    openGeneration += 1;  // 还在进行中的打开 / 重连流程作废
    const returning=next==='home'&&state!==STATE.INITIALIZING?returnFlight(520):null;
    setState(STATE.STOPPING);
    stopSending();
    // Stop camera capture immediately, even while the counter flies back.
    if(face && stream){releaseStream(stream);stream=null}
    try {
      if (ws && ws.readyState === WebSocket.OPEN) await sendCommand('close_mirror', {}, 1000);
    } catch (err) { /* 后端已经不在了也没关系，本地的资源照样释放 */ }
    if(returning)await returning;
    await releaseEverything();
    if (bridge) bridge.showView(next); else el.view.hidden = true;
    setState(STATE.IDLE);
  }

  function releaseEverything() {
    stopSending();
    cancelAnimationFrame(rafId);
    teardownSocket();
    if (stream) {
      releaseStream(stream);
      stream = null;
    }
    el.video.srcObject = null;
    if (el.placeholder) el.placeholder.hidden = false;
    overlayCtx.clearRect(0, 0, el.overlay.width, el.overlay.height);
    captureCanvas.width = captureCanvas.height = 0;
    resetSession();
    hideCounter();
    setStatus('');
    latestPose = latestMetrics = null;
    lastDrawnFrame = -1;
    el.debug.textContent = '';
    if (audio && audio.close) { audio.close().catch(() => {}); audio = null; }
  }

  function resetSession() {
    clearLesson();learned=false;face?.clear();progress();
    exercise = null;
    repCount = 0;
    seenEvents = new Set();
    pendingSummary = null;
    ended = false;
    disconnected = false;
    debugOn = false;
    tipSource = '';
    delete el.status.dataset.sticky;
    clearSetTimers();
    set.token += 1;
    set.phase = 'idle';
    set.reps = set.base = 0;
    set.target = set.plan = null;
    set.setsDone = 0;
    set.setsTotal = null;
    Object.assign(perf, { encodeMs: 0, encoded: 0, encodeFailed: 0, skipped: 0, repeats: 0, bytes: 0, serverErrors: 0 });
    perf.cameraStamps = [];
    perf.sentTimes = [];
    perf.latencies = [];
    cameraOpenedAt = 0;
    slowCameraWarned = false;
  }

  /* ============================================================
     事件绑定
     ============================================================ */
  $('teachAgain')?.addEventListener('click',()=>teach());
  $('teachRelock')?.addEventListener('click',()=>teach(true));
  el.open.addEventListener('click', openMirror);
  el.close.addEventListener('click', () => closeMirror('home'));
  el.primary.addEventListener('click', () => {
    if (state === STATE.TRAINING) pauseCounting();
    else if (state === STATE.PAUSED) resumeCounting();
    else if (state === STATE.MIRROR_READY) startCounting();
  });
  el.end.addEventListener('click', endTraining);
  el.exercises.forEach((button) => button.addEventListener('click', () => selectExercise(button)));
  if (el.debugToggle) el.debugToggle.addEventListener('click', () => { debugOn = !debugOn; if (!debugOn) el.debug.textContent = ''; else renderDebug(); });
  window.addEventListener('resize', fitBox);
  if(window.ResizeObserver&&el.box.parentElement){
    const resize=new ResizeObserver(()=>{if(!el.view.hidden)fitBox()});
    resize.observe(el.box.parentElement);
  }
  window.addEventListener('pagehide', () => {   // 关掉页面：不让摄像头和连接留着
    clearLesson();face?.clear();
    openGeneration += 1;
    if (state === STATE.IDLE) return;
    stopSending();
    teardownSocket();
    if (stream) stream.getTracks().forEach((track) => track.stop());
  });
  setInterval(renderDebug, 1000);
  setInterval(() => { watchdog(); checkCameraSpeed(); }, 1000);
  if (bridge && bridge.onWorkoutChange) bridge.onWorkoutChange(syncWorkout);  // 主页的训练进度变了就同步过来

  // 给自动化测试用的只读入口
  window.__mirrorDebug = () => ({
    state, exercise, repCount, frameId, sendMode, disconnected, ended,
    counter: {
      hidden: el.count.hidden, landed, phase: set.phase, token: set.token, base: set.base,
      reps: set.reps, target: set.target, setsDone: set.setsDone, setsTotal: set.setsTotal,
      targetText: el.countTarget.textContent, setsText: set.setsDone + ' / ' + (set.setsTotal == null ? '—' : set.setsTotal),
      label: el.count.getAttribute('aria-label'), endLabel: el.end.textContent,
      style: { transform: el.countInner.style.transform, opacity: el.countInner.style.opacity, willChange: el.countInner.style.willChange },
    },
    socket: ws ? ws.readyState : null,
    buffered: ws ? ws.bufferedAmount : 0,
    tracks: stream ? stream.getTracks().map((track) => track.readyState) : [],
    srcObject: el.video.srcObject !== null,
    video: [el.video.videoWidth, el.video.videoHeight],
    perf: { encoded: perf.encoded, skipped: perf.skipped, repeats: perf.repeats, encodeFailed: perf.encodeFailed, serverErrors: perf.serverErrors },
    latency: { p50: percentile(perf.latencies, 0.5), p95: percentile(perf.latencies, 0.95) },
    persons: latestPose && latestPose.persons != null ? latestPose.persons : null,
    pose: latestPose ? { frame: latestPose.frame_id, valid: latestPose.valid_pose, reason: latestPose.reason } : null,
    metrics: latestMetrics, status: el.status.textContent, primary: el.primary.textContent,
  });
})();
