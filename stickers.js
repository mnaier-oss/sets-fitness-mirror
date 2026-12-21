// Local, opaque stickers. The captured JPEG never contains the overlay.
(() => {
 const by = id=>document.getElementById(id);
 const list=by("faceList"), open=by("faceButton"), picker=by("faceFile");
 const toggle=by('faceEnabled');
 const dialog=by('faceDialog');
 let enabled=true;
 function setMask(on){
   enabled=on;
   toggle.checked=on;
   by("faceOptions").hidden=!on;
   by("facePrivacy").textContent=on?"贴纸只跟随当前识别的人，旁人可能入镜。":"当前直接显示相机原画。";
   open.title=on?"遮脸已开启，点击设置":"遮脸已关闭，点击设置";
   window.SetsFace.clear();
   by("mirrorVideoBox").classList.toggle("unmasked",!on);
 }
 toggle.onchange=()=>setMask(toggle.checked);
 dialog.onclick=e=>{if(e.target!==dialog)return;
   const r=dialog.getBoundingClientRect();
   if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close();
 };
 const shapes=[
  ["蜜桃猫","#ffbd97","#ff8867","cat"],["奶油兔","#fff5e8","#ff9fb4","bunny"],
  ["小青蛙","#bcea74","#79ba56","frog"],["星际熊","#bdb3ff","#8e7dee","bear"],
  ["像素仔","#80e4f0","#4ca8d7","pixel"]
 ];
 const ink="#222333";
 function portrait([name,body,trim,type]){
  const c=document.createElement("canvas");c.width=c.height=256;
  const g=c.getContext("2d");
  function oval(x,y,w,h,col,b=0){
   g.beginPath();g.ellipse(x,y,w,h,0,0,Math.PI*2);g.fillStyle=col;g.fill();
   if(b){g.strokeStyle=ink;g.lineWidth=b;g.stroke()}
  }
  const rect=(x,y,w,h,col)=>{g.fillStyle=col;g.fillRect(x,y,w,h)};
  if(type==="pixel"){
   for(const [inset,col] of [[0,ink],[8,body]]){
    rect(8+inset,54+inset,240-inset*2,150-inset*2,col);
    rect(30+inset,28+inset,196-inset*2,202-inset*2,col);
   }
   rect(38,196,180,26,trim);rect(46,48,68,10,"white");
   for(const x of [66,162]){rect(x,96,28,44,ink);rect(x+6,98,10,14,"white");rect(x-12,146,42,14,"#ff90a0")}
   rect(102,154,52,10,ink);rect(112,164,32,10,ink);
   return c;
  }
  for(const s of [-1,1]){
   const x=128+s*72;
   if(type==="cat"){
    g.beginPath();g.moveTo(x+s*28,123);g.lineTo(x+s*9,17);g.lineTo(x-s*54,75);g.closePath();
    g.lineJoin="round";g.lineWidth=10;g.strokeStyle=ink;g.stroke();g.fillStyle=body;g.fill();oval(x,61,12,19,trim)
   }else if(type==="bunny"){
    oval(x-s*24,59,30,54,body,8);oval(x-s*24,54,13,37,trim)
   }else{
    oval(x,66,43,43,body,8);oval(x,68,26,26,trim)
   }
  }
  oval(128,140,113,103,body,8);
  for(const s of [-1,1]){
   const x=128+s*47,y=type==="frog"?92:132;
   if(type==="frog")oval(x,y,34,35,"#fffef5");
   oval(x,y,13,18,ink);oval(x-3,y-6,4.5,5,"white");
   oval(128+68*s,161,19,11,"#ff8096");
   if(type==="cat") for(let i=0;i<2;i++)rect(128+87*s-11,141+i*16,22,5,ink)
  }
  if(type==="bear")oval(128,168,40,31,"#fff4db");
  g.strokeStyle=ink;g.lineWidth=7;g.lineCap="round";g.beginPath();
  if(type==="frog"){g.moveTo(84,151);g.quadraticCurveTo(128,203,172,151)}
  else{g.moveTo(99,166);g.quadraticCurveTo(117,183,128,160);g.quadraticCurveTo(139,183,157,166)}
  g.stroke();
  if(type!=="frog")oval(128,155,10,7,ink);
  if(type==="bear"){g.fillStyle="#fff292";g.font="bold 48px sans-serif";g.fillText("★",107,96)}
  return c;
 }
 const art=shapes.map(portrait);
 let chosen=0;
 const custom=document.createElement("canvas");custom.width=custom.height=256;
 function select(i){
  chosen=i;
  for(const b of list.querySelectorAll("[data-idx]"))b.setAttribute("aria-pressed",String(+b.dataset.idx===i));
  if(by("faceDialog").open){by("faceDialog").close();open.focus()}
 }
 function item(i,name){
  const b=document.createElement("button");b.type="button";b.dataset.idx=i;
  b.title=name;b.setAttribute("aria-label",name);b.append(art[i]);b.onclick=()=>select(i);list.append(b)
 }
 shapes.forEach(([name],i)=>item(i,name));
 open.onclick=()=>{toggle.checked=enabled;dialog.showModal()};
 by("faceClose").onclick=()=>by("faceDialog").close();
 by("faceAdd").onclick=()=>picker.click();
 picker.onchange=async()=>{
  const file=picker.files[0];picker.value="";if(!file)return;
  by("faceError").textContent="";
  try{
   if(!["image/png","image/jpeg","image/webp"].includes(file.type)||file.size>8*1024*1024)throw Error();
   const img=await createImageBitmap(file);
   const ctx=custom.getContext("2d"), d=Math.min(img.width,img.height);
   ctx.clearRect(0,0,256,256);ctx.save();ctx.beginPath();ctx.arc(128,128,122,0,Math.PI*2);ctx.clip();
   ctx.fillStyle="#24232e";ctx.fillRect(0,0,256,256);
   ctx.drawImage(img,(img.width-d)/2,(img.height-d)/2,d,d,0,0,256,256);ctx.restore();img.close();
   if(art.length===5){art.push(custom);item(5,"我的图片")}select(5)
  }catch{by("faceError").textContent="请选择 8 MB 以内的 PNG、JPG 或 WebP 图片。"}
 };
 select(0);
// Store the exact camera frame until the matching pose arrives. Never put a
// live, unmasked <video> behind a delayed skeleton.
const frames = new Map();
const picture = by("mirrorPicture");
const photo = picture.getContext("2d");
const note = by("pictureNote");
const ok = p => p && Number.isFinite(p[0]) && Number.isFinite(p[1]) && p[2]>=.5;
const dist = (a,b) => Math.hypot(a[0]-b[0], a[1]-b[1]);
let lastGood = null;
function locate(p) {
  const shoulders = ok(p[5]) && ok(p[6]) ? dist(p[5],p[6]) : 0;
  const eyeGap = ok(p[1]) && ok(p[2]) ? dist(p[1],p[2]) : 0;
  const earGap = ok(p[3]) && ok(p[4]) ? dist(p[3],p[4]) : 0;
  if (!ok(p[0]) && !eyeGap) return null;
  // Use paired landmarks for scale so one displaced ear cannot inflate a sticker.
  const sizes = [shoulders*.266,eyeGap*1.31,earGap*.56].filter(v=>v>=10).sort((a,b)=>a-b);
  if (!sizes.length) return null;
  const r = sizes[Math.floor(sizes.length/2)] * .92;
  const [x,y] = ok(p[0]) ? p[0] : [(p[1][0]+p[2][0])/2,(p[1][1]+p[2][1])/2+.32*r];
  return {x,y,r};
}
function message(text){
  if(note.textContent!==text)note.textContent=text;
  note.hidden=!text;
}
window.SetsFace = {
  store(id,src){
    if(!enabled)return;
    // Recycle a bounded pool instead of allocating a new bitmap every frame.
    let c;
    if(frames.size>=16){
      const key=frames.keys().next().value;
      c=frames.get(key);frames.delete(key);
    } else c=document.createElement("canvas");
    if(c.width!==src.width||c.height!==src.height){c.width=src.width;c.height=src.height}
    c.getContext("2d").drawImage(src,0,0);frames.set(id,c);
  },
  clear(){
    frames.clear();lastGood=null;
    photo.clearRect(0,0,picture.width,picture.height);
    picture.classList.add("waiting");message("");
  },
  waiting(text){
    if(!enabled)return;
    picture.classList.add("waiting");message(text);
  },
  paint(pose,now){
    if(!enabled)return true;
    const src=frames.get(pose.frame_id);
    // The backend has already chosen one subject. Bystanders do not gate the preview.
    const target=src && locate(pose.keypoints||[]);
    if(!target){
      // Short gaps hold the protected image and its corresponding skeleton.
      // Extended loss reveals the live, blurred video, never a blank canvas.
      if(lastGood!==null && now-lastGood<260)return false;
      picture.classList.add("waiting");
      message(!src?"正在同步画面":"请让面部入镜");
      return true;
    }
    const {x,y,r}=target;
    if(picture.width!==src.width||picture.height!==src.height){
      picture.width=src.width;picture.height=src.height;
    }
    photo.drawImage(src,0,0);
    photo.save();
    photo.translate(x,y);
    // Counter-mirror artwork, including any lettering on an imported image.
    photo.scale(-1,1);
    photo.fillStyle="#262629";
    photo.beginPath();photo.ellipse(0,0,r*.94,r*1.02,0,0,Math.PI*2);photo.fill();
    photo.drawImage(art[chosen],-1.23*r,-1.32*r,2.46*r,2.46*r);
    photo.restore();
    lastGood=now;picture.classList.remove("waiting");message("");
    return true;
  }
};
setMask(true);
})();
