import {spawn} from 'node:child_process';
import {mkdtemp, rm, writeFile} from 'node:fs/promises';
import {once} from 'node:events';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const out=resolve('runs/ppo-bots-20261128/representative-games');
const profile=await mkdtemp(join(tmpdir(),'brawl-film-'));
const chrome=spawn(process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',['--headless=new','--disable-gpu','--disable-background-networking','--disable-sync','--no-first-run','--remote-debugging-pipe','--user-data-dir='+profile,'about:blank'],{stdio:['ignore','ignore','ignore','pipe','pipe']});
let id=0,buf='',pending=new Map();
chrome.stdio[4].on('data',d=>{buf+=d.toString();let k;while((k=buf.indexOf('\0'))>=0){
 const raw=buf.slice(0,k);buf=buf.slice(k+1);if(!raw)continue;const m=JSON.parse(raw);
 const p=pending.get(m.id);if(p){pending.delete(m.id);m.error?p[1](Error(JSON.stringify(m.error))):p[0](m.result)}
}});
function send(method,params={},sessionId){return new Promise((yes,no)=>{const i=++id;pending.set(i,[yes,no]);chrome.stdio[3].write(JSON.stringify({id:i,method,params,sessionId})+'\0')})}
try {
 const {targetId}=await send('Target.createTarget',{url:pathToFileURL(join(out,'games.html')).href});
 const {sessionId}=await send('Target.attachToTarget',{targetId,flatten:true});
 async function js(expression){const d=await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true},sessionId);if(d.exceptionDetails)throw Error(d.exceptionDetails.exception?.description||JSON.stringify(d.exceptionDetails));return d.result.value}
 for(let i=0; i<100;i++){if(await js("typeof window.replayReady!=='undefined'"))break;await new Promise(r=>setTimeout(r,50))}
 await js('window.replayReady.then(()=>true)');
 const info=await js(`(() => {
 const checks = [];
 for(const i of [0,1]){
  $('fixture').value=i;$('fixture').dispatchEvent(new Event('change'));
  for(const step of D.checkpoints) {
   $('left').value=step;$('left').dispatchEvent(new Event('change'));
   $('seek').value=33;$('seek').dispatchEvent(new Event('input'));
   if(+$('seek').value!==33)throw Error('seek failed');
   for(const a of ['first','last','contact','start']){$('anchor').value=a;$('anchor').dispatchEvent(new Event('change'))}
   const g=D.stages[i].games[step]; if(g.data.length!==g.ticks*g.stride)throw Error('wrong tick count');
   checks.push([i,step,g.ticks]);
  }
 }
 $('play').click();if(!playing)throw Error('play failed');$('play').click();if(playing)throw Error('pause failed');
 return checks;
 })()`);console.log(JSON.stringify(info));
 await js(`window.film = (()=>{
  const canv=document.createElement('canvas'), p=document.createElement('canvas');p.width=640;p.height=344;
  const pc=p.getContext('2d'); const fps=125/4;
  function start(w,h,title,sub){if(canv.width!==w||canv.height!==h){canv.width=w;canv.height=h}
   const c=canv.getContext('2d');c.fillStyle='#091c25';c.fillRect(0,0,w,h);
   text(c,title,18,32,ink,25,690);text(c,sub,w-18,30,muted,17,500,'right');return c;
  }
  function panel(c,s,step,t,x,y){text(c,label(step),x+14,y+21,ink,17,680);
    paint(pc,s,s.games[step],t);c.drawImage(p,x,y+30);
  }
  function shortFrame(i){
   const panels=[...D.checkpoints.slice(1),D.checkpoints.at(-1)];
   const section=Math.floor(i/250),f=i%250,fixture=Math.floor(section/panels.length),slot=section%panels.length;
   const stage=D.stages[fixture], step=panels[slot],end=slot===panels.length-1;
   const title=stage.names.join(' vs. ')+' · Hard';
   const c=start(1288,430,title,end?'Final knockout':'First damage');
   for(const [index,j] of [0,step].entries()){
    const g=stage.games[j],a=end?g.kos.at(-1).tick:g.contact;
    const t=a-(end?440:125)+2*f;panel(c,stage,j,t,index*648,47)
   }
   return canv;
  }
  function fullFrame(fixture,i){
   const stage=D.stages[fixture],t=i*4;
   const cols=Math.max(3,Math.ceil(D.checkpoints.length/2));
   const c=start(cols*648-8,810,stage.names.join(' vs. ')+' · Hard',stage.stage+'  ·  Match time '+clock(t*16));
   for(const [j,step] of D.checkpoints.entries())panel(c,stage,step,t,(j%cols)*648,44+Math.floor(j/cols)*375);
   if(D.checkpoints.length<6){const x=1312,y=454;
    text(c,'Recording key',x,y,ink,22,650);text(c,stage.names[0]+' · Policy',x,y+48,gold,20,650);
    text(c,stage.names[1]+' · Hard bot',x,y+83,blue,20,650);
    text(c,'A ring marks damage received.',x,y+139,muted,17);
    text(c,'Each panel follows the same match clock.',x,y+173,muted,17);
   }
   return canv;
  }
  return (kind,first,count,fmt='image/jpeg')=>Array.from({length:count},(_,k)=>(kind==='short'?shortFrame(first+k):fullFrame(Number(kind),first+k)).toDataURL(fmt,.84).split(',')[1]);
 })()`);
 const task=process.argv[2]||'all';
 for(const [kind,file] of [['short','hard-exchanges.mp4'],['0','kor-cross-full.mp4'],['1','thea-onyx-full.mp4']]){
  if(task!=='all'&&kind!==task)continue;
  const count=kind==='short'?info.length*250:Math.ceil(Math.max(...info.filter(r=>r[0]===Number(kind)).map(r=>r[2]))/4);
  const fr=kind==='short'?'125/4':'125/8';
  const ff=spawn('ffmpeg',['-v','error','-y','-f','image2pipe','-vcodec','mjpeg','-framerate',fr,'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-threads','4','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',join(out,file)],{stdio:['pipe','ignore','inherit']});
  const close=once(ff,'close');
  for(let n=0;n<count;n+=12){
   const images=await js('film('+JSON.stringify(kind)+','+n+','+Math.min(12,count-n)+')');
   for(const data of images)if(!ff.stdin.write(Buffer.from(data,'base64')))await once(ff.stdin,'drain');
   if(n===0){const [sample]=await js('film('+JSON.stringify(kind)+',64,1,"image/png")');await writeFile(join(out,file.replace('.mp4','.png')),Buffer.from(sample,'base64'))}
  }
  ff.stdin.end();const [code]=await close;if(code)throw Error('ffmpeg '+code);console.log(file,count);
 }
} finally {chrome.kill();await once(chrome,'close');await rm(profile,{recursive:true,force:true,maxRetries:5,retryDelay:100})}
