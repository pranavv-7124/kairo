const fs=require('fs');const s=fs.readFileSync(process.argv[2],'utf8');
const grab=(a,b)=>{const i=s.indexOf(a);return s.slice(i,s.indexOf(b,i))};
const code=`const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y),lerp=(a,b,t)=>a+(b-a)*t;`+grab('function classify(p','function feed(').replace(/let gap[^\n]*$/,'')+grab('const FX=[-.33','class Fake')+';return{classify,joints}';
const {classify,joints}=new Function(code)();
const P=['fist','open','point','peace','horns','shaka','pinch'];const g=()=>{let u=0;for(let i=0;i<6;i++)u+=Math.random();return(u-3)/.707};
const view=(p,yaw,pitch,roll,n)=>p.map((q,i)=>{const fl=[6,7,8,10,11,12,14,15,16,18,19,20].includes(i);let x=q.x*Math.cos(yaw),y=q.y*Math.cos(pitch);const X=x*Math.cos(roll)-y*Math.sin(roll),Y=x*Math.sin(roll)+y*Math.cos(roll);return{x:100*(X+g()*n),y:100*(Y+g()*n)}});
const d=Math.PI/180;for(const[name,a]of Object.entries({straight:[0,0,0,.02],shaky:[0,0,0,.06],'rolled 60':[0,0,60,.03],'turned 45':[45,0,0,.03],'turned 60':[60,0,0,.03],'tilted 50':[0,50,0,.03],'tilted 62':[0,62,0,.03]}))console.log(name.padEnd(11),P.map(k=>{let ok=0;const w={};for(let i=0;i<400;i++){const r=classify(view(joints(k),a[0]*d,a[1]*d,a[2]*d,a[3]));r===k?ok++:w[r||'none']=(w[r||'none']||0)+1}const t=Object.entries(w).sort((a,b)=>b[1]-a[1])[0];return k+' '+Math.round(ok/4)+'%'+(ok<360?'→'+t[0]:'')}).join('  '));
