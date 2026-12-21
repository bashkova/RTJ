// RTJ · diagnostic checks 7a, 7b, 7c. Node.js, no packages. Run from extracted RTJ_radial.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
const root=process.argv[2]||'.',dst=process.argv[3]||'results_7abc';
const sha=['','e879c09958e81767aab21c44bb45da545c93d0f27ec1e8be17577ef1b6c78eba','8143b4426e5515ec5debaac8c43b3f3805554300abfbcd0c1d15c7033d7ddcc6','0dd168d128f6232d3d1b04e6edb68dee7adf3a628f59250f5c8086d17a9f2926'];
function read(path,expected){
 let b=readFileSync(join(root,path));
 if(createHash('sha256').update(b).digest('hex')!==expected)throw Error('Different input: '+path);
 return b
}
function csv(name,rows){
 const keys=Object.keys(rows[0]);
 writeFileSync(join(dst,name+'.csv'),keys.join(',')+'\n'+rows.map(row=>keys.map(k=>(typeof row[k]==='number'&&!Number.isFinite(row[k]))?'':(row[k]??'')).join(',')).join('\n')+'\n',{flag:'wx'})
}
function json(name,data){writeFileSync(join(dst,name+'.json'),JSON.stringify(data,null,2),{flag:'wx'})}


function inflate(src,size=8000000){
 let out=new Uint8Array(size),k=0,t=0;
 function bits(n){let a=t>>3,b=t&7;t+=n;return (src[a]|src[a+1]<<8|src[a+2]<<16)>>>b & ((1<<n)-1)}
 function huff(L){let m=Math.max(...L),a=new Int32Array(1<<m),code=0;for(let i=1;i<=m;i++,code*=2)for(let j=0;j<L.length;j++)if(L[j]===i){let c=code++,v=0;for(let l=0;l<i;l++,c>>=1)v=(v<<1)|(c&1);for(;v<a.length;v+=1<<i)a[v]=j<<5|i}return ()=>{let b=a[bits(m)];if(!b)throw Error('deflate symbol '+t);t+=(b&31)-m;return b>>5}}
 let last=0;
 while(!last){last=bits(1);let type=bits(2),sym,dist;if(type==0){t=t+7&~7;let n=bits(16);bits(16);out.set(src.subarray(t/8,t/8+n),k);k+=n;t+=8*n;continue}
 if(type==1){sym=huff(Array.from({length:288},(_,i)=>i<144?8:i<256?9:i<280?7:8));dist=huff(Array(32).fill(5))}
 else if(type===2){let lit=bits(5)+257,d=bits(5)+1,n=bits(4)+4,cc=Array(19).fill(0),pr=[16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15];for(let j=0;j<n;j++)cc[pr[j]]=bits(3);let get=huff(cc),seq=[];while(seq.length<lit+d){let s=get();if(s<16)seq.push(s);else seq.push(...Array(s===16?bits(2)+3:s===17?bits(3)+3:bits(7)+11).fill(s===16?seq.at(-1):0))}sym=huff(seq.slice(0,lit));dist=huff(seq.slice(lit))}
 else throw Error('type');
 for(;;){let x=sym();if(x<256)out[k++]=x;else if(x===256)break;else{let l=x-257,p=(l>>2)-1,len=l<8?l+3:l===28?258:((4+(l&3))<<p)+3+bits(p);let z=dist(),s=(z>>1)-1,step=z<4?z+1:((2+(z&1))<<s)+1+bits(s);if(step>k)throw Error('invalid backref');while(len--){out[k]=out[k-step];k++}}if(k>size||t>8*src.length)throw Error('bad length '+k)}}
return out.subarray(0,k)}
function crc32(p){let c=-1;const a=Uint32Array.from({length:256},(_,j)=>{for(let k=0;k<8;k++)j=(j>>>1)^((j&1)?0xedb88320:0);return j});for(let x of p)c=c>>>8^a[(c^x)&255];return (~c)>>>0}
function unzip(bin){
 const u=new DataView(bin.buffer,bin.byteOffset,bin.length),w=i=>u.getUint16(i,true),d=i=>u.getUint32(i,true);let e=bin.length-22;while(e>=0&&d(e)!==0x06054b50)e--;if(e<0)throw Error('zip missing');const data={};
 for(let i=0,t=d(e+16);i<w(e+10);i++){
 if(d(t)!==0x02014b50)throw Error('directory');let name=String.fromCharCode(...bin.subarray(t+46,t+46+w(t+28))),offset=d(t+42),start=offset+30+w(offset+26)+w(offset+28);
 let b=t;data[name]=()=>{let z=bin.subarray(start,start+d(b+20)),raw=w(b+10)===8?inflate(z,d(b+24)):z;if(raw.length!==d(b+24)||crc32(raw)!==d(b+16))throw Error('CRC '+name);return raw};t+=46+w(t+28)+w(t+30)+w(t+32)
 }return data}
function unpack(bin,s,m){
 const z=unzip(bin),name=Object.keys(z).find(k=>k.includes('/data_N='+m+'_'));let bytes=z[name](),v=new DataView(bytes.buffer,bytes.byteOffset,bytes.length),p=2,j=0;
 while(p<bytes.length&&bytes[p]===149){let n=v.getUint32(p+1,true);bytes.copyWithin(j,p+9,p+9+n);p+=n+9;j+=n}
 if(p!==bytes.length)throw Error('bad pickle frame '+p+' '+bytes.length);
 // Read only the repeated numpy int32 / float64 and tuple-of-doubles record. No execution of pickle objects.

 let stack=[],memo=[],marker={},raw=[],ids=new Set(),top=()=>stack[stack.length-1],pop=()=>stack.pop(),push=x=>stack.push(x),mark=()=>{let a=stack.lastIndexOf(marker);if(a<0)throw Error('mark');let l=stack.splice(a);return l.slice(1)};
 for(let i=0;i<j;){let op=bytes[i++];switch(op){
 case 93:push([]);break; case 148:memo.push(top());break;case 40:push(marker);break;
 case 140:{let n=bytes[i++];push(String.fromCharCode(...bytes.slice(i,i+n)));i+=n;break}
 case 147:{let name=pop();pop();push(name);break}
 case 137:case 136:case 78:push(null);break;
 case 133:case 134:case 135:push(stack.splice(-(op-132)));break;
 case 82:{let args=pop(),key=pop();if(key==='dtype')push(args[0]);else if(key==='scalar')push(args[1]);else throw Error('scalar '+key);break}
 case 75:push(bytes[i++]);break;case 74:push(v.getInt32(i,true));i+=4;break;
 case 116:push(mark());break;case 98:pop();break;
 case 67:{let n=bytes[i++];if(n!==4&&n!==8)throw Error('scalar size');push(n===4?v.getInt32(i,true):v.getFloat64(i,true));i+=n;break}
 case 104:push(memo[bytes[i++]]);break;case 106:push(memo[v.getUint32(i,true)]);i+=4;break;
 case 71:push(v.getFloat64(i));i+=8;break;
 case 101:{let x=mark();top().push(...x);break} case 97:{let item=pop();top().push(item);break}
 case 46:break;default:throw Error('unsupported data record '+op+' at '+(i-1))}}
 for(let frame of top()){if(frame.length!==m)throw Error('bad frame length');for(let [id,angle,[x,y]] of frame){ids.add(id);raw.push(id,angle,x,y)}} let arr=[...ids].sort((a,b)=>a-b),T=raw.length/4/m;if(arr.length!==m||!Number.isInteger(T)||T<2800||T>3100)throw Error('ID or length '+arr.length+' '+T+' '+m);
 let X=new Float64Array(m*T*3).fill(NaN);
 for(let i=0;i<raw.length;i+=4){let idx=3*(Math.floor(i/(4*m))*m+arr.indexOf(raw[i]));if(Number.isFinite(X[idx]))throw Error('duplicate');X[idx]=raw[i+2];X[idx+1]=raw[i+3];X[idx+2]=raw[i+1]*Math.PI/180}
 if(X.some(x=>!isFinite(x)))throw Error('NaN');return {s,n:m,T,ids:arr,X}}

const D=4.87,H=.20,L=10,ARENA=20,RC=1.10*D,RS=1.50*D,EDGE=ARENA-.75*D,LAW=[0,3.265606666631372,3.17259453721401,3.0328170520380633],CAL=[null,[-.17151411722706097,-.47064343065778674,9.605994119030349],[-.23889362538622266,-.5170341561086117,9.448326628485535],[-.17615330901079107,-.2620350105270455,9.407601496057465]];
const norm=(x,y)=>Math.sqrt(x*x+y*y),sum=a=>a.reduce((x,y)=>x+y,0),mean=a=>sum(a)/a.length,sd=a=>Math.sqrt(mean(a.map(x=>(x-mean(a))**2))),range=n=>Array.from({length:n},(_,i)=>i),by=a=>a.slice().sort((x,y)=>x-y),quant=(a,q)=>{let x=(a.length-1)*q,i=Math.floor(x);return a[i]+(x-i)*(a[i+1]===undefined?0:a[i+1]-a[i])};
function track(raw,scale=1,cx=0,cy=0,step=.5){
 const {s,n,T,ids,X}=raw,[mx,my,f]=CAL[s],M=n*T,x=new Float64Array(M),y=new Float64Array(M),p=new Float64Array(M),ok=new Uint8Array(M),clean=new Uint8Array(M),valid=new Uint8Array(T).fill(1),sign=new Int8Array(n),nn=new Float64Array(M).fill(1e3),rad=new Float64Array(M),jump=new Float64Array(M);
 for(let i=0;i<n;i++){let loss=-1,phase=0,spin=0;
 for(let t=0,k=i;t<T;t++,k+=n){
 x[k]=(X[3*k]-mx)*f*.1*scale-cx;y[k]=(X[3*k+1]-my)*f*.1*scale-cy;
 if(t){let d=X[3*k+2]-X[3*(k-n)+2];phase-=Math.round(d/(2*Math.PI))*2*Math.PI;jump[k]=norm(x[k]-x[k-n],y[k]-y[k-n])}
 p[k]=X[3*k+2]+phase;rad[k]=norm(x[k],y[k]);ok[k]=+(rad[k]<=18&&jump[k]<=step);
 if(!ok[k]){valid[t]=0;loss=t}
 if(t>=21)clean[k-11*n]=+(loss<t-21);
 if(t&&ok[k]&&ok[k-n])spin+=p[k]-p[k-n];
 for(let j=k-i;j<k;j++){let d=norm(x[k]-x[j],y[k]-y[j]);if(d<nn[k])nn[k]=d;if(d<nn[j])nn[j]=d}
 }sign[i]=Math.sign(spin)}
 return {s,n,T,ids,x,y,p,ok,valid,clean,sign,nn,rad,jump}
}
function rowsOf(tr,i,end=tr.T-1,free=true,first=110){
 let {n,x,y,p,clean,valid,nn,rad,sign}=tr,z=[],s=sign[i];for(let t=first;t+11<=end;t++){
 let k=t*n+i;if(!clean[k]||free&&(!valid[t]||nn[k]<2*D||rad[k]>EDGE))continue;
 let vx=(x[k]-x[k-10*n])*5,vy=(y[k]-y[k-10*n])*5,fx=(x[k+11*n]-x[k+n])*5,fy=(y[k+11*n]-y[k+n])*5;
 let c=Math.cos(p[k]),d=Math.sin(p[k]);z.push([vx*c+vy*d,s*(vy*c-vx*d),fx*c+fy*d,s*(fy*c-fx*d),t])
 }return z}
function fitOwn(z){
 if(z.length<4)return null;let [a,b,c,d]=range(4).map(j=>mean(z.map(q=>q[j])));let den=0,num=0;
 for(let [vx,vy,fx,fy] of z){den+=(vx-a)**2+(vy-b)**2;num+=(vx-a)*(fx-c)+(vy-b)*(fy-d)}
 if(den<1e-10)return null;let rho=num/den;if(Math.abs(rho)>=1)return null;let h=c-rho*a,g=d-rho*b,err=z.map(([vx,vy,fx,fy])=>[fx-rho*vx-h,fy-rho*vy-g]);return {rho,h,g,sig:Math.sqrt(mean(err.map(([x,y])=>x*x+y*y))*.5),count:z.length}
}
function sources(bin,s){let fits=[];for(let n=1;n<30;n++){if([6,8,10,20].includes(n))continue;
 let tr=track(unpack(bin,s,n));
 for(let i=0;i<n;i++){let z=rowsOf(tr,i);if(z.length<100)continue;let f=fitOwn(z);if(f)fits.push({s,n,id:tr.ids[i],sign:tr.sign[i],...f})}}
 return fits}
function prior(tr,src){return tr.ids.map(id=>src.filter(a=>a.s===tr.s&&a.n<tr.n&&a.id===id).at(-1)||null)}
function rng(seed){return ()=>{let t=seed=(seed+0x6d2b79f5)|0;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return ((t^t>>>14)>>>0)/4294967296}}


const START=600,REPS=12,MSD=[.2,.4,1,2,5,10,20,30,40],keys=['distance','time','msd','radius','same','diff','speed'];
function spinFit(tr,i){
 const {n,ok,p,clean}=tr,a=[],b=[];
 for(let t=110;t+11<=START;t++){let k=t*n+i;if(!clean[k])continue;a.push(5*(p[k]-p[k-10*n]));b.push(5*(p[k+11*n]-p[k+n]))}
 let mu=mean(a.concat(b)),av=mean(a),bv=mean(b),rho=sum(a.map((x,j)=>(x-av)*(b[j]-bv)))/sum(a.map(x=>(x-av)**2));
 if(!isFinite(rho)||Math.abs(rho)>=1)rho=0;
 return {spin:mu,phi:rho,sdw:Math.sqrt(mean(a.map((x,j)=>(b[j]-mu-rho*(x-mu))**2)))}
}
function prepareStage(tr,src,allPrefix=false){
 let {s,n,T,ids,x,y,p,ok,valid}=tr,start=START;
 while(start<T-11&&!valid.slice(start-11,start+1).every(Boolean))start++;
 let priorFit=prior(tr,src),params=ids.map((id,i)=>{
 let own=allPrefix?null:priorFit[i],q=own||fitOwn(rowsOf(tr,i,START,false));if(!q)throw Error('Missing local fit S'+s+' N'+n+' ID'+id);
 let spin=spinFit(tr,i);return {...q,...spin,id,source:own?own.n:0}});
 let K=1+Math.floor((T-1-start)/10),M=K*n,mask=new Uint8Array(M).fill(1),pos=new Float64Array(2*M),ang=new Float64Array(M);
 for(let k=0;k<K;k++)for(let i=0;i<n;i++){let b=k*n+i,a=(start+10*k)*n+i;
 for(let h=0;h<(k?10:1);h++)if(!ok[a-h*n])mask[b]=0;
 pos[2*b]=x[a];pos[2*b+1]=y[a];ang[b]=p[a]}
 let signs=params.map(z=>Math.sign(z.spin));if(signs.some(x=>x===0))throw Error('Spin zero');
 return {tr,s,n,params,start,K,mask,pos,ang,signs}
}
// Project positions after every 0.02 s substep. Keep both arms subject to hard exclusion.
function constrain(x,y){
 let n=x.length,limit=20-D/2;
 for(let iter=0;iter<500;iter++){
 let err=0;
 for(let i=0;i<n;i++){
 let xi=x[i],yi=y[i];
 for(let j=0;j<i;j++){let dx=xi-x[j],dy=yi-y[j],sq=dx*dx+dy*dy;if(sq>=D*D)continue;
 let d=Math.sqrt(sq);if(!d)throw Error('centres');let f=(D-d)/(2*d);xi+=f*dx;yi+=f*dy;x[j]-=f*dx;y[j]-=f*dy;err=Math.max(err,D-d)}
 let r=norm(xi,yi);if(r>limit){xi*=limit/r;yi*=limit/r;err=Math.max(err,r-limit)}
 x[i]=xi;y[i]=yi;
 }
 if(err<1e-8)return iter;
 }throw Error('constraint')
}
function rollout(z,seed,on=true){
 const {tr,s,n,start,K,params,signs}=z,noise=rng(seed);
 function normal(){return Math.sqrt(-2*Math.log(1-noise()))*Math.cos(2*Math.PI*noise())}
 let buf=()=>new Float64Array(n),x=buf(),y=buf(),a=buf(),u=buf(),v=buf(),w=buf(),pastX=buf(),pastY=buf(),pastA=buf(),oldX=buf(),oldY=buf(),oldA=buf(),vx=buf(),vy=buf(),pos=new Float64Array(2*K*n),ang=new Float64Array(K*n),maxIter=0,maxSpeed=0;
 for(let i=0;i<n;i++){let b=start*n+i;x[i]=tr.x[b];y[i]=tr.y[b];a[i]=tr.p[b];pastX[i]=tr.x[b-n];pastY[i]=tr.y[b-n];pastA[i]=tr.p[b-n];oldX[i]=tr.x[b-11*n];oldY[i]=tr.y[b-11*n];oldA[i]=tr.p[b-11*n]}
 function save(k){for(let i=0;i<n;i++){let b=k*n+i;pos[2*b]=x[i];pos[2*b+1]=y[i];ang[b]=a[i]}}
 constrain(x,y);save(0);
 for(let k=1;k<K;k++){
 for(let i=0;i<n;i++){
 let q=params[i],c=Math.cos(pastA[i]),b=Math.sin(pastA[i]),sign=signs[i];
 vx[i]=5*(pastX[i]-oldX[i]);vy[i]=5*(pastY[i]-oldY[i]);
 u[i]=q.rho*vx[i]+c*q.h-sign*b*q.g+q.sig*normal();
 v[i]=q.rho*vy[i]+b*q.h+sign*c*q.g+q.sig*normal();
 w[i]=q.spin+q.phi*(5*(pastA[i]-oldA[i])-q.spin)+q.sdw*normal()
 }
 if(on)for(let i=0;i<n;i++)for(let j=0;j<i;j++){
 let dx=pastX[i]-pastX[j],dy=pastY[i]-pastY[j],d=norm(dx,dy);if(d>=1.2*D)continue;
 let c=((vx[j]-vx[i])*dx+(vy[j]-vy[i])*dy)/d;
 if(c<=0)continue;let f=LAW[s]*c*(1.2-d/D)/d;
 u[i]+=f*dx;v[i]+=f*dy;u[j]-=f*dx;v[j]-=f*dy
 }
 oldX.set(pastX);oldY.set(pastY);oldA.set(pastA);
 for(let i=0;i<n;i++)maxSpeed=Math.max(maxSpeed,norm(u[i],v[i]));
 for(let h=1;h<=10;h++){
 for(let i=0;i<n;i++){x[i]+=.02*u[i];y[i]+=.02*v[i];a[i]+=.02*w[i]}
 maxIter=Math.max(maxIter,constrain(x,y));
 if(h===9){pastX.set(x);pastY.set(y);pastA.set(a)}
 }save(k)
 }
 if(!Number.isFinite(maxSpeed))throw Error('divergence');return {pos,ang,maxIter,maxSpeed}
}
function measure(z,{pos,ang}){
 let {n,K,signs,mask}=z,distance=[],time=[],same=[],diff=[],radius=[],speed=[],minimum=100,maxrad=0;
 for(let i=0;i<n;i++){
 for(let k=0;k<K;k++){let a=k*n+i,r=norm(pos[2*a],pos[2*a+1]);maxrad=Math.max(maxrad,r);
 if(mask[a]){radius.push(r);if(k&&mask[a-n])speed.push((ang[a]-ang[a-n])/H)}}
 for(let j=0;j<i;j++){let run=0,left=false,group=signs[i]===signs[j]?same:diff;
 for(let k=0;k<K;k++){let a=k*n+i,b=k*n+j,d=norm(pos[2*a]-pos[2*b],pos[2*a+1]-pos[2*b+1]);minimum=Math.min(minimum,d);
 if(!mask[a]||!mask[b]){run=0;left=false;continue}
 distance.push(d);if(d<RC)run++;else{if(left&&run){group.push(run*H);time.push(run*H)}run=0;left=true}
 } }}
 let msd=MSD.map(sec=>{let l=Math.round(sec/H)*n,sq=0,m=0;for(let a=l;a<K*n;a++)if(mask[a]&&mask[a-l]){let dx=pos[2*a]-pos[2*(a-l)],dy=pos[2*a+1]-pos[2*(a-l)+1];sq+=dx*dx+dy*dy;m++}return sq/m});
 const sorted=a=>Float64Array.from(a).sort();
 return {distance:sorted(distance),time:sorted(time),same:sorted(same),diff:sorted(diff),radius:sorted(radius),speed:mean(speed),msd,minimum,maxrad}
}
function err(a,b,k){
 if(k==='msd')return mean(a.msd.map((x,j)=>Math.abs(x-b.msd[j])));if(k==='speed')return Math.abs(a.speed-b.speed);
 let x=a[k],y=b[k],n=x.length,m=y.length;if(!n||!m)return NaN;
 if(m===n){let t=0;for(let i=0;i<n;i++)t+=Math.abs(x[i]-y[i]);return t/n}
 let i=0,j=0,u=0,res=0;while(i<n&&j<m){let p=(i+1)*m,q=(j+1)*n,t=Math.min(p,q);res+=(t-u)*Math.abs(x[i]-y[j]);u=t;if(t===p)i++;if(t===q)j++}return res/(n*m)
}


function grouped(rows){let m=new Map;for(let q of rows){let a=m.get(q.key);if(!a)m.set(q.key,a=[]);a.push(q)}return [...m.values()]}


function singles(tr,par,{scale=1,wall=.25}={}){
 const {s,n,T,ids,x,y,p,ok,clean,valid,sign,rad,jump}=tr,A=LAW[s],one=[],multi=[],contactStart=new Int32Array(n*n).fill(-1),starts=new Int32Array(n*n).fill(-1),last=new Int32Array(n).fill(-2),first=new Int32Array(n);
 for(let t=110;t<T-11;t++){
 let off=t*n;for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){let d=norm(x[off+i]-x[off+j],y[off+i]-y[off+j]);if(d>=RC)contactStart[i*n+j]=t;if(d>=RS)starts[i*n+j]=t}
 if(!valid[t])continue;
 for(let i=0;i<n;i++){
 let k=off+i,own=par[i];if(!own||!clean[k]||rad[k]>20-(.5+wall)*D)continue;
 let a=Math.cos(p[k]),b=Math.sin(p[k]),vx=(x[k]-x[k-10*n])*5,vy=(y[k]-y[k-10*n])*5;
 let px=own.rho*vx+scale*(a*own.h-b*own.g*sign[i]),py=own.rho*vy+scale*(b*own.h+a*own.g*sign[i]);
 let fx=(x[k+11*n]-x[k+n])*5,fy=(y[k+11*n]-y[k+n])*5,rx=fx-px,ry=fy-py;
 let near=0,count=0,skip=false,qx=0,qy=0,u,v,r,other,arr=[k],gap=20-D/2-rad[k],rate=0;
 for(let j=0;j<n;j++){if(j===i)continue;let l=off+j,dx=x[k]-x[l],dy=y[k]-y[l],d=norm(dx,dy);if(d>=RS)continue;
 if(!clean[l]||d===0){skip=true;break}
 near++;arr.push(l);if(d<RC)count++;other=j;r=d/D;u=dx/d;v=dy/d;let c=Math.max(0,((x[l]-x[l-10*n])*5-vx)*u+((y[l]-y[l-10*n])*5-vy)*v);let f=A*c*Math.max(0,1.2-r);qx+=u*f;qy+=v*f;
 }
 if(skip)continue;
 if(near===1){
 let l=off+other,key=Math.min(i,other)*n+Math.max(i,other),d0=1e3,d1=1e3;
 for(let a=-10;a<=11;a++){let d=norm(x[k+a*n]-x[l+a*n],y[k+a*n]-y[l+a*n])/D;if(a<=0)d0=Math.min(d0,d);else d1=Math.min(d1,d)}
 let q={i,t,r,key:(r<1.10?1:-1)*(key*10000+(r<1.10?contactStart[key]:starts[key])+2),pred:qx*u+qy*v,radial:rx*u+ry*v,raw:(fx-vx)*u+(fy-vy)*v,d0,d1,gap,chi:sign[i]*sign[other]};one.push(q)}
 if(count>=2){
 if(t!==last[i]+1)first[i]=t;last[i]=t;let mn=1e3,mf=1e3,step=0,rmin=10;
 for(let l of arr){if(k!==l)rmin=Math.min(rmin,norm(x[l]-x[k],y[l]-y[k])/D);
 for(let a=-10;a<=11;a++){let h=l+a*n;step=Math.max(step,jump[h]);mn=Math.min(mn,20-D/2-rad[h]);if(k===l)mf=Math.min(mf,20-D/2-rad[h])}}
 multi.push({key:i*10000+first[i],t,i,id:ids[i],gap,mn,mf,step,rmin,xx:qx*qx+qy*qy,xy:rx*qx+ry*qy,yy:rx*rx+ry*ry,ff:fx*qx+fy*qy,own:qx*px+qy*py,raw:(fx-vx)*qx+(fy-vy)*qy,count})
 }
 }}return {one,multi}
}


function frame(tr,par,t){
 const {n,x,y,p,sign}=tr,vx=[],vy=[],u=[],v=[],fx=range(n).fill(0),fy=fx.slice(),k=t*n;
 for(let i=0;i<n;i++){
 let h=k+i,q=par[i],b=Math.sin(p[h]),a=Math.cos(p[h]);
 vx[i]=(x[h]-x[h-10*n])/H;vy[i]=(y[h]-y[h-10*n])/H;
 u[i]=q.rho*vx[i]+a*q.h-sign[i]*b*q.g;v[i]=q.rho*vy[i]+b*q.h+sign[i]*a*q.g;
 for(let j=0;j<i;j++){
 let dx=x[h]-x[k+j],dy=y[h]-y[k+j],d=norm(dx,dy);if(d>=1.2*D)continue;
 let c=Math.max(0,((vx[j]-vx[i])*dx+(vy[j]-vy[i])*dy)/d),f=c*(1.2-d/D)/d;
 fx[i]+=f*dx;fy[i]+=f*dy;fx[j]-=f*dx;fy[j]-=f*dy
 }}
 function step(a,offset=1,project=true,m=10){
 let b=k+offset*n,X=x.slice(b,b+n),Y=y.slice(b,b+n);
 if(project)constrain(X,Y);
 let initX=X.slice(),initY=Y.slice();
 for(let h=0;h<m;h++){for(let i=0;i<n;i++){X[i]+=(u[i]+a*fx[i])*H/m;Y[i]+=(v[i]+a*fy[i])*H/m}constrain(X,Y)}
 return range(n).map(i=>[(X[i]-initX[i])/H-u[i],(Y[i]-initY[i])/H-v[i]])
 }
 return {step,vx,vy,u,v,fx,fy}
}
function singleData(tr,src,variants){
 let {x,y,n,s}=tr,par=prior(tr,src).map((q,i)=>q||fitOwn(rowsOf(tr,i))),rows=singles(tr,par).one,last=-1,st,stages;
 for(let row of rows){
 let {i,t}=row,k=t*n+i,j=0;
 while(j<n&&(j===i||norm(x[k]-x[t*n+j],y[k]-y[t*n+j])>=RS))j++;
 if(j===n)throw Error('missing neighbor');
 let dx=(x[k]-x[t*n+j])/(row.r*D),dy=(y[k]-y[t*n+j])/(row.r*D);
 if(last!==t){st=frame(tr,par,t);stages=variants.map(q=>st.step(...q));last=t}
 row.c=Math.max(0,(st.vx[j]-st.vx[i])*dx+(st.vy[j]-st.vy[i])*dy);
 row.f=row.c*Math.max(0,1.2-row.r);row.push=stages.map(q=>q[i][0]*dx+q[i][1]*dy);
 if(Math.abs(row.pred-LAW[s]*row.f)>1e-8)throw Error('predictor mismatch');
 }
 return grouped(rows).map(q=>({s,n,rows:q}))
}
function eventAvg(g,fn){return mean(g.map(z=>mean(z.rows.map(fn))))}
function fitLaw(g,j=0,B=2000){
 let m=g.map(({rows:a})=>[mean(a.map(q=>q.f*q.f)),mean(a.map(q=>q.f*q.radial)),mean(a.map(q=>q.f*(q.radial-q.push[j])))]);
 let r=rng(42),ci=[],co=[],xx=sum(m.map(a=>a[0])),raw=sum(m.map(a=>a[1]))/xx,adj=sum(m.map(a=>a[2]))/xx;
 for(let b=0;b<B;b++){let den=0,u=0,v=0;for(let i=0;i<g.length;i++){let [f,x,y]=m[Math.floor(r()*g.length)];den+=f;u+=x;v+=y}co.push(u/den);ci.push(v/den)}
 co=by(co);ci=by(ci);
 return {M:sum(g.map(a=>a.rows.length)),E:g.length,raw,adj,share:1-adj/raw,rawLo:quant(co,.025),rawHi:quant(co,.975),lo:quant(ci,.025),hi:quant(ci,.975)}
}
function profile(g,j=0){
 let bins=[.99,1.05,1.1,1.2,1.3,1.5];
 return bins.slice(1).map((hi,i)=>{
 let low=bins[i],h=g.map(z=>({rows:z.rows.filter(q=>q.r>low&&q.r<=hi)})).filter(a=>a.rows.length),rows=h.flatMap(a=>a.rows);
 let den=eventAvg(h,q=>q.c**2),av=f=>eventAvg(h,f),slope=f=>av(q=>q.c*f(q))/den;
 return {low,hi,M:rows.length,E:h.length,raw:slope(q=>q.radial),y:av(q=>q.radial),adj:slope(q=>q.radial-q.push[j]),res:av(q=>q.radial-q.push[j]),push:slope(q=>q.push[j]),shift:av(q=>q.push[j]),frac:mean(rows.map(q=>+(Math.abs(q.push[j])>1e-6))),positive:mean(rows.map(q=>+(q.push[j]>1e-6)))}
 })
}

function estimate(raw,src){
 let g=[];for(let s of [1,2,3])for(let n of [2,3,4,5])g.push(...singleData(track(raw(s,n)),src[s],[[0]]));
 let co=[0,1,2,3].map(s=>({sample:s?'S'+s:'all',...fitLaw(g.filter(q=>!s||q.s===s))})),fold=[3,2,1].map(s=>({sample:'DCBA'[s],held:s,...fitLaw(g.filter(q=>q.s!==s))})),a=[0];
 for(let q of fold){
 if(Math.abs(q.raw-LAW[q.held])>1e-8)throw Error('fold');a[q.held]=q.adj
 }
 return {co,fold,a,prof:profile(g)}
}

const lagSec=[.2,.4,.6,.8,1,1.2,1.6,2,3,5,10,20,30,40];
function segments(z){
 let {tr,n,start,params,signs}=z,out=[],len=0;
 for(let t=start-11;t<=tr.T;t++){
 if(t<tr.T&&tr.valid[t]&&tr.nn[t*n]>=2*D){len++;continue}
 let first=t-len+11,K=1+Math.floor((len-12)/10);len=0;if(K<2)continue;
 for(let i=0;i<n;i++){
 let single={};for(let k of ['x','y','p'])single[k]=Float64Array.from(range(tr.T),j=>tr[k][j*n+i]);
 let pos=new Float64Array(2*K);
 for(let k=0;k<K;k++){pos[2*k]=single.x[first+10*k];pos[2*k+1]=single.y[first+10*k]}
 out.push({tr:single,s:z.s,n:1,i,start:first,K,params:[params[i]],signs:[signs[i]],pos})
 }}
 return out
}
function freeStats(paths){
 let radius=[],velocity=[],sq=(x,y)=>x*x+y*y;
 for(let {pos:p} of paths)for(let k=0;k<p.length;k+=2){
 radius.push(norm(p[k],p[k+1]));if(k)velocity.push(norm(p[k]-p[k-2],p[k+1]-p[k-1])/H)}
 let stats={seconds:H*velocity.length,wall:mean(radius.map(r=>+(r>EDGE))),rMean:mean(radius),speed:mean(velocity)};
 function corr(w,d){
 let a=0,b=0,c=0,m=0;
 for(let {pos:p} of paths)for(let i=2*(w+d);i<p.length;i+=2){
 let j=i-2*d,u=p[i]-p[i-2*w],v=p[i+1]-p[i-2*w+1],x=p[j]-p[j-2*w],y=p[j+1]-p[j-2*w+1];
 a+=sq(x,y);b+=sq(u,v);c+=x*u+y*v;m++}
 return {a,b,c,m,r:c/Math.sqrt(a*b)}
 }
 let adj=corr(4,4);
 let curve=lagSec.map(l=>{let w=Math.round(l/H),ms=corr(w,0),ac=corr(1,w);
 return {l,msN:ms.m,msd:ms.a/ms.m,acN:ac.m,ac:ac.r}});
 return {radius:by(radius),velocity:by(velocity),stats,adj,curve}
}
function freeCheck(z){
 let {s,n}=z,parts=segments(z),obs=freeStats(parts),sims=range(REPS).map(r=>freeStats(parts.map((p,j)=>rollout(p,420000+s*10000+n*100+r+j*100000,false))));
 let common={s,n,segments:parts.length/n},table=[];
 function line(metric,l,count,real,vals,w1){
 let mid=mean(vals);
 table.push({...common,metric,l,count,real,sim:mid,min:Math.min(...vals),max:Math.max(...vals),mae:mean(vals.map(v=>Math.abs(v-real))),w1})
 }
 for(let k of Object.keys(obs.stats)){
 let name={speed:'velocity',rMean:'radius'}[k];
 line(k,0,k==='rMean'||k==='wall'?obs.radius.length:obs.velocity.length,obs.stats[k],sims.map(q=>q.stats[k]),name?mean(sims.map(q=>err(obs,q,name))):null)}
 line('adjacent',.8,obs.adj.m,obs.adj.r,sims.map(q=>q.adj.r));
 for(let [j,u] of obs.curve.entries())for(let k of ['msd','ac'])line(k,u.l,k==='msd'?u.msN:u.acN,u[k],sims.map(q=>q.curve[j][k]));
 return {table,adj:[obs,...sims].map(q=>q.adj),parts:parts.map(q=>({...common,id:q.params[0].id,start:q.start,K:q.K})),params:z.params}
}
function pooledAdj(rows){
 let vals=range(REPS+1).map(j=>{let agg=k=>sum(rows.map(z=>z.adj[j][k]));return agg('c')/Math.sqrt(agg('a')*agg('b'))});
 return {obs:vals[0],sim:mean(vals.slice(1)),min:Math.min(...vals.slice(1)),max:Math.max(...vals.slice(1))}
}
function ownAll(raw,src){
 let out=[];for(let n of [1,2])for(let s of [1,2,3])out.push(freeCheck(prepareStage(track(raw(s,n)),src[s])));
 return {out,pooled:[1,2].map(n=>pooledAdj(out.filter(q=>q.table[0].n===n)))}
}

function heldCheck(raw,src,adj){
 let out=[];
 for(let s of [3,2,1]){
 let g=[];for(let n of [2,3,4,5])g.push(...singleData(track(raw(s,n)),src[s],[[0],[adj[s]],[LAW[s]]]));
 let av=fn=>eventAvg(g,fn),rmse=fn=>Math.sqrt(av(q=>fn(q)**2)),perUnit=fn=>av(q=>fn(q)*q.f)/av(q=>q.f**2);
 let info={s,fold:'DCBA'[s],coefficient:adj[s],observed:perUnit(q=>q.radial),constraint:perUnit(q=>q.push[0]),effective:perUnit(q=>q.push[1]-q.push[0]),gain:perUnit(q=>q.push[1]-q.push[0])/adj[s],origEff:perUnit(q=>q.push[2]-q.push[0]),rmseOwn:rmse(q=>q.radial),rmse0:rmse(q=>q.radial-q.push[0]),rmseAdj:rmse(q=>q.radial-q.push[1]),rmseOld:rmse(q=>q.radial-q.push[2])};
 out.push(info)
 }
 return out
}
function multiTest(raw,src,adj){
 let tr=track(raw(1,10)),{n,x,y}=tr,z=prepareStage(tr,src[1]),par=prior(tr,src[1]),rows=singles(tr,par).multi;
 let last=-1,st,ss;
 for(let row of rows){
 let {i,t}=row,k=t*n+i;
 if(t!==last){last=t;st=frame(tr,z.params,t);ss=[0,adj[1],LAW[1]].map(a=>st.step(a))}
 let Y=[(x[k+n*11]-x[k+n])/H-st.u[i],(y[k+n*11]-y[k+n])/H-st.v[i]],P=[st.fx[i]*LAW[1],st.fy[i]*LAW[1]],C=ss[0][i],A=ss[1][i],O=ss[2][i],diff=(a,b)=>a.map((v,h)=>v-b[h]);
 row.test=[[Y,P],[Y,C],[Y,A],[Y,O],[diff(Y,C),diff(A,C)],[diff(Y,C),diff(O,C)]];
 }
 function stat(g,label){
 return ['linear','constraint','residual','original','addedResidual','addedOriginal'].map((method,j)=>{
 let a=g.map(event=>event.map(q=>q.test[j])),avg=fn=>mean(a.map(event=>mean(event.map(([v,w])=>fn(v,w))))),dot=(v,w)=>v[0]*w[0]+v[1]*w[1];
 let xx=avg((v,w)=>dot(w,w)),xy=avg(dot),yy=avg(v=>dot(v,v));
 return {label,method,E:g.length,M:sum(g.map(e=>e.length)),slope:xy/xx,rmse:Math.sqrt(yy+xx-2*xy),rmse0:Math.sqrt(yy),fracSmall:avg((v,w)=>+(dot(w,w)<.05**2))}
 })
 }
 let g=grouped(rows),table=[];
 for(let after of [0,1,2])for(let cat of ['all','short','long']){
 let subset=g.map(e=>after===1?e.filter(q=>q.t>=600):e).filter(e=>e.length&&(!after||e[0].t>=600)&&(cat==='all'||(cat==='long')===(e.length>=10)));
 table.push(...stat(subset,(['','tail_','complete_'][after])+cat))}
 return {table,details:g.flatMap(e=>stat([e],e[0].id+'_'+e[0].t))}
}

function visits(z,{pos:p}){
 let {mask,n,K}=z,steps=0,frames=0,contact=0,total=0,incoming=0,arrived=0,started=0,closed=0,censored=0;
 for(let i=0;i<n;i++)for(let j=0;j<i;j++){
 let prev=NaN,open=false,hit=false;
 for(let k=0;k<=K;k++){
 let a=k*n+i,b=k*n+j;
 if(k===K||!mask[a]||!mask[b]){
 if(open)censored++;prev=NaN;open=false;continue}
 let d=norm(p[2*a]-p[2*b],p[2*a+1]-p[2*b+1]);
 frames++;if(d<RC)contact++;
 if(Number.isFinite(prev)){
 steps++;if(prev>=RC&&d<RC)total++;
 if(prev>=1.2*D&&d<1.2*D){open=true;incoming++;hit=false}
 }else if(d<RC)started++;
 if(open&&d<RC)hit=true;
 if(open&&d>=1.2*D){closed++;if(hit)arrived++;open=false}
 prev=d
 }}
 return {steps,frames,initial:started,hits:total,rate:60*total/(steps*H),near:incoming,nearRate:60*incoming/(steps*H),completed:closed,censored,arrived,conversion:arrived/closed,share:contact/frames,seconds:contact*H}
}
function play(z,seed,a){
 let old=LAW[z.s];LAW[z.s]=a;
 try{return rollout(z,seed,a!==0)}finally{LAW[z.s]=old}
}
function experiments(z,adj,short=false){
 const {s,n}=z,obs=measure(z,z),counts=visits(z,z),arms=short?[0,adj[s]]:[0,adj[s],LAW[s]],scores=[],names=['base','residual','original'];
 let info={s,n,K:z.K,start:z.start,prefix:z.params.filter(p=>!p.source).length,...counts,episodes:obs.time.length,duration:mean(obs.time),avgDistance:mean(obs.distance),avgRadius:mean(obs.radius)};
 for(let r=0;r<REPS;r++){
 let seed=420000+s*10000+n*100+r;
 for(let [j,a] of arms.entries()){
 let path=play(z,seed,a),q=measure(z,path),vis=visits(z,path);
 if(q.minimum<D-1e-6||q.maxrad>20-D/2+1e-6)throw Error('overlap');
 let scores1=Object.fromEntries(keys.map(k=>[k,err(obs,q,k)]));
 if(n>=10&&!keys.every(k=>Number.isFinite(scores1[k])))throw Error('missing metric');
 scores.push({s,n,arm:names[j],seed,a,...vis,...scores1,rateError:Math.abs(vis.rate-counts.rate),secondsError:Math.abs(vis.seconds-counts.seconds),episodes:q.time.length,duration:mean(q.time),avgDistance:mean(q.distance),avgRadius:mean(q.radius),minimum:q.minimum,maxrad:q.maxrad})
 }}
 let paired=[];
 for(let k of [...keys,'rateError','secondsError']){
 let A=names.map(name=>scores.filter(x=>x.arm===name).map(x=>x[k])),d=A[0].map((x,i)=>A[1][i]-x);
 let good=d.filter(Number.isFinite),delta=mean(good),se=good.length>1?Math.sqrt(sum(good.map(t=>(t-delta)**2))/(good.length*(good.length-1))):NaN;
 paired.push({s,n,k,base:mean(A[0]),residual:mean(A[1]),original:short?null:mean(A[2]),delta,se,wins:good.filter(x=>x<0).length,pairs:good.length})
 }
 return {info,scores,paired,params:z.params}
}

function restricted(raw,src,a){
 let pairs=[],details=[],pars=[],rows=[];
 for(let n of [10,20,30])for(let s of [1,2,3]){
 let z=prepareStage(track(raw(s,n)),src[s].filter(q=>q.n<=5)),e=experiments(z,a,true);
 pairs.push(...e.paired);details.push(...e.scores);rows.push(e.info);pars.push(...e.params.map(q=>({series:s,N:n,id:q.id,source:q.source,rho:q.rho,h:q.h,g:q.g,sig:q.sig,spin:q.spin,phi:q.phi,sdw:q.sdw})))
 }
 return {pairs,details,pars,rows}
}

function solitary(raw,src){
 let rows=[];
 for(let s of [1,2,3]){
 let tr=track(raw(s,1)),z=prepareStage(tr,src[s]);
 for(let r=-1;r<REPS;r++){
 let seed=r<0?null:420000+s*10000+100+r,path=r<0?z:rollout(z,seed,false);
 let rad=range(z.K).map(k=>norm(path.pos[2*k],path.pos[2*k+1])),edge=rad.findIndex(q=>q>EDGE),stats=freeStats([path]);
 rows.push({s,seed,r,observed:+(r<0),rMax:Math.max(...rad),reached:+(edge>=0),first:edge<0?null:edge*H,wall:stats.stats.wall,rMean:stats.stats.rMean,adjacent:stats.adj.r,msd20:stats.curve.find(q=>q.l===20).msd})
 }}
 return rows
}

function main(){
 let src=[null],archives=[null];
 for(let s of [1,2,3]){
 let path='data/sweeps/Experiment_'+s+'.zip';
 archives[s]=read(path,sha[s]);src[s]=sources(archives[s],s)
 }
 const raw=(s,n)=>unpack(archives[s],s,n);
 mkdirSync(dst,{recursive:true});
 let m=estimate(raw,src),a=m.a;
 if(m.co[0].M!==36053||m.co[0].E!==742||Math.abs(m.co[0].adj-2.11037618225)>1e-8)throw Error('Different event population or one-step fit');
 csv('step_coefficients',m.co);csv('step_profile',m.prof);csv('folds',m.fold);
 let own=ownAll(raw,src);
 csv('7a_metrics',own.out.flatMap(q=>q.table));csv('7a_segments',own.out.flatMap(q=>q.parts));json('7a_details',own);
 csv('held_step',heldCheck(raw,src,a));
 let ten=multiTest(raw,src,a);
 csv('S1_N10_groups',ten.table);csv('S1_N10_episodes',ten.details);
 let exp=[];
 for(let n of [2,3,10,20,30])for(let s of [1,2,3]){
 let z=prepareStage(track(raw(s,n)),src[s]);
 exp.push(experiments(z,a))
 }
 csv('local_own_fits',src.slice(1).flat());
 csv('sim_parameters',exp.flatMap(e=>e.params.map(q=>({series:e.info.s,N:e.info.n,id:q.id,source:q.source,rho:q.rho,h:q.h,g:q.g,sig:q.sig,spin:q.spin,phi:q.phi,sdw:q.sdw}))));
 csv('observed',exp.map(e=>e.info));csv('simulations',exp.flatMap(e=>e.scores));csv('paired',exp.flatMap(e=>e.paired));
 csv('7a_wall',solitary(raw,src));
 let restrictedRun=restricted(raw,src,a);
 csv('restricted_paired',restrictedRun.pairs);
 csv('restricted_simulations',restrictedRun.details);
 csv('restricted_parameters',restrictedRun.pars);
 csv('restricted_observed',restrictedRun.rows);
 json('settings',{D,H,RC,RS,EDGE,CAL,LAW,a,START,REPS,MSD,lagSec,sha});
}
main();
