// Runs in a worker so the call and the screen never stall. Finds the two lines, by different people, closest in meaning.
importScripts("ort.wasm.min.js");
ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL("./",self.location.href).href;
let ready;
const load=()=>ready??=(async()=>{const [v,m]=await Promise.all(["vocab.txt","minilm.onnx"].map(async f=>{const r=await fetch(f);if(!r.ok)throw new Error(f);return f.endsWith("txt")?r.text():r.arrayBuffer()}));
  const vocab=new Map(v.split("\n").map((w,i)=>[w.trimEnd(),i]));return {vocab,s:await ort.InferenceSession.create(m,{executionProviders:["wasm"]})}})().catch(e=>{ready=null;throw e});
function ids(vocab,text){const out=[101];
  for(const w of text.toLowerCase().normalize("NFD").replace(/\p{M}/gu,"").replace(/[’‘]/g,"'").match(/[\p{L}\p{N}]+|[^\s\p{L}\p{N}]/gu)||[]){const part=[];let i=0;
    while(i<w.length){let j=w.length,id;for(;j>i;j--){id=vocab.get((i?"##":"")+w.slice(i,j));if(id!==undefined)break}if(j===i){part.length=0;part.push(100);break}part.push(id);i=j}
    out.push(...part);if(out.length>126)break}
  return [...out.slice(0,127),102]}
async function vec({vocab,s},text){const a=ids(vocab,text),n=a.length,t=x=>new ort.Tensor("int64",BigInt64Array.from(x,BigInt),[1,n]);
  const f={input_ids:t(a),attention_mask:t(a.map(()=>1)),token_type_ids:t(a.map(()=>0))},o=await s.run(Object.fromEntries(s.inputNames.map(k=>[k,f[k]])));
  const h=o[s.outputNames[0]],d=h.dims[2],r=new Float32Array(d);for(let i=0;i<n;i++)for(let k=0;k<d;k++)r[k]+=h.data[i*d+k];
  const l=Math.hypot(...r)||1;return r.map(x=>x/l)}
const cache=new Map();
// Small talk matches itself very well, so lines that sound like these are skipped
const CHAT=["can you hear me","I can hear you fine","that is a good question","I don't know what to say","yeah I agree with that","hello how are you doing","okay thank you, bye","who wants to go first","is this thing working","what do you think about that","that makes sense"];
onmessage=async e=>{const {lines,used}=e.data;try{const m=await load();
    for(const l of lines)if(!cache.has(l.text))cache.set(l.text,await vec(m,l.text));
    for(const c of CHAT)if(!cache.has(c))cache.set(c,await vec(m,c));
    const dot=(x,y)=>{let c=0;for(let k=0;k<x.length;k++)c+=x[k]*y[k];return c},small=l=>CHAT.some(c=>dot(cache.get(c),cache.get(l.text))>.55);
    const keep=lines.filter(l=>!small(l));let best=null;for(let i=0;i<keep.length;i++)for(let j=i+1;j<keep.length;j++){const a=keep[i],b=keep[j];if(a.name===b.name||used.includes(a.id+b.id))continue;
      const c=dot(cache.get(a.text),cache.get(b.text));if(!best||c>best.score)best={score:c,a,b}}
    postMessage({best})}catch(x){postMessage({error:String(x?.message||x)})}};
