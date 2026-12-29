// Ears and voice for the talk page, in a worker so the call and the screen never stall. One job at a time; nothing is sent anywhere.
// {id,hear:Float32Array at 16 kHz} -> {id,text}    {id,speak:"one sentence"} -> {id,pcm,rate}
importScripts("ort.wasm.min.js","phonemizer.js");
{
ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL("./",self.location.href).href;
const T=ort.Tensor,{phonemize}=self.phonemizer;
const get=async f=>{for(let i=0;;i++)try{const r=await fetch(f);if(!r.ok)throw new Error(f+" "+r.status);return f.endsWith("json")?await r.json():await r.arrayBuffer()}catch(e){if(i>2)throw e;await new Promise(k=>setTimeout(k,1000))}};
const model=async f=>ort.InferenceSession.create(await get(f),{executionProviders:["wasm"]});
const once=f=>{let p;return()=>p??=f().catch(e=>{p=null;throw e})};
const ears=once(async()=>({words:await get("hear-words.json"),enc:await model("hear-encoder.onnx"),dec:await model("hear-decoder.onnx")}));
const voice=once(async()=>({c:await get("voice.json"),s:await model("voice.onnx")}));
async function hear(audio){const {words,enc,dec}=await ears();
  const state=(await enc.run({input_values:new T("float32",audio,[1,audio.length])})).last_hidden_state;
  let past={};for(let i=0;i<6;i++)for(const a of ["decoder","encoder"])for(const b of ["key","value"])past[`past_key_values.${i}.${a}.${b}`]=new T("float32",new Float32Array(0),[0,8,1,36]);
  const out=[];let next=1;const most=Math.ceil(audio.length/16000*6)+2;
  for(let i=0;i<most;i++){
    const o=await dec.run({input_ids:new T("int64",[BigInt(next)],[1,1]),encoder_hidden_states:state,use_cache_branch:new T("bool",[i>0]),...past});
    const l=o.logits.data;next=0;for(let k=1;k<l.length;k++)if(l[k]>l[next])next=k;
    if(next===2)break;out.push(next);
    for(const k of Object.keys(past))if(!i||k.includes("decoder"))past[k]=o[k.replace("past_key_values","present")]}
  const bytes=[],enc8=new TextEncoder();for(const t of out){const w=words[t]||"",m=w.match(/^<0x(..)>$/);if(m)bytes.push(parseInt(m[1],16));else if(!/^<.*>$/.test(w))bytes.push(...enc8.encode(w.replace(/\u2581/g," ")))}
  return new TextDecoder().decode(Uint8Array.from(bytes)).trim()}
async function speak(text){const {c,s}=await voice();let ph="";
  // the phonemizer drops punctuation, and the voice needs it for its pauses
  for(const [,part,mark] of text.replace(/[“”"()]/g,"").replace(/\s*[—–]\s*/g,", ").matchAll(/([^,.;:!?…]+|)([,.;:!?…]*)/g)){if(part.trim())ph+=(ph?" ":"")+(await phonemize(part.trim(),c.voice)).join(" ");if(mark)ph+=mark[0]==="…"?".":mark[0]}
  const ids=[...c.ids["^"],...c.ids._];for(const p of ph.normalize("NFD"))if(c.ids[p])ids.push(...c.ids[p],...c.ids._);ids.push(...c.ids.$);
  const o=await s.run({input:new T("int64",BigInt64Array.from(ids,BigInt),[1,ids.length]),input_lengths:new T("int64",[BigInt(ids.length)],[1]),scales:new T("float32",Float32Array.from(c.scales),[3])});
  return {pcm:Float32Array.from(o[s.outputNames[0]].data),rate:c.rate}}
let line=Promise.resolve();
onmessage=({data:d})=>{line=line.then(async()=>{try{
  if(d.load){if(d.load.includes("ears"))await ears();if(d.load.includes("voice"))await voice();postMessage({id:d.id,ok:true})}
  else if(d.hear)postMessage({id:d.id,text:await hear(d.hear)});
  else if(d.speak){const r=await speak(d.speak);postMessage({id:d.id,...r},[r.pcm.buffer])}
}catch(e){postMessage({id:d.id,error:String(e?.message||e)})}})};
}
