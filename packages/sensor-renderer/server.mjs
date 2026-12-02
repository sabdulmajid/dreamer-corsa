import http from 'node:http';
import path from 'node:path';
import { readFile, realpath } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const here=path.dirname(fileURLToPath(import.meta.url));
const args=process.argv.slice(2);
const option=(name,fallback)=>{const i=args.indexOf(`--${name}`);return i<0?fallback:args[i+1];};
const assetRoot=path.resolve(option('asset-root','assets/tracks'));
const pages=new Map();
let browser;
let origin;
const log=(...values)=>console.error('[renderer]',...values);
const reply=(res,status,obj)=>{res.writeHead(status,{'content-type':'application/json'});res.end(JSON.stringify(obj));};
async function body(req) {
  let text='';
  for await (const chunk of req) {text+=chunk;if(text.length>2_000_000)throw new Error('Request too large');}
  return JSON.parse(text||'{}');
}
async function assetPath(relative) {
  const candidate=await realpath(path.resolve(assetRoot,relative));
  const root=await realpath(assetRoot);
  if (!candidate.startsWith(root+path.sep)) throw new Error('Asset path outside configured root');
  return candidate;
}
async function createPage(id) {
  const page=await browser.newPage({ viewport:{width:64,height:64} });
  page.on('pageerror',(e)=>log(id,e.message));
  await page.goto(origin+'/');
  await page.waitForFunction(()=>window.corsaSensorReady===true,{},{timeout:60000});
  const entry={page,chain:Promise.resolve()}; pages.set(id,entry);return entry;
}
const server=http.createServer(async(req,res)=>{
  try {
    const url=new URL(req.url,'http://localhost');
    if(req.method==='GET'&&url.pathname==='/health') return reply(res,200,{ok:Boolean(browser),environments:pages.size});
    if(req.method==='GET'&&url.pathname==='/asset') {
      const file=await assetPath(url.searchParams.get('path')??'');
      const bytes=await readFile(file);res.writeHead(200,{'content-type':'model/gltf-binary'});return res.end(bytes);
    }
    if(req.method==='GET'&&['/','/render.js','/render.js.map'].includes(url.pathname)) {
      const file=path.join(here,'dist',url.pathname==='/'?'index.html':url.pathname.slice(1));
      res.writeHead(200,{'content-type':url.pathname==='/'?'text/html':'application/javascript'});return res.end(await readFile(file));
    }
    if(req.method!=='POST')return reply(res,404,{ok:false,error:'Unknown endpoint'});
    const data=await body(req);const id=String(data.env_id??'default');
    if(url.pathname==='/close') {const entry=pages.get(id);if(entry){await entry.chain;await entry.page.close();pages.delete(id);}return reply(res,200,{ok:true});}
    if(!['/reset','/render'].includes(url.pathname))return reply(res,404,{ok:false,error:'Unknown endpoint'});
    let entry=pages.get(id);
    if(!entry)entry=await createPage(id);
    const execute=async()=>{
      if(url.pathname==='/reset') {
        if(data.track_glb_path) await assetPath(data.track_glb_path);
        const settings={width:data.width??64,height:data.height??64,fov:data.fov??90,track_url:data.track_glb_path?origin+'/asset?path='+encodeURIComponent(data.track_glb_path):null};
        return entry.page.evaluate((s)=>window.corsaSensor.reset(s),settings);
      }
      if(data.format&&data.format!=='rgb')throw new Error('Only raw RGB is currently supported');
      return entry.page.evaluate((s)=>window.corsaSensor.render(s),{state:data.state,view:data.view??'sensor'});
    };
    const task=entry.chain.then(execute);entry.chain=task.catch(()=>{});
    reply(res,200,{ok:true,...await task});
  } catch(error) {log(error.message);reply(res,400,{ok:false,error:error.message});}
});
await new Promise(resolve=>server.listen(Number(option('port','0')),'127.0.0.1',resolve));
origin=`http://127.0.0.1:${server.address().port}`;
const executable=process.env.CORSA_CHROME_PATH??(process.platform==='darwin'?'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome':undefined);
const launchArgs=process.env.CORSA_CHROME_ARGS?JSON.parse(process.env.CORSA_CHROME_ARGS):process.platform==='darwin'?['--enable-gpu','--use-angle=metal']:['--enable-gpu'];
try {
  browser=await chromium.launch({headless:true,...(executable?{executablePath:executable}:{}),args:launchArgs});
  if(!existsSync(path.join(here,'dist','render.js')))throw new Error('Run npm run build:renderer first');
  console.log(JSON.stringify({type:'ready',port:server.address().port,pid:process.pid}));
} catch(error) {log(error.message);server.close();await browser?.close();process.exitCode=1;}
let closing=false;
async function close(){if(closing)return;closing=true;await browser?.close();server.close(()=>process.exit(0));}
process.on('SIGTERM',close);process.on('SIGINT',close);
