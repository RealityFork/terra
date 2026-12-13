/**
 * Focused synthetic comparison: progressive current vs independent-restarts
 * current. This is not the unavailable historical before version.
 * Run: npx tsx tests/terra-progressive-lod.bench.ts
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import os from 'node:os';
import ts from 'typescript';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { AttributeAwareWorkBudget, createAttributeAwareSimplifierSession, simplifyAttributeAwareMesh, type AttributeAwareMeshInput } from '../src/terra/geometry/mesh-simplify-attributes.ts';
import { createAttributeAwareLodFixture } from './terra-attribute-aware-lod-gpu.browser.ts';

const prepPath=resolve('src/terra/geometry/attribute-aware-lod-preparation.ts');
const prepSource=readFileSync(prepPath,'utf8');
const needle='      result = session.snapshot(target);';
if(prepSource.split(needle).length!==2) throw new Error('Benchmark seam changed; refuse to compare');
const restartSource=prepSource.replace(needle,
  '      session = createAttributeAwareSimplifierSession(input, workBudget);\n      result = session.snapshot(target);');
// Compile an isolated copy of the current production preparation function.
// Only the line above changes: each target restarts the same current session;
// validation, source snapshot, bounds, ordering, diagnostics and limits match.
const require=createRequire(import.meta.url);
const Module=require('node:module');
const temporaryModule=new Module(prepPath);
temporaryModule.filename=prepPath;
temporaryModule.paths=Module._nodeModulePaths(dirname(prepPath));
temporaryModule._compile(ts.transpileModule(restartSource,{compilerOptions:{
  module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022,
}}).outputText,prepPath);
const restart=temporaryModule.exports.prepareAttributeAwareLods as typeof prepareAttributeAwareLods;
const hash=(v:Uint8Array|string)=>createHash('sha256').update(v).digest('hex');

function grid(n:number):AttributeAwareMeshInput {
 const positions=new Float32Array(n*n*3),normals=new Float32Array(n*n*3),indices:number[]=[];
 for(let y=0;y<n;y++)for(let x=0;x<n;x++){
  const i=y*n+x;positions[i*3]=x;positions[i*3+1]=y;normals[i*3+2]=1;
  if(x<n-1&&y<n-1){const a=i;indices.push(a,a+1,a+n+1,a,a+n+1,a+n);}
 }
 return {positions,indices:new Uint32Array(indices),attributes:{NORMAL:normals}};
}
function inputHash(input:AttributeAwareMeshInput):string {
 const h=createHash('sha256');
 const add=(a:Float32Array|Uint32Array)=>h.update(Buffer.from(a.buffer,a.byteOffset,a.byteLength));
 add(input.positions);add(input.indices);
 for(const [name,value] of Object.entries(input.attributes).sort(([a],[b])=>a.localeCompare(b))){
  h.update(name);if(value)add(value);
 }
 return h.digest('hex');
}
class CountBudget extends AttributeAwareWorkBudget {
 total=0;
 override charge(units:number){super.charge(units);this.total+=units;}
}
const stats=(xs:number[])=>{
 const a=[...xs].sort((x,y)=>x-y),q=(p:number)=>{const i=(a.length-1)*p,lo=Math.floor(i),hi=Math.ceil(i);return a[lo]!+(a[hi]!-a[lo]!)*(i-lo);};
 return {median:q(.5),p10:q(.1),p90:q(.9)};
};
const samples=[
 {name:'flat-grid-51',input:grid(51)},
 {name:'curved-two-chart-seam-32',input:createAttributeAwareLodFixture(32).input},
];
const results=[];
let seed=0x5eed1234;
for(const sample of samples){
 const triangles=sample.input.indices.length/3,targets=[.95,.8,.5,.25].map(f=>Math.max(1,Math.floor(triangles*f)));
 const options={targetTriangleCounts:targets};
 const a=prepareAttributeAwareLods(sample.input,options),b=restart(sample.input,options);
 assert.deepStrictEqual(a,b,'complete levels, attributes, bounds and diagnostics differ');
 const session=createAttributeAwareSimplifierSession(sample.input);
 for(const target of [triangles,...targets]){
  assert.deepStrictEqual(session.snapshot(target),simplifyAttributeAwareMesh(sample.input,{targetTriangleCount:target}),
    'full simplifier output including source representative remap differs');
 }
 // Keep independent fresh calls; alternate pair order with deterministic PRNG.
 for(let i=0;i<3;i++){prepareAttributeAwareLods(sample.input,options);restart(sample.input,options);}
 const raw:{pair:number;order:string;progressive:{wallMs:number;cpuMs:number};restarts:{wallMs:number;cpuMs:number}}[]=[];
 const measure=(fn:typeof prepareAttributeAwareLods)=>{
  const c=process.cpuUsage(),start=performance.now();
  const result=fn(sample.input,options);
  const wallMs=performance.now()-start,used=process.cpuUsage(c);
  if(result.status!==a.status || result.levels.length!==a.levels.length) throw new Error('Measured outcome changed');
  return {wallMs,cpuMs:(used.user+used.system)/1000};
 };
 for(let pair=0;pair<10;pair++){
  seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;
  const order=(seed>>>0)&1;
  let progressive:{wallMs:number;cpuMs:number},restarts:{wallMs:number;cpuMs:number};
  if(order){progressive=measure(prepareAttributeAwareLods);restarts=measure(restart);}
  else {restarts=measure(restart);progressive=measure(prepareAttributeAwareLods);}
  raw.push({pair,order:order?'progressive-restarts':'restarts-progressive',progressive,restarts});
 }
 const pa=new CountBudget(),pb=new CountBudget();
 const countedA=prepareAttributeAwareLods(sample.input,{...options,workBudget:pa});
 const countedB=restart(sample.input,{...options,workBudget:pb});
 assert.deepStrictEqual(countedA,countedB,'counted output mismatch');
 results.push({name:sample.name,classification:'synthetic',inputSha256:inputHash(sample.input),
  vertices:sample.input.positions.length/3,triangles,attributes:Object.keys(sample.input.attributes).sort(),targets,
  status:a.status,outputTriangles:a.levels.map(l=>l.triangleCount),parity:'exact',
  chargedUnits:{progressive:pa.total,restarts:pb.total,measurement:'separate instrumented runs'},
  wallMs:{progressive:stats(raw.map(v=>v.progressive.wallMs)),restarts:stats(raw.map(v=>v.restarts.wallMs))},
  cpuMs:{progressive:stats(raw.map(v=>v.progressive.cpuMs)),restarts:stats(raw.map(v=>v.restarts.cpuMs))},raw});
}
console.log(JSON.stringify({comparison:'progressive current vs independent-restarts current; not historical before/after',
 config:{node:process.version,platform:process.platform,arch:process.arch,osRelease:os.release(),
  cpu:os.cpus()[0]?.model,logicalCpus:os.cpus().length,
  // Loader arguments include workstation paths. Record only the Node option names.
  nodeFlags:process.execArgv.map(arg => arg.split('=', 1)[0]).filter(flag => /^--[a-z][a-z0-9-]*$/.test(flag)),
  budget:80000000,warmupPairs:3,measuredPairs:10,orderSeed:'0x5eed1234',
  timing:'performance.now wall; process.cpuUsage user+system; single process, paired sequential calls; excludes parse and module loading',
  sourceHashes:{preparation:hash(prepSource),simplifier:hash(readFileSync('src/terra/geometry/mesh-simplify-attributes.ts')),
   benchmark:hash(readFileSync('tests/terra-progressive-lod.bench.ts'))}},
 results},null,2));
