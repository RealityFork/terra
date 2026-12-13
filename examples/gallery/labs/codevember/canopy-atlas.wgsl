fn sunlight() -> f32 {
  return smoothstep(-.20,.22,view.light.y);
}

fn skyColor(d: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
  let day = sunlight();
  let orange = .72*exp(-abs(view.light.y)*5.4);
  let horizon = mix(vec3<f32>(.026,.068,.143),vec3<f32>(.47,.72,1.00),day)+vec3<f32>(.67,.26,.059)*orange;
  let zenith = mix(vec3<f32>(.006,.014,.046),vec3<f32>(.109,.32,.64),day);
  let glow = max(dot(d,sun),0.0);
  var color = mix(horizon,zenith,pow(smoothstep(-.07,.67,d.y),.55));
  color += vec3<f32>(.50,.31,.16)*pow(glow,9.0)*(.32+orange);
  color += vec3<f32>(4.1,2.4,1.2)*smoothstep(.99945,.99994,glow)*smoothstep(-.13,.065,view.light.y);
  let starCell = floor(d*370.0);
  let stars = smoothstep(.996,.999,hash(starCell))*.32*(1.0-day)*smoothstep(.0,.32,d.y);
  return color+stars;
}

fn cloudSky(origin: vec3<f32>, direction: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
  var color = skyColor(direction,sun);
  if (direction.y > .012) {
    let t = (1020.0-origin.y)/direction.y;
    if (t > 0.0) {
      let q = (origin+direction*t)*vec3<f32>(.00138,.002,.00138)+vec3<f32>(view.eyeTime.w*.011,0,0);
      let vapor = smoothNoise(q);
      let cover = smoothstep(.48,.68,vapor)*smoothstep(.052,.20,direction.y);
      let sunTint = mix(vec3<f32>(.11,.15,.26),vec3<f32>(.91,.91,.88),sunlight());
      let underside = sunTint*(.62+.36*smoothstep(.6,.79,vapor))+vec3<f32>(.35,.135,.041)*exp(-abs(view.light.y)*7.0);
      color = mix(color,underside,cover*.78);
    }
  }
  return color;
}

@group(0) @binding(1) var<storage,read> terrainHeight: array<f32>;
@group(0) @binding(2) var<storage,read_write> terrainBake: array<f32>;
const gridSide = gridCells+1u;
const gridVertices = gridSide*gridSide;

fn groundPoint(i: vec2<u32>, level: u32) -> vec2<f32> {
  return view.a.xy+(vec2<f32>(i)-f32(gridCells)*.5)*(gridStep*f32(1u<<level));
}

fn vertexHeight(p: vec2<f32>) -> f32 {
  let bank = riverDistance(p);
  let rock = stoneHeight(p,bank);
  let distance = length(p-view.a.xy);
  let near = 1.0-smoothstep(690.0,2120.0,distance);
  let forest = canopyCover(p,bank,rock);
  if (near==0.0) { return rock+forest*13.0; }
  return rock+forest*mix(13.0,crownShape(p),near);
}

@compute @workgroup_size(8,8)
fn bakeTerrain(@builtin(global_invocation_id) id: vec3<u32>) {
  if (any(id.xy>=vec2<u32>(gridSide))) { return; }
  let innerStart = vec2<u32>(gridCells/4u);
  let innerEnd = vec2<u32>(gridCells)-innerStart;
  if (id.z!=0u && all(id.xy>innerStart) && all(id.xy<innerEnd)) { return; }
  let step = gridStep*f32(1u<<id.z);
  let p = groundPoint(id.xy,id.z);
  var height: f32;
  // The odd boundary vertex sits on the matching coarse edge. The
  // even vertices coincide with the next ring's inner edge.
  if ((id.y==0u || id.y==gridCells) && (id.x&1u)!=0u) {
    let offset = vec2<f32>(step,0);
    height = .5*(vertexHeight(p-offset)+vertexHeight(p+offset));
  } else if ((id.x==0u || id.x==gridCells) && (id.y&1u)!=0u) {
    let offset = vec2<f32>(0,step);
    height = .5*(vertexHeight(p-offset)+vertexHeight(p+offset));
  } else {
    height = vertexHeight(p);
  }
  terrainBake[id.z*gridVertices+id.y*gridSide+id.x] = height;
}

fn projectLandscape(p: vec3<f32>) -> vec4<f32> {
  let rel = p-view.eyeTime.xyz;
  let depth = dot(rel,view.forwardFov.xyz);
  let x = dot(rel,view.rightAspect.xyz)/(view.forwardFov.w*view.rightAspect.w);
  let y = dot(rel,view.upHeight.xyz)/view.forwardFov.w;
  let near = .15;
  let far = 9220.0;
  let scale = far/(far-near);
  return vec4<f32>(x,y,depth*scale-near*scale,depth);
}

struct LandscapeVertex {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
}

@vertex fn terrainVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) level: u32) -> LandscapeVertex {
  let p = groundPoint(vec2<u32>(vertex%gridSide,vertex/gridSide),level);
  let world = vec3<f32>(p.x,terrainHeight[level*gridVertices+vertex],p.y);
  return LandscapeVertex(projectLandscape(world),world);
}

@vertex fn riverVertex(@builtin(vertex_index) vertex: u32) -> LandscapeVertex {
  let z = (f32(vertex/2u)/riverSegments*2.0-1.0)*atlasHalfSpan;
  let bank = 67.0+27.0*noise(vec3<f32>(z*.00183,4.0,2.0));
  let x = riverX(z)+select(-bank,bank,(vertex&1u)!=0u);
  let world = vec3<f32>(x,0.0,z);
  return LandscapeVertex(projectLandscape(world),world);
}

fn landNormal(p: vec2<f32>, distance: f32) -> vec3<f32> {
  let s = max(1.13,distance*.00175);
  let e = vec2<f32>(s,0);
  return normalize(vec3<f32>(field(p-e.xy)-field(p+e.xy),s*2.0,field(p-e.yx)-field(p+e.yx)));
}

fn waterNormal(p: vec2<f32>) -> vec3<f32> {
  let time = view.eyeTime.w;
  let warp = noise(vec3<f32>(p.x*.029, time*.14, p.y*.029))*4.6;
  let n = sin(dot(p,vec2<f32>(.11,.16))+time*1.5+warp)*.044+sin(dot(p,vec2<f32>(.36,-.27))-time*1.81)*.020;
  let m = cos(dot(p,vec2<f32>(.15,-.17))-time*1.4-warp)*.036+sin(dot(p,vec2<f32>(-.17,.45))+time*1.49)*.018;
  return normalize(vec3<f32>(n,1.0,m));
}

fn atmosphericTerrain(color: vec3<f32>, p: vec3<f32>, d: vec3<f32>, t: f32, sun: vec3<f32>, shadeColor: vec3<f32>) -> vec3<f32> {
  let viewSun = pow(max(0.0,dot(d,sun)),4.0);
  let mist = 1.0-exp(-max(0.0,t-275.0)*(.000205+.00028*exp(-p.y*.012)));
  let aerial = mix(shadeColor,skyColor(vec3<f32>(d.x,.025,d.z),sun),.44+.23*viewSun);
  let landscape = mix(color,aerial,mist);
  let distant = smoothstep(3300.0,5900.0,t);
  if (distant==0.0) { return landscape; }
  return mix(landscape,cloudSky(view.eyeTime.xyz,d,sun),distant);
}

@fragment fn terrainColor(in: LandscapeVertex) -> @location(0) vec4<f32> {
  let p = in.world;
  let toPoint = p-view.eyeTime.xyz;
  let distance = length(toPoint);
  let d = toPoint/max(.001,distance);
  let sun = normalize(view.light.xyz);
  let light = sunlight();
  let shade = mix(vec3<f32>(.038,.096,.145),vec3<f32>(.26,.42,.47),light);
  if (distance>5900.0) { return vec4<f32>(cloudSky(view.eyeTime.xyz,d,sun),1.0); }
  let bank = riverDistance(p.xz);
  let bottom = stoneHeight(p.xz,bank);
  let n = landNormal(p.xz,distance);
  let steep = 1.0-smoothstep(.22,.67,n.y);
  let mineral = noise(p*vec3<f32>(.052,.091,.046));
  let canopy = canopyCover(p.xz,bank,bottom)*crownShape(p.xz);
  let foliage = smoothstep(2.6,13.0,canopy);
  let moss = mix(vec3<f32>(.044,.115,.039),vec3<f32>(.112,.272,.073),smoothNoise(p*.083));
  let forest = mix(vec3<f32>(.012,.082,.038),vec3<f32>(.063,.232,.112),smoothNoise(p*.15));
  let stone = mix(vec3<f32>(.23,.205,.156),vec3<f32>(.54,.46,.35),mineral);
  let base = mix(mix(moss,stone,steep*.7),forest,foliage);
  let sunColor = vec3<f32>(1.36,1.20,.82)*light+vec3<f32>(1.24,.56,.22)*exp(-abs(view.light.y)*6.0);
  let facing = max(.0,dot(n,sun));
  let shadow = field(p.xz+sun.xz*62.0)-(bottom+canopy);
  let visibility = smoothstep(-8.0,8.0,sun.y*62.0-shadow);
  let direct = base*(shade*(.37+.60*max(0.0,n.y))+sunColor*facing*visibility);
  let lightThroughLeaves = forest*foliage*.42*light*pow(max(.0,dot(d,sun)),5.0);
  return vec4<f32>(atmosphericTerrain(direct+lightThroughLeaves,p,d,distance,sun,shade),1.0);
}

@fragment fn riverColor(in: LandscapeVertex) -> @location(0) vec4<f32> {
  let p = in.world;
  let toPoint = p-view.eyeTime.xyz;
  let distance = length(toPoint);
  let d = toPoint/max(.001,distance);
  let sun = normalize(view.light.xyz);
  let light = sunlight();
  let shade = mix(vec3<f32>(.038,.096,.145),vec3<f32>(.26,.42,.47),light);
  if (distance>5900.0) { return vec4<f32>(cloudSky(view.eyeTime.xyz,d,sun),1.0); }
  let n = waterNormal(p.xz);
  let reflected = reflect(d,n);
  let fresnel = pow(1.0-max(.0,dot(-d,n)),5.0);
  let depth = smoothstep(-23.0,30.0,-riverDistance(p.xz));
  let body = mix(vec3<f32>(.112,.19,.099),vec3<f32>(.019,.14,.151),depth)*(.40+.65*light);
  let skyReflection = cloudSky(p,reflected,sun);
  let glint = vec3<f32>(1.67,.97,.42)*pow(max(0.0,dot(reflected,sun)),330.0);
  let water = mix(body,skyReflection,.20+fresnel*.78)+glint;
  return vec4<f32>(atmosphericTerrain(water,p,d,distance,sun,shade),1.0);
}

fn continent(p: vec3<f32>) -> f32 {
  let bend = vec3<f32>(noise(p*2.4+7.3),noise(p*2.8+2.4),noise(p*2.6+9.8))-.5;
  let n = smoothNoise((p+bend*.46)*3.0+vec3<f32>(1.1,3.7,4.15));
  return n+.105*noise(p*18.0+5.9)-.518;
}

fn orbitColor(o: vec3<f32>, d: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
  let stars = hash(floor(d*1100.0));
  var result = vec3<f32>(.004,.011,.025)+smoothstep(.998,.9997,stars)*vec3<f32>(.48,.62,.89);
  let entry = sphereHit(o,d,1.055);
  let core = sphereHit(o,d,1.0);
  let cloud = sphereHit(o,d,1.019);
  if (entry.y < 0.0) { return result; }
  if (core.x > 0.0) {
    let p = normalize(o+d*core.x);
    let land = continent(p);
    let lighting = max(0.0,dot(p,sun));
    let biome = smoothNoise(p*26.0+2.8);
    let shore = smoothstep(-.005,.025,land);
    let highlands = smoothstep(.065,.206,land)*smoothstep(.35,.72,biome);
    let ice = smoothstep(.74,.97,abs(p.y)+biome*.20);
    let forest = mix(vec3<f32>(.029,.168,.072),vec3<f32>(.117,.280,.096),biome);
    let rock = mix(forest,vec3<f32>(.34,.27,.17),highlands);
    let ocean = mix(vec3<f32>(.009,.036,.111),vec3<f32>(.014,.308,.283),smoothstep(-.073,.001,land));
    let albedo = mix(mix(ocean,rock,shore),vec3<f32>(.73,.82,.91),ice);
    let glint = pow(max(dot(reflect(d,p),sun),.0),148.0)*(1.0-shore);
    result = albedo*(.105+lighting*1.43)+glint*vec3<f32>(.85,.96,1.12)*1.4;
  }
  if (cloud.x >= 0.0) {
    let p = normalize(o+d*cloud.x);
    let swirl = p+vec3<f32>(sin(p.y*7.0+view.eyeTime.w*.019)*.13,0,cos(p.z*6.0)*.11);
    let bands = smoothNoise(swirl*11.9+3.1)+.14*noise(swirl*45.0);
    let coverage = smoothstep(.58,.74,bands)*.79;
    let cloudColor = vec3<f32>(.87,.92,1.0)*(.13+1.16*max(.0,dot(p,sun)));
    result = mix(result,cloudColor,coverage);
  }
  let p = normalize(o+d*max(0.0,entry.x));
  let angle = max(.0,dot(p,-d));
  let dayEdge = smoothstep(-.47,.39,dot(p,sun));
  let haze = (1.0-exp(-max(0.0,min(entry.y,select(entry.y,core.x,core.x>0))-entry.x)*3.0));
  return result+vec3<f32>(.15,.47,1.08)*pow(1.0-angle,2.2)*dayEdge*haze*.64;
}

@fragment fn sceneColor(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
  let d = rayDirection(pixel.xy);
  let sun = normalize(view.light.xyz);
  if (view.light.w>.5) { return vec4<f32>(orbitColor(view.eyeTime.xyz,d,sun),1.0); }
  return vec4<f32>(cloudSky(view.eyeTime.xyz,d,sun),1.0);
}
