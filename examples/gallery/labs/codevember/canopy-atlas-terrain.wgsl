const atlasHalfSpan = 9216.0;

fn riverX(z: f32) -> f32 {
  return 263.0*sin(z*.00168)+91.0*sin(z*.00426+1.06);
}

fn riverDistance(xz: vec2<f32>) -> f32 {
  return abs(xz.x-riverX(xz.y))-(45.0+27.0*noise(vec3<f32>(xz.y*.00183,4.0,2.0)));
}

fn stoneHeight(xz: vec2<f32>, bank: f32) -> f32 {
  let p = vec3<f32>(xz.x,.0,xz.y);
  let hills = noise(p*vec3<f32>(.0027,1.0,.0019)+vec3<f32>(.91,4.7,1.4));
  let ridge = 1.0-abs(2.0*noise(p*.0043+vec3<f32>(9.6,4.32,.3))-1.0);
  let mass = 44.0+hills*hills*285.0+ridge*ridge*69.0+noise(p*.012+7.2)*29.0;
  let slope = smoothstep(11.0,310.0,bank);
  let ledge = smoothstep(.10,.86,hills)*17.0*noise(p*.037+2.17);
  return mix(-12.0,mass+ledge,slope)+max(0.0,bank)*.07;
}

fn canopyCover(xz: vec2<f32>, bank: f32, ground: f32) -> f32 {
  let p = vec3<f32>(xz.x,2.55,xz.y);
  let isolation = smoothstep(35.0,89.0,bank);
  let bare = smoothstep(.47,.78,noise(p*.0058+4.83)+smoothstep(165.0,285.0,ground)*.19);
  return isolation*(1.0-.95*bare);
}

fn crownShape(xz: vec2<f32>) -> f32 {
  var top = .0;
  for (var i = 0u; i < 2u; i++) {
    let offset = f32(i)*.5;
    let q = xz/10.5+offset;
    let index = floor(q);
    let a = hash(vec3<f32>(index.x,5.0+f32(i),index.y));
    let b = hash(vec3<f32>(index.x,9.0+f32(i),index.y));
    let d = fract(q)-vec2<f32>(.35+a*.30,.35+b*.30);
    let scale = mix(.43,.69,a);
    let cover = max(0.0,1.0-dot(d,d)/(scale*scale));
    top = max(top,sqrt(cover)*(7.0+15.0*b));
  }
  let crownTexture = 1.0+noise(vec3<f32>(xz.x*.37,1,xz.y*.37))*2.6;
  return top+crownTexture;
}

fn field(p: vec2<f32>) -> f32 {
  let bank = riverDistance(p);
  let height = stoneHeight(p,bank);
  return height+crownShape(p)*canopyCover(p,bank,height);
}
