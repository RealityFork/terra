// World-space real SH basis; coefficients remain signed.
fn giSh9(n: vec3f) -> array<f32, 9> {
 let x=n.x;let y=n.y;let z=n.z;
 return array<f32,9>(0.2820947918,0.4886025119*y,0.4886025119*z,0.4886025119*x,
  1.0925484306*x*y,1.0925484306*y*z,0.3153915653*(3.0*z*z-1.0),
  1.0925484306*x*z,0.5462742153*(x*x-y*y));
}
fn giEvaluateIrradiance(coefficients:array<vec4f,9>, normal:vec3f)->vec3f {
 let basis=giSh9(normalize(normal));var irradiance=vec3f(0.0);
 for(var k=0u;k<9u;k++){irradiance+=coefficients[k].xyz*basis[k];}
 return max(irradiance,vec3f(0.0));
}
