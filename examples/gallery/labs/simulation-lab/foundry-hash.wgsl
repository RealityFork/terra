// PCG RXS-M-XS, also used by the reference's particle initializer.
fn particleHash(seed: u32) -> f32 {
  let state = seed * 747796405u + 2891336453u;
  let scrambled = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return f32(scrambled ^ (scrambled >> 22u)) * 2.3283064365386963e-10;
}
