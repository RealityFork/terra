import { createTerraStaticCollision } from '@realityfork/terra';
import { arena, heightAt } from './layout.ts';

const {minX,maxX,minZ,maxZ}=arena;
const walls=createTerraStaticCollision([
  minX,-1,minZ, maxX,-1,minZ, maxX,-1,maxZ, minX,-1,maxZ,
  minX,3,minZ, maxX,3,minZ, maxX,3,maxZ, minX,3,maxZ,
],[0,1,4,1,5,4, 1,2,5,2,6,5, 2,3,6,3,7,6, 3,0,7,0,4,7]);

export function moveGuard(body: Body, dt: number) {
  let dx=body.vx*dt, dz=body.vz*dt;
  for (let i=0;i<2 && Math.hypot(dx,dz)>1e-6;i++) {
    const {hit}=walls.sweepCapsule({
      feet:[body.x,heightAt(body.z),body.z], radius:body.radius, height:1.65, delta:[dx,0,dz],
    });
    const fraction=hit ? Math.max(0,hit.fraction-.002/Math.hypot(dx,dz)) : 1;
    body.x+=dx*fraction; body.z+=dz*fraction;
    if (!hit) break;
    const [nx,,nz]=hit.normal;
    const into=Math.min(0,dx*nx+dz*nz);
    dx=(dx-into*nx)*(1-fraction);
    dz=(dz-into*nz)*(1-fraction);
  }
  keepInArena(body,0);
}

export interface Body {
  x: number; z: number; vx: number; vz: number;
  lift: number; vy: number; yaw: number; spin: number;
  radius: number; inverseMass: number;
}
export const speed = (body: Body) => Math.hypot(body.vx, body.vz);

export function keepInArena(body: Body, restitution: number) {
  const x = Math.max(arena.minX + body.radius, Math.min(arena.maxX - body.radius, body.x));
  const z = Math.max(arena.minZ + body.radius, Math.min(arena.maxZ - body.radius, body.z));
  if (x !== body.x) { body.x = x; body.vx *= -restitution; }
  if (z !== body.z) { body.z = z; body.vz *= -restitution; }
}

export function makeBody(x: number, z: number, yaw: number, radius: number, mass: number): Body {
  return { x, z, yaw, radius, inverseMass: 1/mass, lift: 0, vx: 0, vz: 0, vy: 0, spin: 0 };
}

export function stepProp(body: Body, dt: number, rolling: boolean) {
  const friction = Math.exp(-(rolling ? .62 : 3.2) * dt);
  if (rolling && body.z > 5 && body.z < 17.5 && speed(body) > .035) body.vz -= .45 * dt;
  body.vx *= friction;
  body.vz *= friction;
  body.x += body.vx * dt;
  body.z += body.vz * dt;
  body.yaw += body.spin * dt;
  body.spin *= Math.exp(-2.3 * dt);
  body.vy -= 14 * dt;
  body.lift += body.vy * dt;
  if (body.lift < 0) {
    body.lift = 0;
    body.vy = body.vy < -.65 ? -body.vy * .24 : 0;
  }
  keepInArena(body, .43);
}

/** Resolve two plan-view circles and return the normal impact speed before the impulse. */
export function collide(a: Body, b: Body, restitution = .34) {
  const dx = b.x - a.x, dz = b.z - a.z;
  const radius = a.radius + b.radius;
  const squared = dx*dx + dz*dz;
  if (squared >= radius*radius) return 0;
  const distance = Math.sqrt(squared);
  const nx = distance > .0001 ? dx/distance : 1;
  const nz = distance > .0001 ? dz/distance : 0;
  const total = a.inverseMass + b.inverseMass;
  const overlap = (radius - distance) * .72 / total;
  a.x -= nx * overlap * a.inverseMass; a.z -= nz * overlap * a.inverseMass;
  b.x += nx * overlap * b.inverseMass; b.z += nz * overlap * b.inverseMass;
  const normalSpeed = (a.vx - b.vx)*nx + (a.vz - b.vz)*nz;
  if (normalSpeed <= 0) return 0;
  const impulse = (1+restitution)*normalSpeed / total;
  a.vx -= nx*impulse*a.inverseMass; a.vz -= nz*impulse*a.inverseMass;
  b.vx += nx*impulse*b.inverseMass; b.vz += nz*impulse*b.inverseMass;
  const turn = ((a.vx-b.vx)*nz - (a.vz-b.vz)*nx)*.25;
  a.spin += turn*a.inverseMass;
  b.spin -= turn*b.inverseMass;
  return normalSpeed;
}

export function bodyY(body: Body) { return heightAt(body.z) + body.lift; }
