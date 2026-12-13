import { createTerraEcsWorld, defineTerraComponent, type TerraEntity } from '@realityfork/terra/ecs';
import type { App, Scope } from '@realityfork/terra/runtime';
import { TERRA_CROWD_PHASES } from '@realityfork/terra/render';
import { duration, gate, props, waves } from './layout.ts';
import { bodyY, collide, keepInArena, makeBody, moveGuard, speed, stepProp, type Body } from './physics.ts';

export type Controls = { x: number; z: number; aimX: number; aimZ: number; hasAim: boolean; charge: boolean };
export type Outcome = 'playing' | 'won' | 'lost';
export type Impact = { kind: 'charge' | 'hit' | 'break' | 'shard'; x: number; y: number; z: number; yaw: number; size: number };

interface Raider { scale: number; pace: number; phase: number; lane: number; dead: number; tint: number }
interface Prop { kind: 'cart' | 'crate'; health: number; index: number }

export const Position = defineTerraComponent<Body>('Position and velocity');
export const Enemy = defineTerraComponent<Raider>('Raider');
export const Obstacle = defineTerraComponent<Prop>('Siege prop');
const Guard = defineTerraComponent<{ cooldown: number; charge: number }>('Gatekeeper');
// A fixed-size spatial grid gives local separation queries even in dense waves.
const cols = 19, rows = 23, cell = 1.5;
const cooldownSeconds = 1.58;
const chargeSeconds = .56;
const arenaCell = (v: number, offset: number, length: number) => Math.max(0, Math.min(length-1, Math.floor((v+offset)/cell)));
const turnTo = (angle: number, target: number, speed: number) =>
  angle + Math.atan2(Math.sin(target-angle),Math.cos(target-angle)) * speed;

export function createSession(options: {
  app: App; scope: Scope; controls: Controls; onImpact: (impact: Impact) => void;
}) {
  const { app, scope, controls, onImpact } = options;
  const world = scope.own(createTerraEcsWorld(), value => value.dispose());
  const hero = world.createEntity();
  const player = makeBody(props[0].x, -4.15, 0, .58, 2.4);
  const guard = { cooldown: 0, charge: 0 };
  world.set(hero,Position,player);
  world.set(hero,Guard,guard);

  for (const [index, prop] of props.entries()) {
    const entity = world.createEntity();
    world.set(entity, Position, makeBody(prop.x, prop.z, prop.yaw, prop.kind === 'cart' ? .80 : .52, prop.kind === 'cart' ? 2.6 : 1));
    world.set(entity, Obstacle, { kind: prop.kind, health: prop.kind === 'cart' ? Infinity : 1, index });
  }

  const heads = new Int16Array(cols*rows);
  const raiders: Body[] = [];
  const links: number[] = [];
  const serials: number[] = [0,0,0];
  let seed = 0x51ca19;
  const random = () => {
    seed = (Math.imul(seed,1664525)+1013904223)>>>0;
    return seed/4294967296;
  };
  const stats = { time: 0, wave: 1, integrity: gate.health, alive: 0, peak: 0, defeated: 0,
    cartHits: 0, spawned: 0, chargeFill: 1, outcome: 'playing' as Outcome };
  let nextSpawn = 0, headingX = 0, headingZ = 1, shake = 0, trail = 0;
  const emit = (kind: Impact['kind'], body: Body, size = 1) =>
    onImpact({ kind, x:body.x, y:bodyY(body), z:body.z, yaw:body.yaw, size });

  function spawn(waveIndex: number, first: number, count: number) {
    const wave = waves[waveIndex]!;
    const entrance = wave.entrances[Math.floor(first / wave.formation) % wave.entrances.length]!;
    for (let i=0;i<count;i++) {
      const id = world.createEntity();
      const side = (i - (count-1)*.5)*.67 + (random()-.5)*.38;
      const x = entrance === 0 ? side + (random()-.5)*7.0 : entrance*(12.3-random()*.42);
      const z = entrance === 0 ? 16.2+random()*.55 : 4.9+side + random()*2.35;
      world.set(id, Position, makeBody(x,z,Math.atan2(-x,-12-z),.30, .69));
      world.set(id, Enemy, { scale: .90 + random()*.37, pace: 3 + random()*.88, phase: Math.floor(random()*TERRA_CROWD_PHASES),
        lane: (random()-.5)*4.0, dead: 0, tint: random() });
      stats.spawned++;
    }
    return undefined;
  }

  function wavesAtTime() {
    const waveIndex = stats.time >= waves[2].starts ? 2 : stats.time >= waves[1].starts ? 1 : 0;
    const wave = waves[waveIndex]!;
    if (stats.wave !== waveIndex+1) { stats.wave = waveIndex+1; nextSpawn = stats.time; }
    const serial = serials[waveIndex]!;
    if (stats.time >= nextSpawn && serial < wave.count) {
      const count = Math.min(wave.count-serial,wave.formation);
      serials[waveIndex] = serial+count;
      nextSpawn += wave.every;
      app.command(scope, () => spawn(waveIndex,serial,count));
    }
  }

  function playerStep(dt: number) {
    const directionX = controls.hasAim ? controls.aimX - player.x : controls.x;
    const directionZ = controls.hasAim ? controls.aimZ - player.z : controls.z;
    const length = Math.hypot(directionX,directionZ);
    guard.cooldown = Math.max(0, guard.cooldown-dt);
    if (guard.charge <= 0 && length > .16) player.yaw = turnTo(player.yaw,Math.atan2(directionX,directionZ),Math.min(1,dt*28));
    if (controls.charge && guard.cooldown === 0) {
      guard.charge = chargeSeconds;
      guard.cooldown = cooldownSeconds;
      headingX = length > .16 ? directionX / length : Math.sin(player.yaw);
      headingZ = length > .16 ? directionZ / length : Math.cos(player.yaw);
      player.yaw = Math.atan2(headingX,headingZ);
      shake = .20;
      trail = 0;
      emit('charge',player,1.3);
    }
    controls.charge = false;
    const charging = guard.charge > 0;
    if (charging) {
      const impulse = 15 + 5.5 * guard.charge/chargeSeconds;
      player.vx = headingX*impulse; player.vz = headingZ*impulse;
      guard.charge -= dt;
      trail += dt;
      if (trail >= .055) { emit('hit',player,.57); trail = 0; }
    } else {
      const moveLength = Math.max(1,Math.hypot(controls.x,controls.z));
      const lerp = Math.min(1,dt*15);
      player.vx += (controls.x * 6.25 / moveLength-player.vx)*lerp;
      player.vz += (controls.z * 6.25 / moveLength-player.vz)*lerp;
    }
    moveGuard(player,dt);
    stats.chargeFill = 1 - guard.cooldown/cooldownSeconds;
    return charging;
  }

  function knockout(body: Body, raider: Raider, x: number,z: number, strength: number, byProp: boolean) {
    raider.dead = .38 + random()*.12;
    body.vx = x*strength; body.vz = z*strength;
    body.vy = 3.25 + random()*2.4; body.spin = (random()-.5)*13;
    body.yaw = Math.atan2(x,z);
    stats.defeated++;
    if (byProp) stats.cartHits++;
  }

  function step(dt: number) {
    if (stats.outcome !== 'playing') return;
    stats.time = Math.min(duration,stats.time+dt);
    shake *= Math.exp(-8*dt);
    wavesAtTime();
    const charging = playerStep(dt);
    const actors = world.query(Enemy,Position);
    const activeProps = world.query(Obstacle,Position);
    const destroyed: TerraEntity[] = [];
    let dashHits = 0, gateAttackers = 0, alive = 0, shards = 0, bodyImpacts = 0;
    heads.fill(-1); raiders.length = 0; links.length = 0;
    for (const entity of actors) {
      const body = world.get(entity,Position)!;
      if (world.get(entity,Enemy)!.dead > 0) continue;
      const offset = arenaCell(body.z,15,rows)*cols+arenaCell(body.x,14,cols);
      links.push(heads[offset]!);
      heads[offset] = raiders.length;
      raiders.push(body);
    }

    for (const id of activeProps) {
      const body = world.get(id,Position)!;
      const prop = world.get(id,Obstacle)!;
      stepProp(body,dt,prop.kind==='cart');
      const a = body.x-player.x, b = body.z-player.z;
      if (charging && a*a+b*b < (body.radius+1.05)**2) {
        const force = prop.kind==='cart' ? 24 : 10;
        const push = Math.max(0,force - (body.vx*headingX+body.vz*headingZ));
        body.vx += headingX*push; body.vz += headingZ*push;
        body.spin += (a*headingZ-b*headingX)*1.3;
        if (push > 4) { body.vy = 1.4; emit('hit',body,1); }
        if (prop.kind==='crate') prop.health = 0;
      } else {
        collide(player,body,.12);
      }
    }
    for (let i=0;i<activeProps.length;i++) {
      const ia = activeProps[i]!;
      const a = world.get(ia, Position)!, pa = world.get(ia,Obstacle)!;
      for (let j=i+1;j<activeProps.length;j++) {
        const ib = activeProps[j]!;
        const b = world.get(ib,Position)!, pb = world.get(ib,Obstacle)!;
        const hit = collide(a,b);
        if (hit > 3.55) {
          if (pa.kind==='crate') pa.health = 0;
          if (pb.kind==='crate') pb.health = 0;
          emit('hit', b,.85);
          b.vy = Math.min(2,hit*.16);
        }
      }
    }

    for (const entity of actors) {
      const e = world.get(entity,Enemy)!, body = world.get(entity,Position)!;
      if (e.dead > 0) {
        e.dead -= dt;
        body.x += body.vx*dt; body.z += body.vz*dt;
        body.yaw += body.spin*dt; body.vy -= dt*16;
        body.lift = Math.max(0,body.lift+body.vy*dt);
        keepInArena(body,.38);
        if (e.dead <= 0) {
          if (shards++ < 12) emit('shard',body,e.scale);
          destroyed.push(entity);
        }
        continue;
      }
      alive++;
      const dx = body.x-player.x, dz = body.z-player.z;
      const front = dx*headingX + dz*headingZ;
      if (charging && front > -1.05 && dx*dx+dz*dz < 2.12**2) {
        const len = Math.max(.3,Math.hypot(dx,dz));
        knockout(body,e,headingX*.78+dx/len*.36,headingZ*.78+dz/len*.36,8.5,false);
        dashHits++; alive--; continue;
      }
      let crushed = false;
      for (const id of activeProps) {
        const prop = world.get(id,Position)!;
        const force = speed(prop);
        if (Math.abs(prop.x-body.x)>prop.radius+.44 || Math.abs(prop.z-body.z)>prop.radius+.44) continue;
        const hit = collide(prop,body,.27);
        if (force > 5.1 && hit > 3.5) {
          knockout(body,e,(body.x-prop.x)*.5 + prop.vx/force*.88,(body.z-prop.z)*.5 + prop.vz/force*.88,7.5,true);
          if (bodyImpacts++ < 5) emit('hit',body,.83);
          crushed = true; alive--; break;
        }
      }
      if (crushed) continue;

      const atGate = body.z <= gate.z + .38 && Math.abs(body.x) < gate.width*.55;
      if (atGate) gateAttackers++;
      let sx = 0, sz = 0;
      const ix=arenaCell(body.x,14,cols), iz=arenaCell(body.z,15,rows);
      let neighbours = 0;
      for(let z=Math.max(0,iz-1); z<=Math.min(rows-1,iz+1); z++) {
        for(let x=Math.max(0,ix-1); x<=Math.min(cols-1,ix+1); x++) {
          let entry = heads[z*cols+x]!;
          for(let checks=0; entry>=0 && checks<9; checks++) {
            const other = raiders[entry]!;
            entry = links[entry]!;
            if(other===body) continue;
            const x0=body.x-other.x, z0=body.z-other.z, d=x0*x0+z0*z0;
            if(d>1.0 || d<.00001) continue;
            const r=(1-Math.sqrt(d))/Math.sqrt(d);
            sx+=x0*r; sz+=z0*r; neighbours++;
          }
        }
      }
      const funnel = Math.max(0,Math.min(1,(body.z+10)*.13));
      const tx = e.lane*(1+funnel*.8), tz = gate.z - .28;
      const ax = tx-body.x, az=tz-body.z, distance = Math.max(.10,Math.hypot(ax,az));
      const norm = Math.max(1,neighbours*.44);
      const pace = atGate ? Math.min(e.pace,distance*2.8) : e.pace;
      body.vx += (ax/distance*pace + sx/norm*3.7 - body.vx)*Math.min(1,dt*9.5);
      body.vz += (az/distance*pace + sz/norm*3.7 - body.vz)*Math.min(1,dt*9.5);
      const playerDistance = dx*dx+dz*dz;
      if (!charging && playerDistance < .82 && playerDistance > .00001) {
        body.vx += dx*1.75; body.vz += dz*1.75;
      }
      body.x += body.vx*dt; body.z += body.vz*dt;
      if (speed(body)>.25) body.yaw = turnTo(body.yaw,Math.atan2(body.vx,body.vz),Math.min(1,dt*12));
      keepInArena(body,0);
    }

    for (const id of activeProps) {
      const prop = world.get(id,Obstacle)!;
      if (prop.health > 0) continue;
      const body = world.get(id,Position)!;
      emit('break',body,1.28);
      for (const entity of actors) {
        const enemy = world.get(entity,Enemy)!;
        if (enemy.dead > 0) continue;
        const target = world.get(entity,Position)!;
        const dx = target.x-body.x,dz = target.z-body.z,d = Math.hypot(dx,dz);
        if (d > 1.32 || d < .04) continue;
        knockout(target,enemy,dx/d,dz/d,6.8,false);
        alive--;
      }
      destroyed.push(id);
    }
    if (destroyed.length) app.command(scope, () => {
      for (const id of destroyed) world.destroyEntity(id);
      return undefined;
    });
    if (dashHits) { shake = .23; emit('hit',player,Math.min(1.75,.85+dashHits*.09)); }
    if (gateAttackers) stats.integrity = Math.max(0,stats.integrity-Math.min(9,gateAttackers*.35)*dt);
    stats.alive = alive;
    stats.peak = Math.max(stats.peak,alive);
    if (stats.integrity <= 0) stats.outcome = 'lost';
    else if (stats.time >= duration - .00001) stats.outcome = 'won';
  }

  return { world, player, stats, get shake() { return shake; }, get charging() { return guard.charge > 0; }, step };
}

export type GateSession = ReturnType<typeof createSession>;
