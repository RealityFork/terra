// CPU-порт GPU-compute физики роя (createUpdate из swarm.js оригинала) — 1:1
// по формулам, с одним инженерным отличием: фоновое curl-поле считается на
// грубой 3D-сетке (частичное обновление по слоям, трёхлинейная выборка),
// потому что попиксельный аналитический градиентный шум на CPU — ~100 sin
// на тело. Диполь/вихрь/щит/гравитация — точно, на каждое тело.

import { mulberry32 } from './rng.js';
import { seedFamily } from './swarmSeed.js';
import { curlNoise } from './noise.js';

const smoothstep = ( e0, e1, x ) => {

	const t = Math.min( Math.max( ( x - e0 ) / ( e1 - e0 ), 0 ), 1 );
	return t * t * ( 3 - 2 * t );

};

const fract = ( x ) => x - Math.floor( x );

// Постоянные на тело, вычисленные один раз (экономит sqrt/fract/normalize
// в горячем цикле — это была треть времени симуляции):
// [0] sqrt(inertia), [1..3] spinAxis, [4] tumble, [5] orbitRadius,
// [6] orbitSpeed, [7..9] orbitAxis
function _precomputeStatics( B ) {

	const s = new Float32Array( B.count * 10 );

	for ( let i = 0; i < B.count; i ++ ) {

		const seed = B.data[ i * 4 + 2 ];
		const o10 = i * 10;

		s[ o10 ] = Math.sqrt( B.data[ i * 4 + 1 ] );

		let sx = fract( seed * 53.3 ) - 0.5 + 1e-3;
		let sy = fract( seed * 71.9 ) - 0.5 + 1e-3;
		let sz = fract( seed * 29.7 ) - 0.5 + 1e-3;

		const sl = Math.sqrt( sx * sx + sy * sy + sz * sz );
		s[ o10 + 1 ] = sx / sl;
		s[ o10 + 2 ] = sy / sl;
		s[ o10 + 3 ] = sz / sl;

		s[ o10 + 4 ] = 0.35 + 1.55 * fract( seed * 11.3 );

		const R = 1; // orbitRadius масштабируется на shieldR в рантайме
		s[ o10 + 5 ] = R * ( 0.24 + 0.6 * fract( seed * 7.31 ) );
		s[ o10 + 6 ] = 1.3 + 1.6 * fract( seed * 3.7 );

		let ax = fract( seed * 91.7 ) - 0.5 + 1e-3;
		let ay = fract( seed * 37.3 ) - 0.5 + 1e-3;
		let az = fract( seed * 59.1 ) - 0.5 + 1e-3;

		const al = Math.sqrt( ax * ax + ay * ay + az * az );
		s[ o10 + 7 ] = ax / al;
		s[ o10 + 8 ] = ay / al;
		s[ o10 + 9 ] = az / al;

	}

	B.statics = s;

}

// v' = q * v * q^-1 (порт quatRotate)
function quatRotate( vx, vy, vz, q ) {

	const qy = q[ 1 ], qz = q[ 2 ], qw = q[ 3 ];

	// t = 2 * cross(q.xyz, v)
	let tx = 2 * ( qy * vz - qz * vy );
	let ty = 2 * ( qz * vx - q[ 0 ] * vz );
	let tz = 2 * ( q[ 0 ] * vy - qy * vx );

	const ox = vx + tx * qw + ( ty * qz - tz * qy );
	const oy = vy + ty * qw + ( tz * q[ 0 ] - tx * qz );
	const oz = vz + tz * qw + ( tx * qy - ty * q[ 0 ] );

	return [ ox, oy, oz ];

}

export class SwarmSim {

	constructor( { config, dustCount = 12000, cubeCount = 1000, frame = null, simulateDust = true } ) {

		this.config = config;
		this.cfg = config.swarm;
		this.simulateDust = simulateDust; // false, когда пыль считается на GPU
		const rand = mulberry32( 0x5eed1e55 );

		this.bounds = { x: 5, y: 2.6, z: 1 };
		this.center = { x: 0, y: 0.2, z: 0 };

		this._requestedDust = dustCount;
		this._requestedCubes = cubeCount;

		if ( frame ) this.setFrame( frame );

		const seedOptions = {
			bounds: this.bounds, center: this.center,
			orbStart: { x: 0, y: 0.25, z: 0 },
			shieldRadius: config.orb.shieldRadius, rand
		};

		this.cubes = seedFamily( { count: cubeCount, family: 'cubes', ...seedOptions } );
		this.dust = seedFamily( { count: dustCount, family: 'dust', ...seedOptions } );

		_precomputeStatics( this.cubes );
		_precomputeStatics( this.dust );

		this.reveal = 0;
		this.drawFraction = 1;
		this.activeDust = dustCount;
		this.activeCubes = cubeCount;

		// swirl-ось прецессирует, чтобы танец не повторялся
		this.swirlAxis = { x: 0.2, y: 0.3, z: 0.93 };

		this._initFlowGrid();

	}

	// ------------------------------------------------------- curl-поле

	_initFlowGrid() {

		// облако: x ±bounds, y center±bounds, z ±4 (сляб + deep field)
		const pad = 0.7;

		this.grid = {
			nx: 26, ny: 16, nz: 26,
			minX: - ( this.bounds.x + pad ),
			maxX: this.bounds.x + pad,
			minY: this.center.y - this.bounds.y - pad,
			maxY: this.center.y + this.bounds.y + pad,
			minZ: -4.2, maxZ: 4.2
		};

		const { nx, ny, nz } = this.grid;
		this.grid.fx = new Float32Array( nx * ny * nz );
		this.grid.fy = new Float32Array( nx * ny * nz );
		this.grid.fz = new Float32Array( nx * ny * nz );

		this._gridLayer = 0;
		this._flowOffset = { x: 0, y: 0, z: 0 };
		this._curl = new Float32Array( 3 );

		for ( let k = 0; k < nz; k ++ ) this._bakeLayer( k );

	}

	_bakeLayer( k ) {

		const { nx, ny, fx, fy, fz, minX, minY, minZ } = this.grid;
		const g = this.grid;

		const sx = ( g.maxX - minX ) / ( nx - 1 );
		const sy = ( g.maxY - minY ) / ( ny - 1 );
		const sz = ( g.maxZ - minZ ) / ( g.nz - 1 );

		const cfg = this.cfg;
		const o = this._flowOffset;

		for ( let j = 0; j < ny; j ++ ) {

			for ( let i = 0; i < nx; i ++ ) {

				const wx = minX + i * sx;
				const wy = minY + j * sy;
				const wz = minZ + k * sz;

				// две октавы, как в compute-шейдере
				const px = wx * cfg.flowFrequency + o.x;
				const py = wy * cfg.flowFrequency + o.y;
				const pz = wz * cfg.flowFrequency + o.z;

				curlNoise( px, py, pz, this._curl );

				let cx = this._curl[ 0 ] * cfg.flowAmplitude;
				let cy = this._curl[ 1 ] * cfg.flowAmplitude;
				let cz = this._curl[ 2 ] * cfg.flowAmplitude;

				curlNoise( px * 2.63 + 13.1, py * 2.63 + 7.7, pz * 2.63 + 3.3, this._curl );

				cx += this._curl[ 0 ] * cfg.flowAmplitude * 0.42;
				cy += this._curl[ 1 ] * cfg.flowAmplitude * 0.42;
				cz += this._curl[ 2 ] * cfg.flowAmplitude * 0.42;

				const idx = ( k * ny + j ) * nx + i;
				fx[ idx ] = cx; fy[ idx ] = cy; fz[ idx ] = cz;

			}

		}

	}

	// трёхлинейная выборка поля в точку (x,y,z) → out[3]
	_sampleFlow( x, y, z, out ) {

		const g = this.grid;

		const sx = ( g.maxX - g.minX ) / ( g.nx - 1 );
		const sy = ( g.maxY - g.minY ) / ( g.ny - 1 );
		const sz = ( g.maxZ - g.minZ ) / ( g.nz - 1 );

		const fxn = ( x - g.minX ) / sx;
		const fyn = ( y - g.minY ) / sy;
		const fzn = ( z - g.minZ ) / sz;

		const i0 = Math.min( Math.max( Math.floor( fxn ), 0 ), g.nx - 2 );
		const j0 = Math.min( Math.max( Math.floor( fyn ), 0 ), g.ny - 2 );
		const k0 = Math.min( Math.max( Math.floor( fzn ), 0 ), g.nz - 2 );

		const tx = Math.min( Math.max( fxn - i0, 0 ), 1 );
		const ty = Math.min( Math.max( fyn - j0, 0 ), 1 );
		const tz = Math.min( Math.max( fzn - k0, 0 ), 1 );

		const { nx, ny, fx, fy, fz } = g;

		const idx = ( i, j, k ) => ( k * ny + j ) * nx + i;

		const c000 = idx( i0, j0, k0 ), c100 = idx( i0 + 1, j0, k0 );
		const c010 = idx( i0, j0 + 1, k0 ), c110 = idx( i0 + 1, j0 + 1, k0 );
		const c001 = idx( i0, j0, k0 + 1 ), c101 = idx( i0 + 1, j0, k0 + 1 );
		const c011 = idx( i0, j0 + 1, k0 + 1 ), c111 = idx( i0 + 1, j0 + 1, k0 + 1 );

		for ( let c = 0; c < 3; c ++ ) {

			const f = c === 0 ? fx : c === 1 ? fy : fz;

			const x00 = f[ c000 ] + ( f[ c100 ] - f[ c000 ] ) * tx;
			const x10 = f[ c010 ] + ( f[ c110 ] - f[ c010 ] ) * tx;
			const x01 = f[ c001 ] + ( f[ c101 ] - f[ c001 ] ) * tx;
			const x11 = f[ c011 ] + ( f[ c111 ] - f[ c011 ] ) * tx;

			const y0 = x00 + ( x10 - x00 ) * ty;
			const y1 = x01 + ( x11 - x01 ) * ty;

			out[ c ] = y0 + ( y1 - y0 ) * tz;

		}

	}

	// ---------------------------------------------------------- кадр

	setFrame( { halfWidth, halfHeight, centerY, pixelSize } ) {

		// облако заполняет кадр при любом аспекте (z в мировых единицах)
		this.bounds.x = Math.max( 1.6, halfWidth * 0.94 );
		this.bounds.y = Math.max( 1.8, Math.min( halfHeight * 0.9, 3.4 ) );
		this.bounds.z = 1;

		this.center.y = centerY + 0.1;

		this.pixelSize = pixelSize;

		// счётчик тел пропорционален площади облака
		this.drawFraction = Math.min( Math.max( ( this.bounds.x * this.bounds.y ) / 12.2, 0.4 ), 1 );
		this.activeDust = Math.max( 1, Math.round( ( this.dust?.count ?? this._requestedDust ) * this.drawFraction ) );
		this.activeCubes = Math.max( 1, Math.round( ( this.cubes?.count ?? this._requestedCubes ) * this.drawFraction ) );

	}

	update( dt, time, orb ) {

		const cfg = this.cfg;

		this.reveal = Math.min( 1, this.reveal + dt / 3.2 );

		// дрейф поля + прецессия оси танца
		const drift = time * cfg.flowDrift;
		this._flowOffset.x = drift * 0.35;
		this._flowOffset.y = drift;
		this._flowOffset.z = drift * 0.7;

		const ax = 0.22 * Math.sin( time * 0.11 );
		const ay = 0.3 * Math.cos( time * 0.07 );
		const az = 0.93;
		const al = Math.hypot( ax, ay, az );
		this.swirlAxis.x = ax / al;
		this.swirlAxis.y = ay / al;
		this.swirlAxis.z = az / al;

		// 1 слой сетки в кадр → полное обновление ~ каждые 26 кадров
		this._bakeLayer( this._gridLayer );
		this._gridLayer = ( this._gridLayer + 1 ) % this.grid.nz;

		this._updateFamily( this.cubes, cfg.cubePull, dt, time, orb );

		if ( this.simulateDust ) {

			this._updateFamily( this.dust, cfg.dustPull, dt, time, orb );

		}

	}

	_updateFamily( B, pull, dt, time, orb ) {

		const cfg = this.cfg;
		const count = B === this.dust ? this.activeDust : this.activeCubes;

		const { pos, vel, rot, ang, data, home } = B;
		const statics = B.statics;
		const bounds = this.bounds, center = this.center;

		const orbPX = orb.position.x, orbPY = orb.position.y, orbPZ = orb.position.z;
		const prevX = orb.previous.x, prevY = orb.previous.y, prevZ = orb.previous.z;
		const ovelX = orb.velocity.x, ovelY = orb.velocity.y, ovelZ = orb.velocity.z;

		const R = orb.shieldRadius;

		const drag = cfg.drag;
		const floorY = this.config.world.floorY;
		const wallZ = this.config.world.wallZ;
		const swirlAxis = this.swirlAxis;
		const swx = swirlAxis.x, swy = swirlAxis.y, swz = swirlAxis.z;
		const wake = cfg.wake;
		const swirl = cfg.swirl;
		const maxSpeed = cfg.maxSpeed;

		// однопроходные константы кадра
		const gravityK = cfg.gravity * pull;
		const gravityRange = cfg.gravityRange;
		const homeStiffness = cfg.homeStiffness;
		const shieldStiffness = cfg.shieldStiffness;
		const shieldDamping = cfg.shieldDamping;
		const shieldCore = cfg.shieldCore;
		const R3 = R * R * R;
		const friction = Math.exp( - 3 * dt );
		const heatDecay = Math.exp( - 1.7 * dt );
		const tumbleMix = 1 - Math.exp( - 1.4 * dt );
		const halfDt = dt * 0.5;
		const flow = this._flowScratch;

		for ( let i = 0; i < count; i ++ ) {

			const o = i * 4;

			let px = pos[ o ], py = pos[ o + 1 ], pz = pos[ o + 2 ];
			let heat = pos[ o + 3 ];

			let vx = vel[ o ], vy = vel[ o + 1 ], vz = vel[ o + 2 ];

			const size = data[ o ];
			const inertia = data[ o + 1 ];
			const seed = data[ o + 2 ];
			const captured = data[ o + 3 ] > 0.5;

			const o10 = i * 10;
			const sqrtInertia = statics[ o10 ];

			// --- воздух: фоновая турбулентность (сетка)
			this._sampleFlow( px, py, pz, flow );
			let flx = flow[ 0 ], fly = flow[ 1 ], flz = flow[ 2 ];

			// геометрия до орба
			let rx = px - orbPX, ry = py - orbPY, rz = pz - orbPZ;
			let r = Math.sqrt( rx * rx + ry * ry + rz * rz );
			if ( r < 1e-3 ) r = 1e-3;
			const nx = rx / r, ny = ry / r, nz = rz / r;

			// --- дипольное обтекание движущимся орбом (заметенный след)
			const rc = Math.max( r, R * 0.85 );
			const dipole = 0.5 * R3 / ( rc * rc * rc );
			const vn = ovelX * nx + ovelY * ny + ovelZ * nz;
			flx += ( nx * ( 3 * vn ) - ovelX ) * dipole * wake;
			fly += ( ny * ( 3 * vn ) - ovelY ) * dipole * wake;
			flz += ( nz * ( 3 * vn ) - ovelZ ) * dipole * wake;

			// --- танец вокруг орба
			const rn = r / R;
			const rnInv = 1 / ( rn * Math.sqrt( rn ) );
			const swp = rn < rnInv ? rn : rnInv;
			flx += ( swy * nz - swz * ny ) * swirl * swp;
			fly += ( swz * nx - swx * nz ) * swirl * swp;
			flz += ( swx * ny - swy * nx ) * swirl * swp;

			// --- ускорения: пружина домой + гравитация орба
			let accx = ( home[ o ] * bounds.x + center.x - px ) * homeStiffness;
			let accy = ( home[ o + 1 ] * bounds.y + center.y - py ) * homeStiffness;
			let accz = ( home[ o + 2 ] * bounds.z + center.z - pz ) * homeStiffness;

			// reach = 1 − smoothstep(R, gravityRange, r)
			const rt = Math.min( Math.max( ( r - R ) / ( gravityRange - R ), 0 ), 1 );
			const reach = 1 - rt * rt * ( 3 - 2 * rt );
			const gm = gravityK / sqrtInertia / ( r * r + 0.35 ) * reach;
			accx -= nx * gm;
			accy -= ny * gm;
			accz -= nz * gm;

			let coupling = drag / inertia;

			// --- пойманные тела: тесные орбиты вокруг света
			if ( captured ) {

				const orbitRadius = statics[ o10 + 5 ] * R;
				const oax = statics[ o10 + 7 ], oay = statics[ o10 + 8 ], oaz = statics[ o10 + 9 ];
				const orbitSpeed = statics[ o10 + 6 ];

				accx = nx * ( orbitRadius - r ) * 70;
				accy = ny * ( orbitRadius - r ) * 70;
				accz = nz * ( orbitRadius - r ) * 70;

				flx = ovelX + ( oay * nz - oaz * ny ) * orbitSpeed;
				fly = ovelY + ( oaz * nx - oax * nz ) * orbitSpeed;
				flz = ovelZ + ( oax * ny - oay * nx ) * orbitSpeed;

				coupling = 7;

			}

			// --- сопротивление воздуха (точная экспонента)
			const k = 1 - Math.exp( - dt * coupling );

			vx += ( flx - vx ) * k;
			vy += ( fly - vy ) * k;
			vz += ( flz - vz ) * k;

			vx += accx * dt;
			vy += accy * dt;
			vz += accz * dt;

			// --- щит: тест против сегмента пути орба за кадр
			let impact = 0;

			const svx = orbPX - prevX, svy = orbPY - prevY, svz = orbPZ - prevZ;
			const svl = Math.max( svx * svx + svy * svy + svz * svz, 1e-8 );

			let along = ( ( px - prevX ) * svx + ( py - prevY ) * svy + ( pz - prevZ ) * svz ) / svl;
			along = Math.min( Math.max( along, 0 ), 1 );

			const cx = prevX + svx * along, cy = prevY + svy * along, cz = prevZ + svz * along;

			let r2x = px - cx, r2y = py - cy, r2z = pz - cz;
			let r2 = Math.sqrt( r2x * r2x + r2y * r2y + r2z * r2z );
			if ( r2 < 1e-4 ) r2 = 1e-4;
			const n2x = r2x / r2, n2y = r2y / r2, n2z = r2z / r2;

			// «дышащая» поверхность, как мыльная плёнка
			const wobble = Math.sin( n2x * 3.1 + time * 1.3 )
				* Math.sin( n2y * 2.7 - time * 0.9 )
				* Math.sin( n2z * 3.7 + time * 1.1 );

			const shell = R * ( 1 + home[ o + 3 ] + wobble * 0.04 ) + size * 0.5;
			const penetration = shell - r2;

			if ( penetration > 0 && ! captured ) {

				const dvx = vx - ovelX, dvy = vy - ovelY, dvz = vz - ovelZ;
				const approach = dvx * n2x + dvy * n2y + dvz * n2z;

				// жёсткая пружина наружу; тяжёлые поддаются медленнее
				const push = penetration * shieldStiffness * dt / sqrtInertia;

				vx += n2x * push;
				vy += n2y * push;
				vz += n2z * push;

				// почти критичное демпфирование сближения
				const dampF = ( 1 - Math.exp( - dt * ( approach < 0 ? shieldDamping : shieldDamping * 0.55 ) ) )
					* approach;

				vx -= n2x * dampF;
				vy -= n2y * dampF;
				vz -= n2z * dampF;

				impact = Math.max( - approach, 0 );

				// жёсткое ядро — до света ничего не долетает
				const core = shell * shieldCore;

				if ( r2 < core ) {

					px = cx + n2x * core;
					py = cy + n2y * core;
					pz = cz + n2z * core;

					const inw = Math.min( dvx * n2x + dvy * n2y + dvz * n2z, 0 );
					vx -= n2x * inw;
					vy -= n2y * inw;
					vz -= n2z * inw;

				}

			}

			// --- интеграция + кламп скорости
			const speed = Math.sqrt( vx * vx + vy * vy + vz * vz );
			const sc = Math.min( 1, maxSpeed / Math.max( speed, 1e-4 ) );
			vx *= sc; vy *= sc; vz *= sc;

			px += vx * dt;
			py += vy * dt;
			pz += vz * dt;

			// --- комната: пол и задняя стена
			const minY = floorY + size * 0.5;

			if ( py < minY ) {

				py = minY;
				vy = Math.abs( vy ) * 0.28;
				vx *= friction;
				vz *= friction;

			}

			const minZ = wallZ + size * 0.5;

			if ( pz < minZ ) {

				pz = minZ;
				vz = Math.abs( vz ) * 0.28;

			}

			// --- кувыркание
			let wx = ang[ o ], wy = ang[ o + 1 ], wz = ang[ o + 2 ];

			const spx = statics[ o10 + 1 ], spy = statics[ o10 + 2 ], spz = statics[ o10 + 3 ];

			const cruise = statics[ o10 + 4 ] * ( speed * 0.85 + 0.3 ) / sqrtInertia;

			wx += ( spx * cruise - wx ) * tumbleMix;
			wy += ( spy * cruise - wy ) * tumbleMix;
			wz += ( spz * cruise - wz ) * tumbleMix;

			// удар щита бьёт по оси вращения
			const kick = impact * 3.2 / inertia;
			wx += ( n2y * spz - n2z * spy ) * kick;
			wy += ( n2z * spx - n2x * spz ) * kick;
			wz += ( n2x * spy - n2y * spx ) * kick;

			const wl = Math.hypot( wx, wy, wz );
			const wc = Math.min( 1, 22 / Math.max( wl, 1e-4 ) );
			wx *= wc; wy *= wc; wz *= wc;

			// интеграция кватерниона
			let qx = rot[ o ], qy = rot[ o + 1 ], qz = rot[ o + 2 ], qw = rot[ o + 3 ];

			const hwx = wx * halfDt, hwy = wy * halfDt, hwz = wz * halfDt;

			const dqx = hwx * qw + ( hwy * qz - hwz * qy );
			const dqy = hwy * qw + ( hwz * qx - hwx * qz );
			const dqz = hwz * qw + ( hwx * qy - hwy * qx );
			const dqw = - ( hwx * qx + hwy * qy + hwz * qz );

			qx += dqx; qy += dqy; qz += dqz; qw += dqw;

			const ql = Math.sqrt( qx * qx + qy * qy + qz * qz + qw * qw );
			qx /= ql; qy /= ql; qz /= ql; qw /= ql;

			// --- угольки на местах ударов
			heat = Math.max( heat * heatDecay, Math.min( impact * 0.085, 1 ) );

			pos[ o ] = px; pos[ o + 1 ] = py; pos[ o + 2 ] = pz; pos[ o + 3 ] = heat;
			vel[ o ] = vx; vel[ o + 1 ] = vy; vel[ o + 2 ] = vz;
			ang[ o ] = wx; ang[ o + 1 ] = wy; ang[ o + 2 ] = wz;
			rot[ o ] = qx; rot[ o + 1 ] = qy; rot[ o + 2 ] = qz; rot[ o + 3 ] = qw;

		}

	}

}

SwarmSim.prototype._flowScratch = new Float32Array( 3 );
