// Порт физики орба из orb.js оригинала — 1:1 (без рендера).
// Пружина-демпфер за указателем, wander-автопилот, «дышащий» щит, фликер.

import { clamp, v3, vcopy } from './mathx.js';

export class OrbSim {

	constructor( config ) {

		this.config = config;
		this.cfg = config.orb;

		this.position = v3( 0, 0.25, 0 );
		this.previous = v3( 0, 0.25, 0 );
		this.velocity = v3( 0, 0, 0 );
		this.target = v3( 0, 0.25, 0 );

		this.pointerTarget = v3( 0, 0.25, 0 );
		this.wanderTarget = v3( 0, 0.25, 0 );

		this.pointer = {
			ndc: { x: 0, y: 0 },
			client: { x: 0, y: 0 }, // координаты в пикселях канваса (для raycast)
			lastMove: - Infinity,
			hasMoved: false,
			pressed: false
		};

		this.bounds = { halfWidth: 4, halfHeight: 2.5, centerY: 0.1 };

		this.autopilot = 1; // 1 = бродит сам, 0 = следует за указателем
		this.shieldScale = 1;
		this.shieldVelocity = 0;
		this.reveal = 0;

		this.intensityFactor = 0; // eased × flicker × charge

		this._pendingRay = false;
		this._placed = false;

	}

	setPointerNDC( x, y, nowSec, clientX = 0, clientY = 0 ) {

		this.pointer.ndc.x = x;
		this.pointer.ndc.y = y;
		this.pointer.client.x = clientX;
		this.pointer.client.y = clientY;
		this.pointer.lastMove = nowSec;
		this.pointer.hasMoved = true;
		this._pendingRay = true;

	}

	// View-слой каждый кадр: если есть — сделать raycast и отдать сюда точку.
	consumePointerRay() {

		if ( ! this._pendingRay ) return null;

		this._pendingRay = false;
		return this.pointer.client;

	}

	applyPointerHit( x, y, z ) {

		this.pointerTarget.x = x;
		this.pointerTarget.y = y;
		this.pointerTarget.z = z;

	}

	setBounds( halfWidth, halfHeight, centerY ) {

		this.bounds.halfWidth = halfWidth;
		this.bounds.halfHeight = halfHeight;
		this.bounds.centerY = centerY;

		if ( this._placed === false ) {

			// первая раскладка: старт в центре кадра
			this._placed = true;

			this.position.x = 0; this.position.y = centerY + 0.15; this.position.z = 0;
			vcopy( this.previous, this.position );
			vcopy( this.target, this.position );
			vcopy( this.pointerTarget, this.position );

		}

	}

	update( dt, time, nowSec ) {

		const cfg = this.cfg;

		const idle = nowSec - this.pointer.lastMove > cfg.idleAfter;

		// плавный переход «за указателем» ↔ «бродит сам»
		const autoTarget = idle ? 1 : 0;
		const autoRate = idle ? 0.9 : 7;
		this.autopilot += ( autoTarget - this.autopilot ) * ( 1 - Math.exp( - dt * autoRate ) );

		// медленный лиссажу-подобный дрейф для idle-состояния
		const w = this.bounds.halfWidth * 0.62;
		const h = this.bounds.halfHeight * 0.5;

		this.wanderTarget.x = Math.sin( time * 0.31 ) * w + Math.sin( time * 0.83 + 1.3 ) * w * 0.3;
		this.wanderTarget.y = this.bounds.centerY + 0.15 + Math.sin( time * 0.47 + 0.6 ) * h + Math.cos( time * 1.07 ) * h * 0.28;
		this.wanderTarget.z = 0;

		this.target.x = this.pointerTarget.x + ( this.wanderTarget.x - this.pointerTarget.x ) * this.autopilot;
		this.target.y = this.pointerTarget.y + ( this.wanderTarget.y - this.pointerTarget.y ) * this.autopilot;
		this.target.z = this.pointerTarget.z + ( this.wanderTarget.z - this.pointerTarget.z ) * this.autopilot;
		this.target.z = Math.sin( time * 0.43 ) * cfg.depthSway;

		// держим в кадре и чуть выше пола
		const floor = this.config.world.floorY + cfg.shieldRadius * 0.6;

		this.target.x = clamp( this.target.x, - this.bounds.halfWidth * 0.97, this.bounds.halfWidth * 0.97 );
		this.target.y = clamp(
			this.target.y,
			Math.max( floor, this.bounds.centerY - this.bounds.halfHeight * 0.97 ),
			this.bounds.centerY + this.bounds.halfHeight * 0.97
		);

		// пружина-демпфер, сабстеппинг для стабильности
		vcopy( this.previous, this.position );

		const steps = Math.max( 1, Math.ceil( dt / ( 1 / 120 ) ) );
		const h2 = dt / steps;
		const damping = 2 * Math.sqrt( cfg.stiffness ) * cfg.damping;

		for ( let i = 0; i < steps; i ++ ) {

			this.velocity.x += ( ( this.target.x - this.position.x ) * cfg.stiffness - this.velocity.x * damping ) * h2;
			this.velocity.y += ( ( this.target.y - this.position.y ) * cfg.stiffness - this.velocity.y * damping ) * h2;
			this.velocity.z += ( ( this.target.z - this.position.z ) * cfg.stiffness - this.velocity.z * damping ) * h2;

			const speed = Math.hypot( this.velocity.x, this.velocity.y, this.velocity.z );

			if ( speed > cfg.maxSpeed ) {

				const k = cfg.maxSpeed / speed;
				this.velocity.x *= k; this.velocity.y *= k; this.velocity.z *= k;

			}

			this.position.x += this.velocity.x * h2;
			this.position.y += this.velocity.y * h2;
			this.position.z += this.velocity.z * h2;

		}

		// зажатая кнопка раздувает щит (упруго)
		const scaleTarget = this.pointer.pressed ? 1.55 : 1;
		this.shieldVelocity += ( ( scaleTarget - this.shieldScale ) * 90 - this.shieldVelocity * 9 ) * dt;
		this.shieldScale += this.shieldVelocity * dt;

		// reveal + живой фликер
		this.reveal = Math.min( 1, this.reveal + dt / 2.4 );

		const eased = this.reveal * this.reveal * ( 3 - 2 * this.reveal );
		const flicker = 1 + 0.03 * Math.sin( time * 7.3 ) * Math.sin( time * 3.1 + 1.0 ) + 0.015 * Math.sin( time * 23.0 );
		const charge = 1 + ( this.shieldScale - 1 ) * 0.5;

		this.intensityFactor = eased * flicker * charge;

	}

	get glow() {

		return this.intensityFactor;

	}

}
