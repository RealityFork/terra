// Порт камеры из experience.js оригинала: кадрирование под любой аспект,
// «тяжёлый» параллакс за орбом и governor адаптивного разрешения.

import { degToRad, v3, vlerp, expFollow } from './mathx.js';

// Константы кадрирования из measure() оригинала:
// 2.35 — минимальная полуширина обзора (отъезд на узких экранах),
// 0.8 / 0.25 — держим пол в нижней пятой части кадра.
export function measureFrame( config, { width, height, devicePixelRatio, maxDpr, maxPixels, resolutionScale = 1, inspectZoom = 1 } ) {

	width = Math.max( 1, width );
	height = Math.max( 1, height );

	const aspect = width / height;
	const tanHalf = Math.tan( degToRad( config.camera.fov * 0.5 ) );

	// отъезжаем на узких экранах, чтобы поле не толпилось в кадре
	const distance = Math.max( config.camera.distance, 2.35 / ( tanHalf * aspect ) );

	const budget = Math.max( 0.75, Math.sqrt( maxPixels / ( width * height ) ) );
	const dpr = Math.min( devicePixelRatio || 1, maxDpr, budget ) * resolutionScale;

	const halfHeight = tanHalf * distance;
	const halfWidth = halfHeight * aspect;

	// пол — в нижней пятой кадра при любом аспекте
	const centerY = config.world.floorY + 0.8 * halfHeight - 0.25;

	const pixelSize = ( 2 * tanHalf ) / ( height * dpr * inspectZoom );

	return { width, height, aspect, dpr, distance, halfWidth, halfHeight, centerY, pixelSize };

}

// Параллакс-риг: камера тяжело подтягивается к орбу (experience.js:158).
export class CameraParallax {

	constructor( config ) {

		this.config = config;
		this.time = 0;

		this.cameraOffset = v3( 0, config.camera.rise, config.camera.distance );
		this.lookAt = v3( 0, 0, 0 );

		this._goal = v3();
		this._lookGoal = v3();

	}

	reset() {

		this.time = 0;
		this.cameraOffset = v3( 0, this.config.camera.rise, this.config.camera.distance );
		this.lookAt = v3( 0, 0, 0 );

	}

	update( dt, orbPosition, frame ) {

		this.time += dt;

		const { parallax: lean, rise, parallaxLag } = this.config.camera;
		const orbY = orbPosition.y - frame.centerY;

		v3set( this._goal,
			orbPosition.x * 0.17 * lean,
			frame.centerY + rise + orbY * 0.14 * lean,
			frame.distance
		);

		v3set( this._lookGoal,
			orbPosition.x * 0.10 * lean,
			frame.centerY + orbY * 0.08 * lean,
			0
		);

		// первые 0.05 s — мгновенная установка, дальше тяжёлое слежение
		const follow = this.time < 0.05 ? 1 : expFollow( dt, parallaxLag );

		vlerp( this.cameraOffset, this._goal, follow );
		vlerp( this.lookAt, this._lookGoal, follow );

	}

}

function v3set( a, x, y, z ) {

	a.x = x; a.y = y; a.z = z;
	return a;

}

// Governor адаптивного разрешения (experience.js:215).
// Цель 60 fps: падение — мгновенно, подъём — осторожно (patience растёт
// вдвое после неудачного подъёма, чтобы картинка не «качалась»).
export class ResolutionGovernor {

	constructor( { target = 1000 / 60, minScale = 0.55, maxScale = 1, adaptive = true } = {} ) {

		this.target = target;
		this.minScale = minScale;
		this.maxScale = maxScale;
		this.adaptive = adaptive;

		this.resolutionScale = 1;
		this.stats = { fps: 0, frameMs: 0, resolutionScale: 1 };

		this._calm = 0;
		this._patience = 6;
		this._climbed = false;
		this._sampleTime = 0;
		this._sampleFrames = 0;
		this._time = 0;

	}

	// Сырой dt кадра (без клампа). Возвращает новый resolutionScale, если
	// governor решил его изменить (вызывающий должен применить resize).
	push( rawDt, { visible = true, time = null } = {} ) {

		if ( time !== null ) this._time = time;
		else this._time += rawDt;

		if ( rawDt >= 0.1 || ! visible ) return null;

		this._sampleTime += rawDt;
		this._sampleFrames ++;

		if ( this._sampleFrames < 45 ) return null;

		const frameMs = ( this._sampleTime / this._sampleFrames ) * 1000;

		this._sampleTime = 0;
		this._sampleFrames = 0;

		this.stats.frameMs = frameMs;
		this.stats.fps = 1000 / frameMs;

		if ( ! ( this.adaptive && this._time > 4 ) ) return null;

		return this._govern( frameMs );

	}

	_govern( frameMs ) {

		if ( frameMs > this.target * 1.3 ) {

			this._calm = 0;

			if ( this.resolutionScale > this.minScale + 0.01 ) {

				if ( this._climbed ) this._patience = Math.min( this._patience * 2, 96 );
				this._climbed = false;

				this.resolutionScale = Math.max( this.minScale, this.resolutionScale * 0.86 );
				this.stats.resolutionScale = this.resolutionScale;

				return this.resolutionScale;

			}

		} else if ( frameMs < this.target * 1.1 ) {

			this._calm ++;

			if ( this._calm >= this._patience && this.resolutionScale < this.maxScale ) {

				this._calm = 0;
				this._climbed = true;

				this.resolutionScale = Math.min( this.maxScale, this.resolutionScale * 1.1 );
				this.stats.resolutionScale = this.resolutionScale;

				return this.resolutionScale;

			}

		}

		return null;

	}

}
