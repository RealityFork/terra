// Порт посева роя из swarm.js оригинала — 1:1.
// sampleHome: rejection sampling — равномерный диск + тонкий сляб по z,
// плотность по «гироидным листам» → вихры, вуали и пустоты вместо тумана.

export function sampleHome( rand, bounds, deepFraction, out ) {

	let x = 0, y = 0, z = 0;

	const deep = rand() < deepFraction;

	for ( let attempt = 0; attempt < 48; attempt ++ ) {

		let r2 = 2;

		while ( r2 > 1 ) {

			x = rand() * 2 - 1;
			y = rand() * 2 - 1;
			r2 = x * x + y * y;

		}

		if ( deep ) {

			z = ( 1.1 + 2.5 * rand() ) * ( rand() < 0.5 ? - 1 : 1 );

		} else {

			z = ( ( rand() + rand() + rand() - 1.5 ) / 1.5 ) * 0.92;

		}

		const wx = x * bounds.x, wy = y * bounds.y;
		const f = 1.5;
		const ax = wx * f + 0.95 * Math.sin( wy * 0.83 + 1.7 );
		const ay = wy * f + 0.95 * Math.sin( z * 0.71 + 4.1 );
		const az = z * f + 0.95 * Math.sin( wx * 0.67 + 2.3 );
		const g = Math.sin( ax ) * Math.cos( ay ) + Math.sin( ay ) * Math.cos( az ) + Math.sin( az ) * Math.cos( ax );

		const sheet = Math.exp( - g * g * 8 );
		const edge = Math.pow( 1 - r2, 0.5 );
		const density = deep ? edge : edge * ( 0.04 + 0.96 * sheet );

		if ( rand() < density ) break;

	}

	out[ 0 ] = x; out[ 1 ] = y; out[ 2 ] = z; // z уже в мировых единицах

}

// SoA-хранилище семейства: pos(xyz|heat), vel, rot(кватернион),
// ang(угловая скорость), data(size|inertia|seed|captured), home(x,y|z мир|shell)
export function seedFamily( { count, family, bounds, center, orbStart, shieldRadius, rand } ) {

	const pos = new Float32Array( count * 4 );
	const vel = new Float32Array( count * 4 );
	const rot = new Float32Array( count * 4 );
	const ang = new Float32Array( count * 4 );
	const data = new Float32Array( count * 4 );
	const home = new Float32Array( count * 4 );

	const h = [ 0, 0, 0 ];

	for ( let i = 0; i < count; i ++ ) {

		const o = i * 4;

		sampleHome( rand, bounds, family === 'dust' ? 0.13 : 0, h );

		let size;
		let captured = 0;

		if ( family === 'dust' ) {

			size = 0.006 + 0.024 * Math.pow( rand(), 3.4 );
			if ( Math.abs( h[ 2 ] ) > 1 ) size *= 1.7; // deep-field: реже, крупнее
			if ( rand() < 0.004 ) captured = 1;

		} else {

			const roll = rand();

			if ( roll < 0.008 ) {

				// несколько тяжёлых блоков; половина — глубоко вне сляба
				size = 0.13 + 0.18 * Math.pow( rand(), 1.6 );
				if ( roll < 0.004 ) h[ 2 ] = ( 1.3 + 2.1 * rand() ) * ( rand() < 0.5 ? - 1 : 1 );

			} else if ( roll < 0.05 ) size = 0.06 + 0.06 * rand(); // средние
			else size = 0.017 + 0.04 * Math.pow( rand(), 2.4 ); // grit

			if ( size < 0.09 && rand() < 0.012 ) captured = 1;

		}

		const inertia = Math.min( 0.55 + Math.pow( size / 0.028, 1.12 ), 9 );

		home[ o ] = h[ 0 ];
		home[ o + 1 ] = h[ 1 ];
		home[ o + 2 ] = h[ 2 ];
		home[ o + 3 ] = - 0.02 + 0.17 * Math.pow( rand(), 2.2 ); // где оседает на щите

		if ( captured === 1 ) {

			// тела, пойманные внутри поля, стартуют у света
			const u = rand() * 2 - 1, phi = rand() * Math.PI * 2, s = Math.sqrt( 1 - u * u );
			const rr = shieldRadius * ( 0.25 + 0.35 * rand() );

			pos[ o ] = orbStart.x + s * Math.cos( phi ) * rr;
			pos[ o + 1 ] = orbStart.y + s * Math.sin( phi ) * rr;
			pos[ o + 2 ] = orbStart.z + u * rr;

		} else {

			pos[ o ] = center.x + h[ 0 ] * bounds.x;
			pos[ o + 1 ] = center.y + h[ 1 ] * bounds.y;
			pos[ o + 2 ] = center.z + h[ 2 ] * bounds.z;

		}

		// равномерно распределённая случайная ориентация
		const u1 = rand(), u2 = rand() * Math.PI * 2, u3 = rand() * Math.PI * 2;
		const a = Math.sqrt( 1 - u1 ), b = Math.sqrt( u1 );

		rot[ o ] = a * Math.sin( u2 );
		rot[ o + 1 ] = a * Math.cos( u2 );
		rot[ o + 2 ] = b * Math.sin( u3 );
		rot[ o + 3 ] = b * Math.cos( u3 );

		data[ o ] = size;
		data[ o + 1 ] = inertia;
		data[ o + 2 ] = rand();
		data[ o + 3 ] = captured;

	}

	return { count, pos, vel, rot, ang, data, home };

}
