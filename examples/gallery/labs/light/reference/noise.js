// Порт tsl/noise.js оригинала — 1:1.
// noiseGradient — векторный градиентный шум с аналитической производной
// (квинтика 6t⁵−15t⁴+10t³); curlNoise — бездивергентное поле (cross двух
// независимых градиентных полей: ∇·(∇a×∇b) = 0).

const fract = ( x ) => x - Math.floor( x );

// решётчатый хеш → vec3 в [-1, 1]
const _h = new Float32Array( 24 ); // 8 углов × 3

function hash33( px, py, pz, o ) {

	_h[ o ] = fract( Math.sin( px * 127.1 + py * 311.7 + pz * 74.7 ) * 43758.5453123 ) * 2 - 1;
	_h[ o + 1 ] = fract( Math.sin( px * 269.5 + py * 183.3 + pz * 246.1 ) * 43758.5453123 ) * 2 - 1;
	_h[ o + 2 ] = fract( Math.sin( px * 113.5 + py * 271.9 + pz * 124.6 ) * 43758.5453123 ) * 2 - 1;

}

// Векторный градиентный шум: out = trilinear(хеши углов) + du ⊙ slope
export function noiseGradientVec( x, y, z, out, out3 ) {

	const ix = Math.floor( x ), iy = Math.floor( y ), iz = Math.floor( z );
	const fx = x - ix, fy = y - iy, fz = z - iz;

	// квинтика и её производная
	const ux = fx * fx * fx * ( fx * ( fx * 6 - 15 ) + 10 );
	const uy = fy * fy * fy * ( fy * ( fy * 6 - 15 ) + 10 );
	const uz = fz * fz * fz * ( fz * ( fz * 6 - 15 ) + 10 );
	const dx = fx * fx * 30 * ( fx * ( fx - 2 ) + 1 );
	const dy = fy * fy * 30 * ( fy * ( fy - 2 ) + 1 );
	const dz = fz * fz * 30 * ( fz * ( fz - 2 ) + 1 );

	hash33( ix, iy, iz, 0 ); // ga (0,0,0)
	hash33( ix + 1, iy, iz, 3 ); // gb (1,0,0)
	hash33( ix, iy + 1, iz, 6 ); // gc (0,1,0)
	hash33( ix + 1, iy + 1, iz, 9 ); // gd (1,1,0)
	hash33( ix, iy, iz + 1, 12 ); // ge (0,0,1)
	hash33( ix + 1, iy, iz + 1, 15 ); // gf (1,0,1)
	hash33( ix, iy + 1, iz + 1, 18 ); // gg (0,1,1)
	hash33( ix + 1, iy + 1, iz + 1, 21 ); // gh (1,1,1)

	// вклады углов в значение (dot(g, f - corner)) — для slope
	const va = _h[ 0 ] * fx + _h[ 1 ] * fy + _h[ 2 ] * fz;
	const vb = _h[ 3 ] * ( fx - 1 ) + _h[ 4 ] * fy + _h[ 5 ] * fz;
	const vc = _h[ 6 ] * fx + _h[ 7 ] * ( fy - 1 ) + _h[ 8 ] * fz;
	const vd = _h[ 9 ] * ( fx - 1 ) + _h[ 10 ] * ( fy - 1 ) + _h[ 11 ] * fz;
	const ve = _h[ 12 ] * fx + _h[ 13 ] * fy + _h[ 14 ] * ( fz - 1 );
	const vf = _h[ 15 ] * ( fx - 1 ) + _h[ 16 ] * fy + _h[ 17 ] * ( fz - 1 );
	const vg = _h[ 18 ] * fx + _h[ 19 ] * ( fy - 1 ) + _h[ 20 ] * ( fz - 1 );
	const vh = _h[ 21 ] * ( fx - 1 ) + _h[ 22 ] * ( fy - 1 ) + _h[ 23 ] * ( fz - 1 );

	const k1 = vb - va;
	const k2 = vc - va;
	const k3 = ve - va;
	const k4 = va - vb - vc + vd;
	const k5 = va - vc - ve + vg;
	const k6 = va - vb - ve + vf;
	const k7 = - va + vb + vc - vd + ve - vf - vg + vh;

	for ( let c = 0; c < 3; c ++ ) {

		const ga = _h[ c ];
		const gb = _h[ 3 + c ];
		const gc = _h[ 6 + c ];
		const gd = _h[ 9 + c ];
		const ge = _h[ 12 + c ];
		const gf = _h[ 15 + c ];
		const gg = _h[ 18 + c ];
		const gh = _h[ 21 + c ];

		// trilinear интерполяция векторов хеша
		const interpolated = ga
			+ ( gb - ga ) * ux
			+ ( gc - ga ) * uy
			+ ( ge - ga ) * uz
			+ ( ga - gb - gc + gd ) * ux * uy
			+ ( ga - gc - ge + gg ) * uy * uz
			+ ( ga - gb - ge + gf ) * uz * ux
			+ ( - ga + gb + gc - gd + ge - gf - gg + gh ) * ux * uy * uz;

		// аналитический градиент (по осям — свои k)
		let slope;

		if ( c === 0 ) slope = k1 + uy * k4 + uz * k6 + uy * uz * k7;
		else if ( c === 1 ) slope = k2 + uz * k5 + ux * k4 + uz * ux * k7;
		else slope = k3 + ux * k6 + uy * k5 + ux * uy * k7;

		out3[ c ] = interpolated;
		out[ c ] = interpolated + ( c === 0 ? dx : c === 1 ? dy : dz ) * slope;

	}

}

const _a = new Float32Array( 3 );
const _b = new Float32Array( 3 );
const _ai = new Float32Array( 3 );
const _bi = new Float32Array( 3 );

// Бездивергентная турбулентность: cross двух градиентных полей
export function curlNoise( x, y, z, out ) {

	noiseGradientVec( x, y, z, _a, _ai );
	noiseGradientVec( x + 31.416, y - 47.853, z + 12.679, _b, _bi );

	out[ 0 ] = _a[ 1 ] * _b[ 2 ] - _a[ 2 ] * _b[ 1 ];
	out[ 1 ] = _a[ 2 ] * _b[ 0 ] - _a[ 0 ] * _b[ 2 ];
	out[ 2 ] = _a[ 0 ] * _b[ 1 ] - _a[ 1 ] * _b[ 0 ];

	return out;

}
