// Минимальные vec3-хелперы на плоских объектах {x,y,z}.
// Ядро стенда не зависит от движка, поэтому свои.

export const v3 = ( x = 0, y = 0, z = 0 ) => ( { x, y, z } );

export const vset = ( a, x, y, z ) => {

	a.x = x; a.y = y; a.z = z;
	return a;

};

export const vcopy = ( a, b ) => {

	a.x = b.x; a.y = b.y; a.z = b.z;
	return a;

};

export const vadd = ( a, b ) => {

	a.x += b.x; a.y += b.y; a.z += b.z;
	return a;

};

export const vscale = ( a, s ) => {

	a.x *= s; a.y *= s; a.z *= s;
	return a;

};

export const vlength = ( a ) => Math.hypot( a.x, a.y, a.z );

export const vlerp = ( a, b, t ) => {

	a.x += ( b.x - a.x ) * t;
	a.y += ( b.y - a.y ) * t;
	a.z += ( b.z - a.z ) * t;
	return a;

};

export const clamp = ( v, lo, hi ) => Math.min( Math.max( v, lo ), hi );

export const degToRad = ( deg ) => deg * Math.PI / 180;

// frame-rate independent экспоненциальное сглаживание (как в оригинале)
export const expFollow = ( dt, rate ) => 1 - Math.exp( - dt * rate );
