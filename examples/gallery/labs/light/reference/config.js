// Порт config.js из оригинала (the-light.m01-lab.workers.dev) — 1:1.
// Художественные и физические константы. Всё, что влияет на вид и поведение.

export const CONFIG = {

	world: {
		floorY: -2.05, // высота пола студии
		wallZ: -5.6, // глубина задней стены
		coveRadius: 2.9 // радиус сопряжения пол → стена (циклорама)
	},

	camera: {
		fov: 30,
		distance: 11.2,
		rise: 0.25, // высота камеры над точкой взгляда
		parallax: 0.5, // насколько камера тянется к свету
		parallaxLag: 2.2 // 1/s, меньше = тяжелее камера
	},

	orb: {
		radius: 0.115,
		shieldRadius: 1.0, // радиус невидимого силового поля
		color: 0xfff0dc,
		intensity: 16, // интенсивность точечного источника (канделы)
		emissive: 26, // HDR-яркость ядра
		// пружина-демпфер, тянущая орб за указателем: даёт ему вес
		stiffness: 52,
		damping: 0.6, // коэффициент затухания (<1 = лёгкий перелёт)
		maxSpeed: 24,
		depthSway: 0.35, // дрейф по оси взгляда в покое
		idleAfter: 2.6 // секунд без ввода до самостоятельного блуждания
	},

	swarm: {
		// фоновая турбулентность (бездивергентное curl-поле)
		flowFrequency: 0.34,
		flowAmplitude: 0.42,
		flowDrift: 0.045,
		drag: 3.1,
		homeStiffness: 0.42,
		gravity: 7.5,
		gravityRange: 3.0,
		shieldStiffness: 620,
		shieldDamping: 38,
		shieldCore: 0.58,
		swirl: 1.25,
		wake: 1.0,
		maxSpeed: 26,
		dustGain: 1.5,
		dustPull: 0.6,
		cubePull: 0.35
	},

	light: {
		spot: {
			position: [7.6, 10.8, -0.6],
			target: [-1.3, -2.05, -3.1],
			color: 0xfff1d2,
			intensity: 900,
			angle: 0.17,
			penumbra: 1.0
		},
		fillMagenta: { direction: [-0.72, 0.52, 0.46], color: 0xff5aa8, intensity: 0.1 },
		fillTeal: { direction: [0.7, -0.42, 0.58], color: 0x45d9cf, intensity: 0.1 },
		environmentIntensity: 0.12,
		spotOnDust: 0.3,
		shaft: 0.3
	},

	post: {
		exposure: 1.0,
		focusSlab: 0.55,
		focalRange: 3.0,
		bokeh: 11,
		bloomStrength: 0.36,
		bloomRadius: 0.72,
		bloomThreshold: 1.0,
		haze: 0.004,
		chromaticAberration: 0.012,
		vignette: 0.5,
		grain: 0.035
	}

};

// Тиры качества стенда. Счётчики роя — CPU-бюджет (в оригинале GPU-compute:
// 45k–280k пыли; на JS реалистично на порядок меньше).
const TIERS = {
	low: { name: 'low', dust: 6000, cubes: 1200, maxDpr: 1.5, maxPixels: 1.4e6 },
	medium: { name: 'medium', dust: 12000, cubes: 4000, maxDpr: 2, maxPixels: 2.3e6 },
	high: { name: 'high', dust: 20000, cubes: 8000, maxDpr: 2, maxPixels: 3.6e6 }
};

// ?q=low|medium|high форсирует тир, ?dpr=1.5 форсирует pixel ratio.
// Окружение передаётся явно для тестируемости (в браузере — само).
export function pickQuality( env = {} ) {

	const params = typeof location !== 'undefined'
		? new URLSearchParams( location.search )
		: new URLSearchParams();

	const forced = params.get( 'q' );

	const dpr = parseFloat( params.get( 'dpr' ) );
	const override = Number.isFinite( dpr ) ? { maxDpr: dpr, maxPixels: Infinity } : {};

	if ( forced && TIERS[ forced ] ) return { ...TIERS[ forced ], ...override };

	const coarse = env.coarse ?? ( typeof matchMedia === 'function' && matchMedia( '(pointer: coarse)' ).matches );
	const small = env.small ?? ( typeof screen === 'object' && Math.min( screen.width, screen.height ) < 820 );
	const cores = env.cores ?? ( navigator.hardwareConcurrency || 4 );

	if ( coarse && small ) return { ...TIERS.low, ...override };
	if ( coarse || cores < 8 ) return { ...TIERS.medium, ...override };

	return { ...TIERS.high, ...override };

}
