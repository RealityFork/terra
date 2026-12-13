import { SCREEN_DIFFUSE_TRACE_WGSL } from './screen-diffuse-trace.ts';
import { SCREEN_DIFFUSE_BOUNCE_WGSL } from './screen-diffuse-bounce.ts';

/** Compose the bounded tracing and diffuse estimator functions for a caller-owned pass. */
export function composeScreenDiffuseShader(entryPoint:string):string {
 if(typeof entryPoint!=='string'||!entryPoint.trim())throw new TypeError('A shader entry point is required');
 return [SCREEN_DIFFUSE_TRACE_WGSL,SCREEN_DIFFUSE_BOUNCE_WGSL,entryPoint].join('\n');
}
