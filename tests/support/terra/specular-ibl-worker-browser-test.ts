import {
  createTerraSpecularIblPrecomputer,
  SpecularIblWorkerCancelledError,
} from "../../../src/terra/lighting/environment/specular-ibl-worker.ts";
import {
  integrateSpecularBrdfLut,
  prefilterSpecularEnvironment,
  type LinearEnvironment,
} from "../../../src/terra/lighting/environment/specular-ibl.ts";

const status = document.querySelector<HTMLPreElement>("#worker-status");
if (!status) throw new Error("Specular worker test page is missing its status element.");
function report(lines: readonly string[]): void { status!.textContent = lines.join("\n"); }
function makeEnvironment(width: number, height: number): LinearEnvironment {
  const rgb = new Float32Array(width * height * 3);
  for (let pixel = 0; pixel < width * height; pixel += 1) {
    rgb[pixel * 3] = 0.5 + (pixel % 5) * 0.1;
    rgb[pixel * 3 + 1] = 1.25;
    rgb[pixel * 3 + 2] = 2.0;
  }
  return { width, height, rgb };
}
function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

async function main(): Promise<void> {
  const lines = ["Running real module Worker checks…"];
  report(lines);
  const workerPrecomputer = createTerraSpecularIblPrecomputer();
  try {
    const environment = makeEnvironment(16, 8);
    const prefilterOptions = { faceSize: 8, sampleCount: 32 };
    const lutOptions = { width: 16, height: 16, sampleCount: 32 };
    const workerResult = await workerPrecomputer.precompute({
      environment,
      prefilter: prefilterOptions,
      lut: lutOptions,
    });
    const cpuPrefilter = prefilterSpecularEnvironment(environment, prefilterOptions);
    const cpuLut = integrateSpecularBrdfLut(lutOptions);
    assert(workerResult.prefilter.levels.length === cpuPrefilter.levels.length, "worker mip count differs");
    for (let mip = 0; mip < cpuPrefilter.levels.length; mip += 1) {
      for (let face = 0; face < 6; face += 1) {
        assert(
          workerResult.prefilter.levels[mip]!.faces[face]!.every(
            (value, i) => Object.is(value, cpuPrefilter.levels[mip]!.faces[face]![i]),
          ),
          "worker prefilter differs from CPU reference at mip " + mip + ", face " + face,
        );
      }
    }
    assert(workerResult.lut.ab.every((value, i) => Object.is(value, cpuLut.ab[i])), "worker LUT differs from CPU reference");
    lines.push("PASS actual module Worker returned exact CPU GGX prefilter + DFG arrays.");
    lines.push("PASS copied linear RGB input was processed by worker protocol; no GPU work is involved.");

    const abort = new AbortController();
    const cancelled = workerPrecomputer.precompute({
      environment,
      prefilter: prefilterOptions,
      lut: lutOptions,
      signal: abort.signal,
    });
    abort.abort();
    let cancellationObserved = false;
    try {
      await cancelled;
    } catch (error) {
      cancellationObserved = error instanceof SpecularIblWorkerCancelledError ||
        (error instanceof Error && error.name === "AbortError");
    }
    assert(cancellationObserved, "abort did not reject the active worker request");
    lines.push("PASS abort terminated the active Worker request.");
    lines.push("Scope: CPU worker smoke/transfer/cancel only; not a GPU prefilter or performance claim.");
    report(lines);
  } catch (error) {
    lines.push("FAIL " + (error instanceof Error ? error.stack || error.message : String(error)));
    report(lines);
  } finally {
    workerPrecomputer.dispose();
  }
}
void main();
