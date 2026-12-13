import {
  prepareViewerPositionOnlyLods,
  type ViewerPositionLodPrepared,
} from '../src/terra/viewer/geometry/viewer-position-lod.ts';
import { selectPreparedPositionLod } from '../src/terra/geometry/mesh-lod-preparation.ts';

export interface ViewerPositionLodDemoReport {
  readonly nearDistance: number;
  readonly farDistance: number;
  readonly pixelTolerance: number;
  readonly nearTriangleCount: number;
  readonly farTriangleCount: number;
  readonly nearScreenError: number;
  readonly farScreenError: number;
}

export interface ViewerPositionLodDemoController {
  readonly report: ViewerPositionLodDemoReport;
  updateCameraDistance(distance: number): void;
}

function createTerrainGrid(size: number) {
  const positions = new Float32Array(size * size * 3);
  const indices: number[] = [];
  for (let y = 0; y < size; y += 1) for (let x = 0; x < size; x += 1) {
    const vertex = y * size + x;
    positions[vertex * 3] = x - (size - 1) / 2;
    positions[vertex * 3 + 1] = y - (size - 1) / 2;
    positions[vertex * 3 + 2] =
      0.25 * Math.sin(x * 0.9) * Math.cos(y * 0.7) +
      0.08 * Math.sin((x + y) * 1.2);
  }
  for (let y = 0; y < size - 1; y += 1) for (let x = 0; x < size - 1; x += 1) {
    const a = y * size + x, b = a + 1, d = (y + 1) * size + x, c = d + 1;
    indices.push(a, b, c, a, c, d);
  }
  return {
    mode: 4,
    positions,
    indices: new Uint32Array(indices),
    normals: null,
    attributes: { POSITION: { count: size * size, componentsPerElement: 3 } },
  };
}

function drawWireframe(
  context: CanvasRenderingContext2D,
  positions: Float32Array,
  indices: Uint32Array,
  originX: number,
  originY: number,
  width: number,
  height: number,
  stroke: string,
): void {
  const projected: Array<[number, number]> = [];
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i]! - positions[i + 1]! * 0.45;
    const y = positions[i + 2]! + positions[i]! * 0.32 + positions[i + 1]! * 0.32;
    projected.push([x, y]);
    minX = Math.min(minX, x); minY = Math.min(minY, y);
    maxX = Math.max(maxX, x); maxY = Math.max(maxY, y);
  }
  const spanX = Math.max(maxX - minX, 1e-4);
  const spanY = Math.max(maxY - minY, 1e-4);
  const scale = Math.min((width - 28) / spanX, (height - 36) / spanY);
  const offsetX = originX + (width - spanX * scale) / 2;
  const offsetY = originY + (height - spanY * scale) / 2;
  const point = (index: number): [number, number] => {
    const p = projected[index]!;
    return [offsetX + (p[0] - minX) * scale, offsetY + height - (p[1] - minY) * scale - 18];
  };

  context.strokeStyle = stroke;
  context.lineWidth = 0.8;
  context.beginPath();
  for (let i = 0; i < indices.length; i += 3) {
    const a = point(indices[i]!);
    const b = point(indices[i + 1]!);
    const c = point(indices[i + 2]!);
    context.moveTo(a[0], a[1]); context.lineTo(b[0], b[1]);
    context.lineTo(c[0], c[1]); context.lineTo(a[0], a[1]);
  }
  context.stroke();
}

function render(
  canvas: HTMLCanvasElement,
  selected: ViewerPositionLodPrepared['prepared']['levels'][number],
  source: { positions: Float32Array; indices: Uint32Array },
  distance: number,
  error: number,
  pixelTolerance: number,
): void {
  const context = canvas.getContext('2d');
  if (!context) throw new Error('2D canvas context is unavailable');
  const width = canvas.width / 2;
  const height = canvas.height;
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = '#111923';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = '#d6e2f0';
  context.font = '13px system-ui';
  context.fillText('Source · ' + (source.indices.length / 3) + ' triangles', 12, 18);
  context.fillText('Selected · ' + selected.triangleCount + ' triangles', width + 12, 18);
  context.fillStyle = '#9eafc2';
  context.fillText('camera depth ' + distance.toFixed(1) + ' scene units', 12, height - 5);
  context.fillText('screen error ' + error.toFixed(2) + ' px / tolerance ' + pixelTolerance.toFixed(2) + ' px', width + 12, height - 5);
  drawWireframe(context, source.positions, source.indices, 0, 20, width, height - 30, '#79a9d1');
  drawWireframe(context, selected.positions, selected.indices, width, 20, width, height - 30, '#efb86f');
  context.strokeStyle = '#334254';
  context.beginPath(); context.moveTo(width, 0); context.lineTo(width, height); context.stroke();
}

export async function createViewerPositionLodDemo(
  canvas: HTMLCanvasElement,
  status: HTMLElement,
  initialDistance: number,
): Promise<ViewerPositionLodDemoController> {
  if (!canvas || !status) throw new Error('canvas and status elements are required');
  const primitive = createTerrainGrid(8);
  const result = prepareViewerPositionOnlyLods(primitive, {
    isStatic: true,
    hasSkin: false,
    hasMorphTargets: false,
  }, [73, 49, 24]);
  if (result.status !== 'prepared') {
    throw new Error('position-only LOD preparation did not produce a reduced level: ' + result.detail);
  }
  const prepared = result.prepared;
  const source = { positions: primitive.positions, indices: primitive.indices };
  const radius = Math.hypot(3.5, 3.5, 0.4);
  const camera = {
    verticalFovRadians: Math.PI / 3,
    viewportHeightPixels: canvas.height,
    nearPlane: 0.1,
    conservativeMaxStretch: 1,
  } as const;
  const nearDistance = 50;
  const farDistance = 500;
  const sphereAt = (distance: number) => ({
    centerX: 0,
    centerY: 0,
    centerDepth: distance,
    radius,
  });
  const nearCoarse = selectPreparedPositionLod(prepared, sphereAt(nearDistance), camera, {
    pixelTolerance: 1e9,
  });
  const farCoarse = selectPreparedPositionLod(prepared, sphereAt(farDistance), camera, {
    pixelTolerance: 1e9,
  });
  const nearScreenError = nearCoarse.selection.screenSpaceErrorBound;
  const farScreenError = farCoarse.selection.screenSpaceErrorBound;
  if (!(nearScreenError > farScreenError && farScreenError > 0)) {
    throw new Error('fixture does not provide a usable near/far screen-error interval');
  }
  // Pick a tolerance between the measured coarsest-level errors so the fixture
  // proves distance-based selection without hard-coding a model-specific error.
  const pixelTolerance = Math.sqrt(nearScreenError * farScreenError);

  const report = (distance: number): ReturnType<typeof selectPreparedPositionLod> => {
    return selectPreparedPositionLod(prepared, sphereAt(distance), camera, { pixelTolerance });
  };
  const nearSelection = report(nearDistance);
  const farSelection = report(farDistance);
  if (nearSelection.level.triangleCount <= farSelection.level.triangleCount) {
    throw new Error('distance scenario failed: farther camera did not choose fewer triangles');
  }

  const updateCameraDistance = (distance: number): void => {
    if (!Number.isFinite(distance) || distance <= 0) throw new Error('camera distance must be finite and positive');
    const selected = report(distance);
    render(
      canvas,
      selected.level,
      source,
      distance,
      selected.selection.screenSpaceErrorBound,
      pixelTolerance,
    );
    status.textContent =
      'PASS: farther camera uses fewer triangles (' +
      nearSelection.level.triangleCount + ' at ' + nearDistance +
      ' → ' + farSelection.level.triangleCount + ' at ' + farDistance +
      ' scene units). Current selection: level ' + selected.selection.levelIndex +
      ', ' + selected.level.triangleCount + ' triangles, ' +
      selected.selection.screenSpaceErrorBound.toFixed(2) + ' px error.';
  };

  updateCameraDistance(initialDistance);
  return { report: {
    nearDistance,
    farDistance,
    pixelTolerance,
    nearTriangleCount: nearSelection.level.triangleCount,
    farTriangleCount: farSelection.level.triangleCount,
    nearScreenError,
    farScreenError,
  }, updateCameraDistance };
}
