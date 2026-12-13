import { mat4, vec3 } from '../../../../src/math.ts';
import {
  createClusterCullGpuResources,
  DRAW_INDEXED_INDIRECT_STRIDE_BYTES,
  type ClusterCullInput,
  type FrustumPlane,
} from '../../../../src/terra/geometry/cluster-cull-gpu.ts';
import { clusterTriangleMesh, type MeshClusterResult } from '../../../../src/terra/geometry/mesh-clusters.ts';

export interface ClusterDemoMesh {
  readonly positions: Float32Array;
  readonly clusters: MeshClusterResult;
}

/**
 * Build a deterministic single-primitive/material field of small tetrahedra.
 * Vertices are deliberately duplicated per element so the packed source-index
 * remap stays simple and each cluster bounds its actual referenced geometry.
 */
export function createClusterDemoMesh(): ClusterDemoMesh {
  const positions: number[] = [];
  const indices: number[] = [];
  const columns = 15;
  const rows = 7;
  const depthLayers = 3;
  const spacingX = 2.5;
  const spacingY = 2.4;
  const size = 0.62;
  const faces = [
    [0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2],
  ] as const;

  for (let layer = 0; layer < depthLayers; layer += 1) {
    for (let row = 0; row < rows; row += 1) {
      for (let column = 0; column < columns; column += 1) {
        const centerX = (column - (columns - 1) / 2) * spacingX;
        const centerY = (row - (rows - 1) / 2) * spacingY;
        const centerZ = -layer * 6;
        const baseVertex = positions.length / 3;
        positions.push(
          centerX, centerY + size, centerZ,
          centerX - size, centerY - size, centerZ + size,
          centerX + size, centerY - size, centerZ + size,
          centerX, centerY - size, centerZ - size,
        );
        for (const [a, b, c] of faces) {
          indices.push(baseVertex + a, baseVertex + b, baseVertex + c);
        }
      }
    }
  }

  const positionArray = new Float32Array(positions);
  const clusters = clusterTriangleMesh(
    positionArray,
    new Uint32Array(indices),
    { maxTriangles: 8 },
  );
  return Object.freeze({ positions: positionArray, clusters });
}

const FIELD_OF_VIEW = Math.PI / 3;
const CAMERA_Z = 24;
const NEAR = 0.1;
const FAR = 60;
const READBACK_INTERVAL_MS = 350;

function createWorldFrustum(cameraX: number, aspect: number): readonly FrustumPlane[] {
  const tanVertical = Math.tan(FIELD_OF_VIEW / 2);
  const tanHorizontal = tanVertical * aspect;
  const verticalLength = Math.hypot(1, tanVertical);
  const horizontalLength = Math.hypot(1, tanHorizontal);
  const verticalCos = 1 / verticalLength;
  const verticalSin = tanVertical / verticalLength;
  const horizontalCos = 1 / horizontalLength;
  const horizontalSin = tanHorizontal / horizontalLength;

  return [
    [horizontalCos, 0, -horizontalSin, -horizontalCos * cameraX + horizontalSin * CAMERA_Z],
    [-horizontalCos, 0, -horizontalSin, horizontalCos * cameraX + horizontalSin * CAMERA_Z],
    [0, verticalCos, -verticalSin, verticalSin * CAMERA_Z],
    [0, -verticalCos, -verticalSin, verticalSin * CAMERA_Z],
    [0, 0, -1, CAMERA_Z - NEAR],
    [0, 0, 1, FAR - CAMERA_Z],
  ];
}

function updateText(selector: string, value: string): void {
  const element = document.querySelector<HTMLElement>(selector);
  if (element) element.textContent = value;
}

function startClusterDemo(): void {
  const canvas = document.querySelector<HTMLCanvasElement>('#cluster-canvas');
  const slider = document.querySelector<HTMLInputElement>('#camera-x');
  const sliderValue = document.querySelector<HTMLOutputElement>('#camera-x-value');
  const toggle = document.querySelector<HTMLButtonElement>('#toggle-culling');
  const status = document.querySelector<HTMLElement>('#status');
  const sourceLabel = document.querySelector<HTMLElement>('#source-triangles');
  const clusterLabel = document.querySelector<HTMLElement>('#cluster-count');
  const visibleLabel = document.querySelector<HTMLElement>('#visible-count');
  const culledLabel = document.querySelector<HTMLElement>('#culled-count');
  if (!canvas || !slider || !sliderValue || !toggle || !status ||
      !sourceLabel || !clusterLabel || !visibleLabel || !culledLabel) {
    throw new Error('Cluster demo markup is incomplete');
  }

  const setStatus = (message: string, isError = false): void => {
    status.textContent = message;
    status.classList.toggle('error', isError);
  };

  const mesh = createClusterDemoMesh();
  const { positions, clusters } = mesh;
  const gpuClusters: ClusterCullInput[] = clusters.clusters.map((cluster) => ({
    center: cluster.bounds.center,
    radius: cluster.bounds.radius,
    firstIndex: cluster.firstIndex,
    indexCount: cluster.indexCount,
  }));
  sourceLabel.textContent = String(clusters.sourceTriangleCount);
  clusterLabel.textContent = String(clusters.clusters.length);
  visibleLabel.textContent = 'waiting';
  culledLabel.textContent = 'waiting';

  void initialize().catch((error: unknown) => {
    setStatus(error instanceof Error ? error.message : String(error), true);
  });

  async function initialize(): Promise<void> {
    if (!navigator.gpu) throw new Error('WebGPU is unavailable in this browser');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('No compatible WebGPU adapter was found');
    const device = await adapter.requestDevice();
    const context = canvas!.getContext('webgpu');
    if (!context) {
      device.destroy();
      throw new Error('Unable to create a WebGPU canvas context');
    }

    let disposed = false;
    let frameId = 0;
    let readbackPending = false;
    let lastReadbackTime = 0;
    let cullingEnabled = true;
    let culling: Awaited<ReturnType<typeof createClusterCullGpuResources>> | undefined;
    let vertexBuffer: GPUBuffer | undefined;
    let indexBuffer: GPUBuffer | undefined;
    let cameraBuffer: GPUBuffer | undefined;
    let readbackBuffer: GPUBuffer | undefined;
    let depthTexture: GPUTexture | undefined;
    let pipeline: GPURenderPipeline | undefined;
    let cameraBindGroup: GPUBindGroup | undefined;
    let format: GPUTextureFormat;
    let contextConfigured = false;
    let frameCounter = 0;

    const dispose = (): void => {
      if (disposed) return;
      disposed = true;
      if (frameId !== 0) cancelAnimationFrame(frameId);
      culling?.destroy();
      vertexBuffer?.destroy();
      indexBuffer?.destroy();
      cameraBuffer?.destroy();
      readbackBuffer?.destroy();
      depthTexture?.destroy();
      if (contextConfigured) context!.unconfigure();
      device.destroy();
    };

    device.addEventListener('uncapturederror', (event) => {
      const error = (event as GPUUncapturedErrorEvent).error;
      setStatus(`Uncaptured GPU error: ${error.message}`, true);
    });
    void device.lost.then((info) => {
      if (disposed) return;
      dispose();
      setStatus(`GPU device lost (${info.reason}): ${info.message || 'no additional details'}`, true);
    });

    try {
      culling = await createClusterCullGpuResources(
        device,
        gpuClusters,
        createWorldFrustum(Number(slider!.value), Math.max(0.1, canvas!.clientWidth / Math.max(1, canvas!.clientHeight))),
      );
    } catch (error) {
      device.destroy();
      throw error;
    }

    device.pushErrorScope('validation');
    let validationScopeOpen = true;
    try {
      format = navigator.gpu.getPreferredCanvasFormat();
      context!.configure({ device, format, alphaMode: 'opaque' });
      contextConfigured = true;

      vertexBuffer = device.createBuffer({
        label: 'Terra cluster demo vertex positions',
        size: positions.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      const vertexUpload: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(positions.byteLength));
      vertexUpload.set(positions);
      device.queue.writeBuffer(vertexBuffer, 0, vertexUpload);
      indexBuffer = device.createBuffer({
        label: 'Terra cluster demo spatially packed indices',
        size: clusters.indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      const indexUpload: Uint32Array<ArrayBuffer> = new Uint32Array(new ArrayBuffer(clusters.indices.byteLength));
      indexUpload.set(clusters.indices);
      device.queue.writeBuffer(indexBuffer, 0, indexUpload);
      cameraBuffer = device.createBuffer({
        label: 'Terra cluster demo camera matrix',
        size: 64,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      readbackBuffer = device.createBuffer({
        label: 'Terra cluster demo asynchronous indirect readback',
        size: gpuClusters.length * DRAW_INDEXED_INDIRECT_STRIDE_BYTES,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });

      const module = device.createShaderModule({
        label: 'Terra cluster demo material shader',
        code: `
          struct Camera {
            viewProjection: mat4x4<f32>,
          };
          @group(0) @binding(0) var<uniform> camera: Camera;

          struct VertexOutput {
            @builtin(position) position: vec4<f32>,
          };

          @vertex
          fn vertexMain(@location(0) position: vec3<f32>) -> VertexOutput {
            var output: VertexOutput;
            output.position = camera.viewProjection * vec4<f32>(position, 1.0);
            return output;
          }

          @fragment
          fn fragmentMain() -> @location(0) vec4<f32> {
            return vec4<f32>(0.34, 0.76, 0.92, 1.0);
          }
        `,
      });
      pipeline = device.createRenderPipeline({
        label: 'Terra cluster demo depth-tested pipeline',
        layout: 'auto',
        vertex: {
          module,
          entryPoint: 'vertexMain',
          buffers: [{
            arrayStride: 12,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
          }],
        },
        fragment: {
          module,
          entryPoint: 'fragmentMain',
          targets: [{ format }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: {
          format: 'depth24plus',
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
      });
      cameraBindGroup = device.createBindGroup({
        label: 'Terra cluster demo camera binding',
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: cameraBuffer } }],
      });

      const validationError = await device.popErrorScope();
      validationScopeOpen = false;
      if (validationError) throw new Error(`WebGPU setup validation: ${validationError.message}`);
    } catch (error) {
      if (validationScopeOpen) await device.popErrorScope();
      dispose();
      throw error;
    }

    const resizeSurface = (): void => {
      if (disposed) return;
      const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
      const maxDimension = device.limits.maxTextureDimension2D;
      const width = Math.min(maxDimension, Math.max(1, Math.round(canvas!.clientWidth * pixelRatio)));
      const height = Math.min(maxDimension, Math.max(1, Math.round(canvas!.clientHeight * pixelRatio)));
      if (canvas!.width === width && canvas!.height === height && depthTexture) return;
      canvas!.width = width;
      canvas!.height = height;
      depthTexture?.destroy();
      depthTexture = device.createTexture({
        label: 'Terra cluster demo depth buffer',
        size: [width, height, 1],
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    };

    const readIndirectStats = async (): Promise<void> => {
      if (disposed || !readbackBuffer) {
        readbackPending = false;
        return;
      }
      try {
        await readbackBuffer.mapAsync(GPUMapMode.READ);
        if (disposed) {
          readbackBuffer.unmap();
          return;
        }
        if (!cullingEnabled) {
          readbackBuffer.unmap();
          visibleLabel!.textContent = String(gpuClusters.length);
          culledLabel!.textContent = '0';
          setStatus(`Culling off — direct draw of every cluster; camera X=${Number(slider!.value).toFixed(1)}`);
          return;
        }
        const view = new DataView(readbackBuffer.getMappedRange());
        let visible = 0;
        for (let index = 0; index < gpuClusters.length; index += 1) {
          if (view.getUint32(index * DRAW_INDEXED_INDIRECT_STRIDE_BYTES + 4, true) !== 0) visible += 1;
        }
        visibleLabel!.textContent = String(visible);
        culledLabel!.textContent = String(gpuClusters.length - visible);
        setStatus(`Culling on — indirect commands read back at ${new Date().toLocaleTimeString()}; camera X=${Number(slider!.value).toFixed(1)}`);
        readbackBuffer.unmap();
      } catch (error) {
        if (!disposed) setStatus(`Indirect readback failed: ${error instanceof Error ? error.message : String(error)}`, true);
      } finally {
        readbackPending = false;
      }
    };

    const render = (time: number): void => {
      if (disposed) return;
      resizeSurface();
      const aspect = canvas!.width / canvas!.height;
      const cameraX = Number(slider!.value);
      const planes = createWorldFrustum(cameraX, aspect);
      const view = mat4.create();
      const projection = mat4.create();
      const viewProjection = mat4.create();
      mat4.lookAt(view, vec3.fromValues(cameraX, 0, CAMERA_Z), vec3.fromValues(cameraX, 0, 0), [0, 1, 0]);
      mat4.perspectiveZO(projection, FIELD_OF_VIEW, aspect, NEAR, FAR);
      mat4.multiply(viewProjection, projection, view);
      device.queue.writeBuffer(cameraBuffer!, 0, viewProjection);

      const shouldReadback = cullingEnabled && !readbackPending &&
        time - lastReadbackTime >= READBACK_INTERVAL_MS;
      device.pushErrorScope('validation');
      if (cullingEnabled) culling!.setFrustum(planes);
      const encoder = device.createCommandEncoder({ label: 'Terra cluster demo frame' });
      if (cullingEnabled) culling!.encode(encoder);

      const pass = encoder.beginRenderPass({
        label: cullingEnabled ? 'culled cluster draws' : 'all cluster draws',
        colorAttachments: [{
          view: context!.getCurrentTexture().createView(),
          clearValue: { r: 0.025, g: 0.045, b: 0.07, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
        depthStencilAttachment: {
          view: depthTexture!.createView(),
          depthClearValue: 1,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      pass.setPipeline(pipeline!);
      pass.setBindGroup(0, cameraBindGroup!);
      pass.setVertexBuffer(0, vertexBuffer!);
      pass.setIndexBuffer(indexBuffer!, 'uint32');
      if (cullingEnabled) {
        for (let clusterIndex = 0; clusterIndex < gpuClusters.length; clusterIndex += 1) {
          pass.drawIndexedIndirect(culling!.indirectBuffer, clusterIndex * DRAW_INDEXED_INDIRECT_STRIDE_BYTES);
        }
      } else {
        for (const cluster of clusters.clusters) {
          pass.drawIndexed(cluster.indexCount, 1, cluster.firstIndex, 0, 0);
        }
        visibleLabel!.textContent = String(gpuClusters.length);
        culledLabel!.textContent = '0';
        setStatus(`Culling off — direct draw of every cluster; camera X=${cameraX.toFixed(1)}`);
      }
      pass.end();

      if (shouldReadback) {
        encoder.copyBufferToBuffer(
          culling!.indirectBuffer,
          0,
          readbackBuffer!,
          0,
          gpuClusters.length * DRAW_INDEXED_INDIRECT_STRIDE_BYTES,
        );
        readbackPending = true;
        lastReadbackTime = time;
      }
      device.queue.submit([encoder.finish()]);
      void device.popErrorScope().then((validationError) => {
        if (validationError && !disposed) {
          setStatus(`GPU frame validation: ${validationError.message}`, true);
          dispose();
        }
      });
      if (shouldReadback) void readIndirectStats();
      frameCounter += 1;
      if (frameCounter % 30 === 0 && cullingEnabled) {
        setStatus(`Culling on — updating frustum; camera X=${cameraX.toFixed(1)}`);
      }
      frameId = requestAnimationFrame(render);
    };

    toggle!.addEventListener('click', () => {
      cullingEnabled = !cullingEnabled;
      toggle!.textContent = cullingEnabled ? 'Disable culling' : 'Enable culling';
      toggle!.setAttribute('aria-pressed', String(cullingEnabled));
      if (cullingEnabled) {
        visibleLabel!.textContent = 'waiting';
        culledLabel!.textContent = 'waiting';
        lastReadbackTime = 0;
      } else {
        visibleLabel!.textContent = String(gpuClusters.length);
        culledLabel!.textContent = '0';
      }
    });
    slider!.addEventListener('input', () => {
      sliderValue!.value = Number(slider!.value).toFixed(1);
      sliderValue!.textContent = sliderValue!.value;
    });
    sliderValue!.value = Number(slider!.value).toFixed(1);
    sliderValue!.textContent = sliderValue!.value;
    window.addEventListener('pagehide', dispose, { once: true });

    resizeSurface();
    setStatus('WebGPU ready — waiting for first asynchronous indirect-command readback');
    frameId = requestAnimationFrame(render);
  }
}

if (typeof document !== 'undefined' && document.querySelector('#cluster-canvas')) {
  startClusterDemo();
}
