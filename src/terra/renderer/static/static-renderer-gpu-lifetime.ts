import { TerraStaticGlbRendererError } from './static-renderer-error.ts';

type QueueCompletion = 'completed' | 'lost';

/** Tracks submitted GPU work and loss for one renderer device. */
export function createStaticRendererGpuLifetime(device: Pick<GPUDevice, 'queue' | 'lost'>, onDeviceLost?: () => void) {
  let deviceLost = false;
  let fenceId = 0;
  const lossWaiters = new Set<() => void>();
  const queueWaiters = new Map<number, (result: QueueCompletion) => void>();

  function completeQueueWaits(through: number, result: QueueCompletion): void {
    for (const [id, resolve] of queueWaiters) {
      if (id > through) break;
      queueWaiters.delete(id);
      resolve(result);
    }
  }

  function loseDevice(): void {
    deviceLost = true;
    for (const notify of lossWaiters) notify();
    lossWaiters.clear();
    completeQueueWaits(Infinity, 'lost');
    onDeviceLost?.();
  }

  void device.lost?.then(loseDevice, loseDevice).catch(() => undefined);

  function raceDeviceLoss<T>(operation: Promise<T>): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      const onLoss = () => reject(new TerraStaticGlbRendererError('WebGPU device lost'));
      if (deviceLost) {
        void operation.catch(() => undefined);
        onLoss();
        return;
      }

      lossWaiters.add(onLoss);
      void operation.then(value => {
        if (lossWaiters.delete(onLoss)) resolve(value);
      }, error => {
        if (lossWaiters.delete(onLoss)) reject(error);
      });
    });
  }

  function requestFence(id: number, canRetry: boolean): void {
    const failed = () => {
      // Retry transient failure once. If it persists, keep the resources pinned
      // until a later fence succeeds or device loss is confirmed.
      if (canRetry && queueWaiters.has(id)) requestFence(id, false);
    };
    try {
      // A successful fence also covers all earlier waits on this queue.
      void device.queue.onSubmittedWorkDone().then(() => completeQueueWaits(id, 'completed'), failed);
    } catch { failed(); }
  }

  function waitForQueue(): Promise<QueueCompletion> {
    if (deviceLost) return Promise.resolve('lost');
    const id = ++fenceId;
    return new Promise(resolve => {
      queueWaiters.set(id, resolve);
      requestFence(id, true);
    });
  }

  async function waitForSafeGpuRetirement(): Promise<void> {
    await waitForQueue();
  }

  return { get deviceLost() { return deviceLost; }, raceDeviceLoss, waitForQueue, waitForSafeGpuRetirement };
}

export type StaticRendererGpuLifetime = ReturnType<typeof createStaticRendererGpuLifetime>;
