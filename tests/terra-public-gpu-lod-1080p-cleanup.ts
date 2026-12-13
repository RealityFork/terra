/**
 * Keep shared device alive until in-flight operations settle and every renderer
 * is disposed. Failure retains the device; callers must keep retry disabled.
 */
export async function settleLongBenchmarkCleanup(
  operations: readonly Promise<unknown>[],
  retirements: readonly (() => Promise<unknown>)[],
  destroyDevice: () => void,
): Promise<void> {
  await Promise.allSettled(operations);
  const settled = await Promise.allSettled(retirements.map(retire => Promise.resolve().then(retire)));
  const failures = settled.filter((item): item is PromiseRejectedResult => item.status === 'rejected');
  if (failures.length) throw new AggregateError(failures.map(item => item.reason), 'Renderer cleanup failed');
  destroyDevice();
}
