/**
 * User-visible draw mode availability derived from prepared render resources.
 * Direct is always available; experimental paths are listed only when ready.
 */
export function formatAvailableDrawModes(
  hasClusterCulling: boolean,
  hasWorkgroupCompaction: boolean,
): string {
  const modes = ['Direct'];
  if (hasClusterCulling) modes.push('Cluster');
  if (hasWorkgroupCompaction) modes.push('Workgroup Compact');
  return modes.join(' / ');
}
