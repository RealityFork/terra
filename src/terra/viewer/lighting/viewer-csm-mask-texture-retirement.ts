/**
 * Defer destruction of textures borrowed by a MASK depth encoder until its
 * lifecycle has completed the queue fence and retired that encoder.
 */
export function releaseViewerCsmMaskBorrowedTexturesAfterRetirement(
  retirement: Promise<unknown>,
  releaseBorrowedTextures: () => void,
): Promise<void> {
  let released = false;
  const releaseOnce = () => {
    if (released) return;
    released = true;
    releaseBorrowedTextures();
  };
  return retirement.then(
    () => { releaseOnce(); },
    () => { releaseOnce(); },
  );
}
