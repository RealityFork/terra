/** Call from a user gesture. The caller owns the object and must dispose it on replacement. */
export function openLocalAudio(file: File, onFailure: (message: string) => void) {
  const context = new AudioContext();
  const element = new Audio();
  const analyser = context.createAnalyser();
  analyser.fftSize = 1024;
  analyser.smoothingTimeConstant = 0.78;
  const bins = new Uint8Array(analyser.frequencyBinCount);
  const frame = { seconds: 0, bins, binHz: context.sampleRate / analyser.fftSize };
  const source = context.createMediaElementSource(element);
  source.connect(analyser);
  analyser.connect(context.destination);
  const url = URL.createObjectURL(file);
  let disposed = false, revision = 0;
  element.loop = true;
  element.src = url;

  function pause() {
    revision++;
    element.pause();
  }

  return {
    async play() {
      if (disposed) return;
      const request = ++revision;
      try {
        await Promise.all([context.resume(), element.play()]);
      } catch {
        if (!disposed && revision === request) {
          pause();
          onFailure('Playback failed. Try another local audio file.');
        }
      }
    },
    pause,
    rewind() {
      if (!disposed) {
        element.currentTime = 0;
        bins.fill(0);
      }
    },
    // Preserve the last visible spectrum during a paused orbit or resize.
    sample() {
      if (!element.paused) analyser.getByteFrequencyData(bins);
      frame.seconds = element.currentTime;
      return frame;
    },
    async dispose() {
      if (disposed) return;
      disposed = true;
      pause();
      source.disconnect();
      analyser.disconnect();
      element.removeAttribute('src');
      element.load();
      URL.revokeObjectURL(url);
      await context.close();
    },
  };
}
