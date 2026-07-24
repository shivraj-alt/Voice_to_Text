/**
 * PCMChunkProcessor
 *
 * Runs on the dedicated real-time audio rendering thread (per the Web
 * Audio API spec, AudioWorklets never block on the main thread), so
 * capture is not affected by React re-renders or heavy UI work.
 *
 * Accumulates raw Float32 samples at the browser's native sample rate
 * and posts a chunk to the main thread every `chunkSamples` samples,
 * which corresponds to the configured chunk duration (default 250ms).
 */
class PCMChunkProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const chunkMs = options?.processorOptions?.chunkMs ?? 250;
    this._chunkSamples = Math.round((chunkMs / 1000) * sampleRate);
    this._buffer = new Float32Array(this._chunkSamples);
    this._writeIndex = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }
    const channelData = input[0]; // mono (input is downmixed by the AudioContext graph)
    if (!channelData) {
      return true;
    }

    for (let i = 0; i < channelData.length; i++) {
      this._buffer[this._writeIndex++] = channelData[i];
      if (this._writeIndex >= this._chunkSamples) {
        this.port.postMessage({
          type: "chunk",
          sampleRate,
          samples: this._buffer.slice(0),
        });
        this._writeIndex = 0;
      }
    }
    return true;
  }
}

registerProcessor("pcm-chunk-processor", PCMChunkProcessor);
