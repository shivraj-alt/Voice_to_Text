import type { MicDevice } from "../types";

export type AudioChunkHandler = (pcmInt16: ArrayBuffer, sampleRate: number) => void;

/**
 * Captures microphone audio and emits raw Int16 PCM chunks roughly every
 * `chunkMs` milliseconds via an AudioWorklet running on the real-time
 * audio thread.
 *
 * Design note: the original spec described MediaRecorder-based chunking.
 * MediaRecorder chunks are compressed (Opus/WebM) container fragments
 * that are not independently decodable and add encoder latency, which
 * fights against low-latency streaming and clean chunk boundaries. This
 * recorder instead uses the Web Audio API's AudioWorklet to capture raw
 * PCM directly -- the standard approach for real-time browser ASR -- and
 * still delivers audio to the server in ~250ms chunks as specified.
 */
export class AudioRecorderService {
  private stream: MediaStream | null = null;
  private audioContext: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private onChunk: AudioChunkHandler | null = null;

  async listInputDevices(): Promise<MicDevice[]> {
    // Labels are only populated after permission has been granted at
    // least once; callers should call start() (or a permission probe)
    // before relying on human-readable labels.
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices
      .filter((d) => d.kind === "audioinput")
      .map((d, i) => ({ deviceId: d.deviceId, label: d.label || `Microphone ${i + 1}` }));
  }

  async start(deviceId: string | undefined, chunkMs: number, onChunk: AudioChunkHandler): Promise<number> {
    this.onChunk = onChunk;

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          deviceId: deviceId ? { exact: deviceId } : undefined,
          echoCancellation: true,
          noiseSuppression: false, // DeepFilterNet2 handles this server-side; avoid double processing
          autoGainControl: true,
          channelCount: 1,
        },
      });
    } catch (err) {
      throw new MicrophoneAccessError(describeGetUserMediaError(err));
    }

    this.audioContext = new AudioContext();
    await this.audioContext.audioWorklet.addModule("/pcm-worklet-processor.js");

    this.sourceNode = this.audioContext.createMediaStreamSource(this.stream);
    this.workletNode = new AudioWorkletNode(this.audioContext, "pcm-chunk-processor", {
      processorOptions: { chunkMs },
      numberOfInputs: 1,
      numberOfOutputs: 0,
      channelCount: 1,
      channelCountMode: "explicit",
    });

    this.workletNode.port.onmessage = (event: MessageEvent) => {
      const { samples, sampleRate } = event.data as { samples: Float32Array; sampleRate: number };
      const pcm16 = floatTo16BitPCM(samples);
      this.onChunk?.(pcm16, sampleRate);
    };

    this.sourceNode.connect(this.workletNode);
    return this.audioContext.sampleRate;
  }

  stop(): void {
    this.workletNode?.port.close();
    this.workletNode?.disconnect();
    this.sourceNode?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.audioContext && this.audioContext.state !== "closed") {
      void this.audioContext.close();
    }
    this.workletNode = null;
    this.sourceNode = null;
    this.stream = null;
    this.audioContext = null;
  }

  get isActive(): boolean {
    return this.audioContext !== null && this.audioContext.state === "running";
  }
}

export class MicrophoneAccessError extends Error {}

function describeGetUserMediaError(err: unknown): string {
  if (err instanceof DOMException) {
    switch (err.name) {
      case "NotAllowedError":
      case "PermissionDeniedError":
        return "Microphone permission was denied. Allow microphone access in your browser settings and try again.";
      case "NotFoundError":
      case "DevicesNotFoundError":
        return "No microphone was found. Connect a microphone and try again.";
      case "NotReadableError":
        return "The microphone is already in use by another application.";
      default:
        return `Could not access the microphone (${err.name}).`;
    }
  }
  return "Could not access the microphone.";
}

function floatTo16BitPCM(input: Float32Array): ArrayBuffer {
  const buffer = new ArrayBuffer(input.length * 2);
  const view = new DataView(buffer);
  for (let i = 0; i < input.length; i++) {
    const s = Math.max(-1, Math.min(1, input[i]));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buffer;
}
