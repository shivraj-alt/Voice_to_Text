import { useCallback, useEffect, useRef, useState } from "react";
import { AudioRecorderService, MicrophoneAccessError } from "../services/audioRecorder";
import { TranscriptionSocket } from "../services/websocketClient";
import type { AppError, ChunkStats, ConnectionStatus, FinalSegment, MicDevice, ServerEvent, UploadResult } from "../types";

const CHUNK_MS = 250;
const WS_URL = `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}/ws/transcribe`;

let errorIdCounter = 0;

export function useWebSocketAudio() {
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>("disconnected");
  const [isRecording, setIsRecording] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [partial, setPartial] = useState<{ stable: string; tail: string }>({ stable: "", tail: "" });
  const [finalSegments, setFinalSegments] = useState<FinalSegment[]>([]);
  const [deviceInfo, setDeviceInfo] = useState<{ device: string; denoising: boolean } | null>(null);
  const [devices, setDevices] = useState<MicDevice[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string | undefined>(undefined);
  const [errors, setErrors] = useState<AppError[]>([]);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState<UploadResult | null>(null);
  const [chunkStats, setChunkStats] = useState<ChunkStats>({
    sent: 0,
    processed: 0,
    backlog: 0,
    lastProcessingMs: 0,
  });
  const [isFinishing, setIsFinishing] = useState(false);
  const chunksSentRef = useRef(0);
  const partialRef = useRef(partial);
  useEffect(() => {
    partialRef.current = partial;
  }, [partial]);

  const recorderRef = useRef<AudioRecorderService | null>(null);
  const socketRef = useRef<TranscriptionSocket | null>(null);
  const pendingStopRef = useRef(false);
  const stopFallbackTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const finishDisconnect = useCallback(() => {
    if (stopFallbackTimerRef.current) {
      clearTimeout(stopFallbackTimerRef.current);
      stopFallbackTimerRef.current = null;
    }
    pendingStopRef.current = false;
    setIsFinishing(false);

    // Safety net: if the connection is closing while there's still
    // unconfirmed preview text (a proper "final" event never arrived for
    // it -- network hiccup, edge case, whatever), don't just leave it
    // dangling in the "still updating" style forever, which reads as
    // broken/stuck. Promote whatever text we have into the transcript
    // rather than silently lose it from view.
    const leftover = partialRef.current;
    const leftoverText = [leftover.stable, leftover.tail].filter(Boolean).join(" ").trim();
    if (leftoverText) {
      setFinalSegments((prev) => [
        ...prev,
        {
          id: `leftover-${Date.now()}`,
          text: leftoverText,
          startMs: 0,
          endMs: 0,
          confidence: 0,
        },
      ]);
    }
    setPartial({ stable: "", tail: "" });

    socketRef.current?.disconnect();
    socketRef.current = null;
    setConnectionStatus("disconnected");
  }, []);

  // Watchdog, not a fixed timer: as long as the server keeps sending
  // *any* event (chunk_ack, partial, final...) we know it's still
  // actively draining a real backlog, so keep waiting. Only disconnect
  // once it's gone fully silent for this long -- that's what actually
  // means "stuck", as opposed to "slow but working". A fixed guess at
  // total drain time (the old approach) was the bug: a big backlog can
  // legitimately take much longer than any reasonable fixed timeout.
  const resetStopWatchdog = useCallback(() => {
    if (stopFallbackTimerRef.current) clearTimeout(stopFallbackTimerRef.current);
    stopFallbackTimerRef.current = setTimeout(finishDisconnect, 8000);
  }, [finishDisconnect]);

  const pushError = useCallback((message: string) => {
    errorIdCounter += 1;
    const id = `err-${errorIdCounter}`;
    setErrors((prev) => [...prev, { id, message }]);
    setTimeout(() => setErrors((prev) => prev.filter((e) => e.id !== id)), 8000);
  }, []);

  const handleServerEvent = useCallback((event: ServerEvent) => {
    if (pendingStopRef.current) {
      // Any message at all proves the backend is still actively draining
      // its backlog, not stuck -- keep waiting.
      resetStopWatchdog();
    }
    switch (event.type) {
      case "ready":
        setDeviceInfo({ device: event.device ?? "unknown", denoising: Boolean(event.denoising_enabled) });
        break;
      case "partial":
        setPartial({
          stable: event.stable_prefix ?? "",
          tail: event.unstable_tail ?? event.text ?? "",
        });
        break;
      case "final":
        setPartial({ stable: "", tail: "" });
        setFinalSegments((prev) => [
          ...prev,
          {
            id: event.segment_id ?? `${Date.now()}`,
            text: event.text ?? "",
            startMs: event.start_ms ?? 0,
            endMs: event.end_ms ?? 0,
            confidence: event.confidence ?? 0,
          },
        ]);
        break;
      case "vad_status":
        setIsSpeaking(Boolean(event.speaking));
        break;
      case "chunk_ack": {
        const processed = event.chunk_index ?? 0;
        const backlog = event.backlog ?? 0;
        const processingMs = event.processing_ms ?? 0;
        setChunkStats((prev) => ({ ...prev, processed, backlog, lastProcessingMs: processingMs }));
        // eslint-disable-next-line no-console
        console.debug(
          `%c[STT] chunk #${processed} processed in ${processingMs}ms — backlog: ${backlog}`,
          backlog > 4 ? "color:#f5a524" : "color:#5eead4",
        );
        if (backlog > 8) {
          // eslint-disable-next-line no-console
          console.warn(
            `[STT] processing backlog is growing (${backlog} chunks queued) — the pipeline is falling behind real-time.`,
          );
        }
        break;
      }
      case "error":
        pushError(event.message ?? "Unknown server error.");
        break;
      case "info":
        if (event.message === "stopped" && pendingStopRef.current) {
          finishDisconnect();
        }
        break;
      default:
        break;
    }
  }, [pushError, finishDisconnect, resetStopWatchdog]);

  const refreshDevices = useCallback(async () => {
    try {
      const recorder = recorderRef.current ?? new AudioRecorderService();
      const list = await recorder.listInputDevices();
      setDevices(list);
      if (!selectedDeviceId && list.length > 0) {
        setSelectedDeviceId(list[0].deviceId);
      }
    } catch {
      // Device enumeration can fail before permission is granted; ignore silently,
      // the mic selector will simply show the default device.
    }
  }, [selectedDeviceId]);

  useEffect(() => {
    void refreshDevices();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const startRecording = useCallback(async () => {
    setPartial({ stable: "", tail: "" });
    chunksSentRef.current = 0;
    setChunkStats({ sent: 0, processed: 0, backlog: 0, lastProcessingMs: 0 });
    const recorder = new AudioRecorderService();
    recorderRef.current = recorder;

    const socket = new TranscriptionSocket(
      WS_URL,
      (status) => setConnectionStatus(status),
      handleServerEvent,
    );
    socketRef.current = socket;

    try {
      const nativeSampleRate = await recorder.start(selectedDeviceId, CHUNK_MS, (chunk) => {
        chunksSentRef.current += 1;
        const sent = chunksSentRef.current;
        setChunkStats((prev) => ({ ...prev, sent }));
        // eslint-disable-next-line no-console
        console.debug(`%c[STT] chunk #${sent} sent (${chunk.byteLength} bytes)`, "color:#7c8792");
        socket.sendAudioChunk(chunk);
      });
      socket.connect(nativeSampleRate);
      setIsRecording(true);
      void refreshDevices(); // labels become available after permission grant
    } catch (err) {
      if (err instanceof MicrophoneAccessError) {
        pushError(err.message);
      } else {
        pushError("Failed to start recording.");
      }
      recorder.stop();
      recorderRef.current = null;
    }
  }, [selectedDeviceId, handleServerEvent, pushError, refreshDevices]);

  const stopRecording = useCallback(() => {
    pendingStopRef.current = true;
    setIsFinishing(true);
    socketRef.current?.stopSession();
    recorderRef.current?.stop();
    recorderRef.current = null;
    setIsRecording(false);
    setIsSpeaking(false);
    // Deliberately NOT clearing `partial` here -- the backend may still be
    // draining a real backlog of already-captured audio, and partial/final
    // events should keep landing and updating the transcript until the
    // server confirms it's actually done (see resetStopWatchdog above).
    resetStopWatchdog();
  }, [resetStopWatchdog]);

  const clearTranscript = useCallback(() => {
    setFinalSegments([]);
    setPartial({ stable: "", tail: "" });
  }, []);

  const uploadFile = useCallback(
    async (file: File) => {
      setIsUploading(true);
      setUploadResult(null);
      try {
        const formData = new FormData();
        formData.append("file", file);
        const response = await fetch("/api/transcribe/upload", { method: "POST", body: formData });
        if (!response.ok) {
          const detail = await response.json().catch(() => ({ detail: response.statusText }));
          throw new Error(detail.detail ?? "Upload transcription failed.");
        }
        const result = (await response.json()) as UploadResult;
        setUploadResult(result);
      } catch (err) {
        pushError(err instanceof Error ? err.message : "Upload transcription failed.");
      } finally {
        setIsUploading(false);
      }
    },
    [pushError],
  );

  useEffect(() => {
    return () => {
      recorderRef.current?.stop();
      socketRef.current?.disconnect();
    };
  }, []);

  return {
    connectionStatus,
    isRecording,
    isSpeaking,
    partial,
    finalSegments,
    deviceInfo,
    devices,
    selectedDeviceId,
    setSelectedDeviceId,
    errors,
    startRecording,
    stopRecording,
    clearTranscript,
    isUploading,
    uploadResult,
    uploadFile,
    chunkStats,
    isFinishing,
  };
}
