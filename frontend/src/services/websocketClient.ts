import type { ServerEvent } from "../types";

export type WSStatusHandler = (status: "connecting" | "connected" | "disconnected" | "error") => void;
export type WSEventHandler = (event: ServerEvent) => void;

const HEARTBEAT_INTERVAL_MS = 15000;
const MAX_RECONNECT_DELAY_MS = 8000;

export class TranscriptionSocket {
  private ws: WebSocket | null = null;
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private reconnectAttempt = 0;
  private manuallyClosed = false;
  private sourceSampleRate = 16000;

  constructor(
    private url: string,
    private onStatus: WSStatusHandler,
    private onEvent: WSEventHandler,
  ) {}

  connect(sourceSampleRate: number): void {
    this.manuallyClosed = false;
    this.sourceSampleRate = sourceSampleRate;
    this._openSocket();
  }

  private _openSocket(): void {
    this.onStatus("connecting");
    const ws = new WebSocket(this.url);
    ws.binaryType = "arraybuffer";
    this.ws = ws;

    ws.onopen = () => {
      this.reconnectAttempt = 0;
      ws.send(JSON.stringify({ type: "init", sample_rate: this.sourceSampleRate }));
      this.onStatus("connected");
      this._startHeartbeat();
    };

    ws.onmessage = (event: MessageEvent) => {
      if (typeof event.data === "string") {
        try {
          const parsed = JSON.parse(event.data) as ServerEvent;
          this.onEvent(parsed);
        } catch {
          // Ignore malformed frames rather than crashing the session.
        }
      }
    };

    ws.onerror = () => {
      this.onStatus("error");
    };

    ws.onclose = () => {
      this._stopHeartbeat();
      this.onStatus("disconnected");
      if (!this.manuallyClosed) {
        this._scheduleReconnect();
      }
    };
  }

  private _scheduleReconnect(): void {
    const delay = Math.min(MAX_RECONNECT_DELAY_MS, 500 * 2 ** this.reconnectAttempt);
    this.reconnectAttempt += 1;
    this.reconnectTimer = setTimeout(() => this._openSocket(), delay);
  }

  private _startHeartbeat(): void {
    this._stopHeartbeat();
    this.heartbeatTimer = setInterval(() => {
      if (this.ws?.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ type: "ping" }));
      }
    }, HEARTBEAT_INTERVAL_MS);
  }

  private _stopHeartbeat(): void {
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  sendAudioChunk(chunk: ArrayBuffer): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(chunk);
    }
  }

  stopSession(): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "stop" }));
    }
  }

  disconnect(): void {
    this.manuallyClosed = true;
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
    this._stopHeartbeat();
    this.ws?.close();
    this.ws = null;
  }

  get isConnected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }
}
