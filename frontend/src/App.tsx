import { useState } from "react";
import { ConnectionStatus } from "./components/ConnectionStatus";
import { ErrorToast } from "./components/ErrorToast";
import { JsonOutputPanel } from "./components/JsonOutputPanel";
import { MicSelector } from "./components/MicSelector";
import { Recorder } from "./components/Recorder";
import { TranscriptPanel } from "./components/TranscriptPanel";
import { UploadPanel } from "./components/UploadPanel";
import { useWebSocketAudio } from "./hooks/useWebSocketAudio";

type Tab = "live" | "upload";

export default function App() {
  const [tab, setTab] = useState<Tab>("live");
  const {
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
  } = useWebSocketAudio();

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">STT</span>
          <span className="brand-title">Real-Time Transcription Console</span>
        </div>
        <ConnectionStatus status={connectionStatus} device={deviceInfo?.device ?? null} />
      </header>

      <div className="tab-row">
        <button className={`tab-button ${tab === "live" ? "active" : ""}`} onClick={() => setTab("live")}>
          01 · Live microphone
        </button>
        <button className={`tab-button ${tab === "upload" ? "active" : ""}`} onClick={() => setTab("upload")}>
          02 · Upload file
        </button>
      </div>

      <div className="main-grid">
        {tab === "live" && (
          <>
            <div className="panel">
              <div className="panel-header">
                <span className="panel-label">Input</span>
              </div>
              <div className="control-row">
                <MicSelector
                  devices={devices}
                  selectedDeviceId={selectedDeviceId}
                  onSelect={setSelectedDeviceId}
                  disabled={isRecording}
                />
              </div>
              <div style={{ height: 14 }} />
              <Recorder
                isRecording={isRecording}
                isSpeaking={isSpeaking}
                connected={connectionStatus === "connected"}
                onStart={startRecording}
                onStop={stopRecording}
              />
              {isFinishing && (
                <div className="finishing-banner">
                  Finishing up — the server is still processing audio you already recorded
                  {chunkStats.backlog > 0 ? ` (${chunkStats.backlog} chunk(s) left in queue)` : ""}. The
                  transcript below will keep updating until it's done.
                </div>
              )}
              {(isRecording || isFinishing) && (
                <div className="chunk-diagnostics" title="Also logged in full to the browser DevTools console">
                  chunks: {chunkStats.sent} sent · {chunkStats.processed} processed
                  {chunkStats.backlog > 0 && <span className="chunk-backlog"> · backlog {chunkStats.backlog}</span>}
                  {chunkStats.lastProcessingMs > 0 && ` · last pass ${chunkStats.lastProcessingMs}ms`}
                </div>
              )}
            </div>

            <div className="panel-stack">
              <TranscriptPanel segments={finalSegments} partial={partial} onClear={clearTranscript} />
              <JsonOutputPanel getText={() => finalSegments.map((s) => s.text).join(" ")} />
            </div>
          </>
        )}

        {tab === "upload" && (
          <div className="panel-stack">
            <UploadPanel onUpload={uploadFile} isUploading={isUploading} result={uploadResult} />
            <JsonOutputPanel getText={() => uploadResult?.text ?? ""} />
          </div>
        )}
      </div>

      <div className="footnote">
        Faster-Whisper (Small) · DeepFilterNet2 · Silero VAD — {deviceInfo?.denoising ? "denoising on" : "denoising off"}
      </div>

      <ErrorToast errors={errors} />
    </div>
  );
}
