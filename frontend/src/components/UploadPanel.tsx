import { useRef, useState } from "react";
import type { UploadResult } from "../types";

const ACCEPTED = ".wav,.mp3,.flac,.m4a,.ogg";

export function UploadPanel({
  onUpload,
  isUploading,
  result,
}: {
  onUpload: (file: File) => void;
  isUploading: boolean;
  result: UploadResult | null;
}) {
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFiles = (files: FileList | null) => {
    if (files && files[0]) onUpload(files[0]);
  };

  return (
    <div className="panel">
      <div className="panel-header">
        <span className="panel-label">Transcribe an audio file</span>
      </div>

      <div
        className={`dropzone ${dragOver ? "dragover" : ""}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          handleFiles(e.dataTransfer.files);
        }}
        role="button"
        tabIndex={0}
      >
        {isUploading ? (
          <span>Transcribing… this can take a moment for longer files.</span>
        ) : (
          <>
            <div>Drop an audio file here, or click to browse</div>
            <div className="dropzone-formats">WAV · MP3 · FLAC · M4A · OGG</div>
          </>
        )}
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPTED}
          hidden
          onChange={(e) => handleFiles(e.target.files)}
        />
      </div>

      {result && (
        <div className="upload-result">
          <div>{result.text || <span className="transcript-empty">No speech detected.</span>}</div>
          <div className="upload-result-meta">
            {result.language.toUpperCase()} · {result.duration_seconds.toFixed(1)}s · {result.device_used}
          </div>
        </div>
      )}
    </div>
  );
}
