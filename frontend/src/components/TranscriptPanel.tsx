import { useEffect, useRef } from "react";
import type { FinalSegment } from "../types";

function formatTimestamp(ms: number): string {
  const totalSeconds = Math.floor(ms / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}:${seconds.toString().padStart(2, "0")}`;
}

export function TranscriptPanel({
  segments,
  partial,
  onClear,
}: {
  segments: FinalSegment[];
  partial: { stable: string; tail: string };
  onClear: () => void;
}) {
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [segments, partial]);

  const isEmpty = segments.length === 0 && !partial.stable && !partial.tail;

  return (
    <div className="panel transcript-panel">
      <div className="panel-header">
        <span className="panel-label">Live transcript</span>
      </div>

      <div className="transcript-scroll" ref={scrollRef}>
        {isEmpty && (
          <div className="transcript-empty">
            Start recording, or upload a file below — transcribed text appears here as it's spoken.
          </div>
        )}
        {segments.map((seg) => (
          <span key={seg.id} className="segment">
            {seg.text}{" "}
            <span className="segment-meta" title={`confidence ${(seg.confidence * 100).toFixed(0)}%`}>
              {formatTimestamp(seg.startMs)}
            </span>{" "}
          </span>
        ))}
        {/* Confirmed words (unchanged across the last two updates) render
            solid; the tail Whisper is still actively revising renders
            dimmed, so the transcript stops visibly rewriting itself. */}
        {partial.stable && <span className="partial-stable">{partial.stable} </span>}
        {partial.tail && <span className="partial-text">{partial.tail}</span>}
      </div>

      {(segments.length > 0 || partial.stable || partial.tail) && (
        <div className="transcript-actions">
          <button className="ghost-button" onClick={onClear}>
            Clear transcript
          </button>
          <button
            className="ghost-button"
            onClick={() =>
              navigator.clipboard.writeText(segments.map((s) => s.text).join(" "))
            }
          >
            Copy text
          </button>
        </div>
      )}
    </div>
  );
}
