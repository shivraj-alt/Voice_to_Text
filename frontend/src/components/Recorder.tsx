import { useEffect, useState } from "react";

const BAR_COUNT = 5;

/** Signature element: a hardware-VU-meter-style bar display that reflects
 * live VAD speech state, giving the operator direct visual confirmation
 * that the pipeline is hearing them -- not just that the mic is "on".
 */
function SignalMeter({ active, speaking }: { active: boolean; speaking: boolean }) {
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!speaking) return;
    const id = setInterval(() => setTick((t) => t + 1), 140);
    return () => clearInterval(id);
  }, [speaking]);

  return (
    <div className="signal-meter" aria-hidden="true">
      {Array.from({ length: BAR_COUNT }).map((_, i) => {
        const base = 6;
        const seedHeight = speaking ? base + ((tick + i * 3) % 5) * 5 : active ? 8 : 5;
        return (
          <div
            key={i}
            className={`signal-bar ${speaking || (active && i === 2) ? "active" : ""}`}
            style={{ height: `${seedHeight}px` }}
          />
        );
      })}
    </div>
  );
}

export function Recorder({
  isRecording,
  isSpeaking,
  connected,
  onStart,
  onStop,
}: {
  isRecording: boolean;
  isSpeaking: boolean;
  connected: boolean;
  onStart: () => void;
  onStop: () => void;
}) {
  return (
    <div className="control-row">
      <button
        className={`record-button ${isRecording ? "recording" : ""}`}
        onClick={isRecording ? onStop : onStart}
      >
        <span className="record-dot" />
        {isRecording ? "Stop recording" : "Start recording"}
      </button>

      <SignalMeter active={isRecording && connected} speaking={isSpeaking} />

      {isRecording && (
        <span className="speaking-tag">
          <span>{isSpeaking ? "● speech detected" : "○ listening for speech"}</span>
        </span>
      )}
    </div>
  );
}
