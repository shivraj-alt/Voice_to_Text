import type { ConnectionStatus as Status } from "../types";

const LABELS: Record<Status, string> = {
  connected: "LIVE",
  connecting: "CONNECTING",
  disconnected: "IDLE",
  error: "ERROR",
};

export function ConnectionStatus({ status, device }: { status: Status; device: string | null }) {
  return (
    <div className="topbar-meta">
      {device && <span>{device.toUpperCase()}</span>}
      <span className="status-pill">
        <span className={`status-dot ${status}`} />
        {LABELS[status]}
      </span>
    </div>
  );
}
