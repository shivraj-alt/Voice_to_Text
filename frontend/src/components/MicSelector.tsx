import type { MicDevice } from "../types";

export function MicSelector({
  devices,
  selectedDeviceId,
  onSelect,
  disabled,
}: {
  devices: MicDevice[];
  selectedDeviceId: string | undefined;
  onSelect: (deviceId: string) => void;
  disabled: boolean;
}) {
  return (
    <select
      className="mic-select"
      value={selectedDeviceId ?? ""}
      onChange={(e) => onSelect(e.target.value)}
      disabled={disabled}
      aria-label="Select microphone"
    >
      {devices.length === 0 && <option value="">Default microphone</option>}
      {devices.map((d) => (
        <option key={d.deviceId} value={d.deviceId}>
          {d.label}
        </option>
      ))}
    </select>
  );
}
