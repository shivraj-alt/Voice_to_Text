import type { AppError } from "../types";

export function ErrorToast({ errors }: { errors: AppError[] }) {
  if (errors.length === 0) return null;
  return (
    <div className="toast-stack">
      {errors.map((e) => (
        <div className="toast" key={e.id} role="alert">
          {e.message}
        </div>
      ))}
    </div>
  );
}
