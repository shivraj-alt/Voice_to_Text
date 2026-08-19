import { useState } from "react";
import { extractMedicalJson } from "../services/extractorClient";

export function JsonOutputPanel({ getText }: { getText: () => string }) {
  const [isLoading, setIsLoading] = useState(false);
  const [json, setJson] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleGenerate = async () => {
    const paragraph = getText().trim();
    if (!paragraph) {
      setError("Nothing to extract yet -- record or upload some speech first.");
      return;
    }
    setIsLoading(true);
    setError(null);
    try {
      const res = await extractMedicalJson(paragraph);
      setJson(res.data);
      if (!res.success) {
        setError(res.error ?? "Partial extraction -- some fields may be null.");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Extraction failed.");
    } finally {
      setIsLoading(false);
    }
  };

  const prettyJson = json ? JSON.stringify(json, null, 2) : "";

  return (
    <div className="panel json-output-panel">
      <div className="panel-header">
        <span className="panel-label">Structured medical JSON</span>
      </div>

      <button className="ghost-button" onClick={handleGenerate} disabled={isLoading}>
        {isLoading ? "Generating…" : "Generate JSON"}
      </button>

      {error && <div className="json-output-error">{error}</div>}

      {json && (
        <>
          <pre className="json-output-scroll">{prettyJson}</pre>
          <div className="transcript-actions">
            <button className="ghost-button" onClick={() => navigator.clipboard.writeText(prettyJson)}>
              Copy JSON
            </button>
          </div>
        </>
      )}

      {!json && !isLoading && !error && (
        <div className="transcript-empty">
          Click "Generate JSON" to extract structured medical data from the transcript above.
        </div>
      )}
    </div>
  );
}
