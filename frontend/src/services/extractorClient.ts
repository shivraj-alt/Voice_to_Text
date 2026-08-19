import type { ExtractResponse } from "../types";

/**
 * Calls the medical text extractor backend (separate FastAPI process,
 * proxied at /extract-api -> http://localhost:8001) to turn a transcript
 * paragraph into structured medical JSON.
 */
export async function extractMedicalJson(paragraph: string): Promise<ExtractResponse> {
  const res = await fetch("/extract-api/extract", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paragraph }),
  });

  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body?.detail ?? body?.error ?? detail;
    } catch {
      // response wasn't JSON -- fall back to statusText
    }
    throw new Error(`Extraction failed (${res.status}): ${detail}`);
  }

  return (await res.json()) as ExtractResponse;
}
