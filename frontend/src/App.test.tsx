import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { validateFile } from "./api/client";

function json(body: unknown, status = 200) {
  return Promise.resolve(new Response(JSON.stringify(body), { status }));
}

describe("validateFile", () => {
  it("accepts a small JPEG", () => {
    expect(validateFile(new File(["x"], "a.jpg", { type: "image/jpeg" }))).toBeNull();
  });
  it("rejects other types", () => {
    expect(validateFile(new File(["x"], "a.gif", { type: "image/gif" }))).toMatch(/JPEG/);
  });
});

describe("App", () => {
  beforeEach(() => {
    URL.createObjectURL = vi.fn(() => "blob:preview");
    URL.revokeObjectURL = vi.fn();
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        if (url.endsWith("/health")) return json({ status: "ok", model_loaded: true, version: "1.0.0" });
        if (url.endsWith("/model"))
          return json({
            model_version: "v1",
            class_names: ["happy", "sad"],
            image_size: 256,
            threshold: 0.5,
            test_metrics: { accuracy: 0.9 },
          });
        if (url.endsWith("/predict"))
          return json({ label: "sad", confidence: 0.83, probabilities: { happy: 0.17, sad: 0.83 }, latency_ms: 42 });
        return json({ detail: "not found" }, 404);
      }),
    );
  });
  afterEach(() => vi.unstubAllGlobals());

  it("shows model status and held-out accuracy", async () => {
    render(<App />);
    expect(await screen.findByText("model ready")).toBeInTheDocument();
    expect(await screen.findByText(/held-out accuracy 90.0%/)).toBeInTheDocument();
  });

  it("uploads an image and shows the prediction", async () => {
    const { container } = render(<App />);
    const input = container.querySelector('input[type="file"]') as HTMLInputElement;
    fireEvent.change(input, { target: { files: [new File(["x"], "face.png", { type: "image/png" })] } });
    await waitFor(() => expect(screen.getAllByText("83.0%", { selector: "dd" })).toHaveLength(2));
    expect(screen.getByText("sad", { selector: ".result__verdict" })).toBeInTheDocument();
  });

  it("shows server errors", async () => {
    vi.mocked(fetch).mockImplementation((url) =>
      String(url).endsWith("/predict")
        ? json({ detail: "File is not a readable image" }, 400)
        : json({ status: "ok", model_loaded: true, version: "1.0.0" }),
    );
    const { container } = render(<App />);
    const input = container.querySelector('input[type="file"]') as HTMLInputElement;
    fireEvent.change(input, { target: { files: [new File(["x"], "face.png", { type: "image/png" })] } });
    expect(await screen.findByRole("alert")).toHaveTextContent("File is not a readable image");
  });
});
