import { useRef, useState, type DragEvent, type KeyboardEvent } from "react";
import { ACCEPTED_TYPES, MAX_UPLOAD_MB } from "../api/client";

interface Props {
  previewUrl: string | null;
  onFile: (file: File) => void;
  disabled?: boolean;
}

export function Dropzone({ previewUrl, onFile, disabled }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const open = () => !disabled && input.current?.click();

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file && !disabled) onFile(file);
  };

  const onKey = (e: KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      open();
    }
  };

  return (
    <div
      className={`dropzone ${dragging ? "dropzone--over" : ""} ${previewUrl ? "dropzone--filled" : ""}`}
      role="button"
      tabIndex={0}
      aria-label="Choose or drop an image to classify"
      aria-disabled={disabled}
      onClick={open}
      onKeyDown={onKey}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
    >
      <input
        ref={input}
        type="file"
        accept={ACCEPTED_TYPES.join(",")}
        hidden
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onFile(file);
          e.target.value = "";
        }}
      />
      {previewUrl ? (
        <img src={previewUrl} alt="Selected image" className="dropzone__img" />
      ) : (
        <div className="dropzone__empty">
          <span className="dropzone__mark" aria-hidden="true">+</span>
          <p className="dropzone__title">Drop a face here</p>
          <p className="dropzone__hint">
            or click to browse · JPEG, PNG, BMP, WebP · up to {MAX_UPLOAD_MB} MB
          </p>
        </div>
      )}
      <span className="dropzone__corner dropzone__corner--tl" aria-hidden="true" />
      <span className="dropzone__corner dropzone__corner--br" aria-hidden="true" />
    </div>
  );
}
