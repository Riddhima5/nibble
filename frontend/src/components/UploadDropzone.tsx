import { useId, useRef, useState, type DragEvent } from "react";
import { ACCEPT_ATTR, validateImageFile } from "../lib/image";

interface Props {
  previewUrl: string | null;
  onFile: (file: File) => void;
  onError: (message: string) => void;
  disabled?: boolean;
}

export function UploadDropzone({ previewUrl, onFile, onError, disabled = false }: Props) {
  const fileInput = useRef<HTMLInputElement>(null);
  const cameraInput = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const hintId = useId();

  function accept(files: FileList | null | undefined) {
    const file = files?.[0];
    if (!file) return;
    const problem = validateImageFile(file);
    if (problem) onError(problem);
    else onFile(file);
  }

  function onDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragging(false);
    if (!disabled) accept(e.dataTransfer.files);
  }

  return (
    <div>
      <div
        data-testid="dropzone"
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={`relative flex min-h-64 flex-col items-center justify-center overflow-hidden rounded-3xl border-2 border-dashed p-4 text-center transition ${
          dragging
            ? "border-saffron-500 bg-saffron-50 dark:bg-saffron-950/40"
            : "border-stone-300 bg-stone-50 dark:border-stone-700 dark:bg-stone-900/60"
        }`}
      >
        {previewUrl ? (
          <img
            src={previewUrl}
            alt="Preview of the photo you picked"
            className="max-h-80 w-auto rounded-2xl object-contain shadow"
          />
        ) : (
          <div className="flex flex-col items-center gap-2 py-6">
            <span aria-hidden="true" className="text-5xl">
              📸
            </span>
            <p className="text-lg font-semibold">Drop a photo of your plate here</p>
            <p id={hintId} className="muted text-sm">
              JPEG, PNG or WebP · up to 10 MB · top-down shots work best
            </p>
          </div>
        )}
      </div>

      <div className="mt-4 flex flex-wrap justify-center gap-3">
        <button
          type="button"
          className="btn-secondary"
          onClick={() => fileInput.current?.click()}
          disabled={disabled}
          aria-describedby={previewUrl ? undefined : hintId}
        >
          <span aria-hidden="true">🖼️</span>{" "}
          {previewUrl ? "Choose another photo" : "Choose a photo"}
        </button>
        <button
          type="button"
          className="btn-secondary"
          onClick={() => cameraInput.current?.click()}
          disabled={disabled}
        >
          <span aria-hidden="true">📷</span> Take a photo
        </button>
      </div>

      <input
        ref={fileInput}
        type="file"
        accept={ACCEPT_ATTR}
        className="sr-only"
        tabIndex={-1}
        aria-label="Upload a food photo"
        data-testid="file-input"
        onChange={(e) => {
          accept(e.target.files);
          e.target.value = "";
        }}
      />
      <input
        ref={cameraInput}
        type="file"
        accept="image/*"
        capture="environment"
        className="sr-only"
        tabIndex={-1}
        aria-label="Take a photo of your food"
        onChange={(e) => {
          accept(e.target.files);
          e.target.value = "";
        }}
      />
    </div>
  );
}
