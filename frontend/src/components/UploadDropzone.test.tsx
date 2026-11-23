import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { imageFile } from "../test/fixtures";
import { UploadDropzone } from "./UploadDropzone";

function setup(previewUrl: string | null = null) {
  const onFile = vi.fn();
  const onError = vi.fn();
  render(<UploadDropzone previewUrl={previewUrl} onFile={onFile} onError={onError} />);
  return { onFile, onError };
}

describe("UploadDropzone", () => {
  it("accepts a JPEG chosen with the file picker", async () => {
    const { onFile, onError } = setup();
    const file = imageFile();
    await userEvent.upload(screen.getByLabelText("Upload a food photo"), file);
    expect(onFile).toHaveBeenCalledWith(file);
    expect(onError).not.toHaveBeenCalled();
  });

  it("rejects unsupported file types with a friendly message", () => {
    const { onFile, onError } = setup();
    fireEvent.change(screen.getByLabelText("Upload a food photo"), {
      target: { files: [imageFile("notes.pdf", "application/pdf")] },
    });
    expect(onFile).not.toHaveBeenCalled();
    expect(onError).toHaveBeenCalledWith(expect.stringMatching(/JPEG, PNG or WebP/));
  });

  it("rejects files over 10 MB", () => {
    const { onFile, onError } = setup();
    fireEvent.change(screen.getByLabelText("Upload a food photo"), {
      target: { files: [imageFile("huge.png", "image/png", 11 * 1024 * 1024)] },
    });
    expect(onFile).not.toHaveBeenCalled();
    expect(onError).toHaveBeenCalledWith(expect.stringMatching(/limit is 10 MB/));
  });

  it("accepts a dropped image", () => {
    const { onFile } = setup();
    const file = imageFile("drop.webp", "image/webp");
    fireEvent.drop(screen.getByTestId("dropzone"), { dataTransfer: { files: [file] } });
    expect(onFile).toHaveBeenCalledWith(file);
  });

  it("offers camera capture on mobile", () => {
    setup();
    const camera = screen.getByLabelText("Take a photo of your food");
    expect(camera).toHaveAttribute("capture", "environment");
    expect(screen.getByRole("button", { name: /take a photo/i })).toBeInTheDocument();
  });

  it("shows the preview with alt text", () => {
    setup("blob:preview");
    expect(screen.getByAltText(/preview of the photo/i)).toHaveAttribute("src", "blob:preview");
    expect(screen.getByRole("button", { name: /choose another photo/i })).toBeInTheDocument();
  });
});
