import { useCallback, useEffect, useRef, useState } from "react";

interface Picked {
  file: File;
  url: string;
}

/** Holds the picked photo and an object URL for previews, revoked when replaced/unmounted. */
export function useImageFile() {
  const [picked, setPicked] = useState<Picked | null>(null);
  const urlRef = useRef<string | null>(null);

  const setFile = useCallback((file: File | null) => {
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    const url = file ? URL.createObjectURL(file) : null;
    urlRef.current = url;
    setPicked(file && url ? { file, url } : null);
  }, []);

  useEffect(
    () => () => {
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
      urlRef.current = null;
    },
    [],
  );

  return { file: picked?.file ?? null, previewUrl: picked?.url ?? null, setFile };
}
