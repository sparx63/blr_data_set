import { useEffect, useState } from "react";
import { mediaKindUrl } from "../api/client";
import { useMediaStatusQuery } from "../api/queries";

function omittedMessage(status?: string, detail?: string) {
  if (detail) return detail;
  if (status === "media not included") return "Preview omitted from the compact demo bundle.";
  return "Preview is not included for this observation.";
}

export function MediaImage({
  obsId,
  kind,
  alt,
  className = "",
}: {
  obsId: string;
  kind: "image" | "crop" | "spectrogram";
  alt: string;
  className?: string;
}) {
  const status = useMediaStatusQuery(obsId);
  const ext = kind === "spectrogram" ? ".png" : ".jpg";
  const src = mediaKindUrl(kind, obsId, ext);

  if (status.isLoading) return <p className="text-sm text-muted">Checking preview…</p>;
  if (status.error) return <p className="text-sm text-muted">Could not check whether a preview is included.</p>;
  if (!status.data?.media_included) {
    return (
      <div className="rounded-lg border border-dashed border-line bg-paper p-4 text-sm text-muted">
        {omittedMessage(status.data?.status, status.data?.detail)}
      </div>
    );
  }
  const files = status.data.files ?? [];
  const wanted = files.some((f) => f.startsWith(`${kind}/`));
  if (files.length > 0 && !wanted) {
    return (
      <div className="rounded-lg border border-dashed border-line bg-paper p-4 text-sm text-muted">
        This preview is not in the compact demo bundle.
      </div>
    );
  }
  return <img src={src} alt={alt} className={`max-h-80 w-full rounded-lg object-contain bg-stone-100 ${className}`} />;
}

export function AudioClip({ obsId }: { obsId: string }) {
  const status = useMediaStatusQuery(obsId);
  if (status.isLoading) return <p className="text-sm text-muted">Checking audio…</p>;
  if (!status.data?.media_included) {
    return (
      <div className="rounded-lg border border-dashed border-line bg-paper p-4 text-sm text-muted">
        {omittedMessage(status.data?.status, status.data?.detail)}
      </div>
    );
  }
  const files = status.data.files ?? [];
  const hasOgg = files.some((f) => f.endsWith(".ogg"));
  const hasMp3 = files.some((f) => f.endsWith(".mp3"));
  if (files.length > 0 && !hasOgg && !hasMp3) {
    return (
      <div className="rounded-lg border border-dashed border-line bg-paper p-4 text-sm text-muted">
        Audio is not in the compact demo bundle.
      </div>
    );
  }
  return (
    <audio controls className="w-full" preload="none">
      {hasOgg || files.length === 0 ? <source src={mediaKindUrl("audio", obsId, ".ogg")} type="audio/ogg" /> : null}
      {hasMp3 || files.length === 0 ? <source src={mediaKindUrl("audio", obsId, ".mp3")} type="audio/mpeg" /> : null}
      Your browser cannot play this audio.
    </audio>
  );
}

export function CameraFrame({
  obsId,
  bbox,
}: {
  obsId: string;
  bbox?: number[] | null;
}) {
  const status = useMediaStatusQuery(obsId);
  const [size, setSize] = useState({ w: 0, h: 0 });

  useEffect(() => {
    setSize({ w: 0, h: 0 });
  }, [obsId]);

  if (status.isLoading) return <p className="text-sm text-muted">Checking photo…</p>;
  if (!status.data?.media_included) {
    return (
      <div className="rounded-lg border border-dashed border-line bg-paper p-4 text-sm text-muted">
        {omittedMessage(status.data?.status, status.data?.detail)}
      </div>
    );
  }

  return (
    <div className="relative overflow-hidden rounded-lg bg-stone-100">
      <img
        src={mediaKindUrl("image", obsId, ".jpg")}
        alt={`Camera trap photo ${obsId}`}
        className="block w-full"
        onLoad={(e) => setSize({ w: e.currentTarget.clientWidth, h: e.currentTarget.clientHeight })}
      />
      {bbox && bbox.length === 4 && size.w > 0 ? (
        <div
          className="pointer-events-none absolute border-2 border-forest"
          style={{
            left: bbox[0] * size.w,
            top: bbox[1] * size.h,
            width: bbox[2] * size.w,
            height: bbox[3] * size.h,
          }}
          aria-hidden
        />
      ) : null}
    </div>
  );
}
