import { useEffect, useRef, useState } from "react";
import { X, CircleDot } from "lucide-react";

function CameraCapture({ onCapture, onClose }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  const [cameraError, setCameraError] = useState("");

  useEffect(() => {
    let active = true;

    const startCamera = async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment" },
          audio: false,
        });

        if (!active) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = stream;

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      } catch {
        setCameraError("Camera access denied or unavailable.");
      }
    };

    startCamera();

    return () => {
      active = false;

      streamRef.current?.getTracks().forEach((track) => track.stop());

      streamRef.current = null;
    };
  }, []);

  const captureImage = () => {
    const video = videoRef.current;

    if (!video || !video.videoWidth) return;

    const canvas = document.createElement("canvas");

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");

    context.drawImage(video, 0, 0);

    canvas.toBlob(
      (blob) => {
        if (!blob) return;

        const file = new File([blob], "captured-flower.jpg", {
          type: "image/jpeg",
        });

        onCapture(file);
      },
      "image/jpeg",
      0.95,
    );
  };

  return (
    <div className="fixed inset-0 z-[100] bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="bg-white rounded-2xl w-full max-w-2xl p-5">
        <div className="flex justify-between items-center mb-4">
          <h3 className="font-semibold text-lg">Capture Flower</h3>

          <button
            onClick={onClose}
            className="p-2 hover:bg-gray-100 rounded-lg"
          >
            <X size={20} />
          </button>
        </div>

        {cameraError ? (
          <p className="text-red-500 text-center py-16">{cameraError}</p>
        ) : (
          <video
            ref={videoRef}
            autoPlay
            playsInline
            className="w-full max-h-[65vh] object-contain bg-black rounded-xl"
          />
        )}

        <div className="flex justify-center gap-3 mt-5">
          <button
            onClick={captureImage}
            disabled={!!cameraError}
            className="bg-green-600 hover:bg-green-700 disabled:bg-gray-400 text-white px-6 py-3 rounded-xl flex items-center gap-2"
          >
            <CircleDot size={20} />
            Capture Image
          </button>

          <button onClick={onClose} className="border px-6 py-3 rounded-xl">
            Cancel
          </button>
        </div>
      </div>
    </div>
  );
}

export default CameraCapture;
