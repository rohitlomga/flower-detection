import { useEffect, useState } from "react";

import { Camera, Upload, Sparkles, LoaderCircle } from "lucide-react";

import Navbar from "../components/Navbar";
import ImageUploader from "../components/ImageUploader";
import CameraCapture from "../components/CameraCapture";
import PredictionResult from "../components/PredictionResult";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

function Home() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState("");

  const [cameraOpen, setCameraOpen] = useState(false);

  const [loading, setLoading] = useState(false);

  const [result, setResult] = useState(null);

  const [error, setError] = useState("");

  // STEP 1: Select image

  const handleImageSelect = (file) => {
    if (!file.type.startsWith("image/")) {
      setError("Please select a valid image.");
      return;
    }

    if (loading) return;

    setImage(file);

    setPreview(URL.createObjectURL(file));

    setResult(null);

    setError("");
  };

  // STEP 2: Reset image and result

  const handleReset = () => {
    if (loading) return;

    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setImage(null);
    setPreview("");
    setResult(null);
    setError("");
  };

  // STEP 3: Capture image from camera

  const handleCapture = (file) => {
    setCameraOpen(false);

    handleImageSelect(file);
  };

  // STEP 4: Send image to FastAPI

  const identifyFlower = async () => {
    if (!image) {
      setError("Please select an image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      // Create FormData

      const formData = new FormData();

      formData.append("file", image);

      // Send POST request to FastAPI

      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      // Convert response into JSON

      const data = await response.json();

      // Check API response

      if (!response.ok) {
        throw new Error(data.detail || "Flower prediction failed.");
      }

      // Check prediction result

      if (!data.success || !data.prediction) {
        throw new Error("Invalid prediction response.");
      }

      // Store prediction result

      setResult(data.prediction);
    } catch (err) {
      console.error("Prediction error:", err);

      setError(err.message || "Unable to connect to the prediction server.");
    } finally {
      setLoading(false);
    }
  };

  // STEP 5: Clean up preview URL

  useEffect(() => {
    return () => {
      if (preview) {
        URL.revokeObjectURL(preview);
      }
    };
  }, [preview]);

  return (
    <div className="min-h-screen bg-[#f8faf7]">
      <Navbar />

      <main className="max-w-6xl mx-auto px-5 py-12">
        {/* Hero Section */}

        <section className="text-center mb-12">
          <span className="inline-flex items-center gap-2 bg-green-100 text-green-700 px-4 py-2 rounded-full text-xs font-bold tracking-wider">
            <Sparkles size={14} />
            AI POWERED FLOWER DETECTION
          </span>

          <h1 className="text-4xl md:text-5xl font-bold text-gray-800 mt-6">
            Discover the beauty
            <br />
            <span className="text-green-600">of every flower.</span>
          </h1>

          <p className="text-gray-500 max-w-xl mx-auto mt-5 leading-relaxed">
            Upload a photograph or capture a flower using your camera. Let Flora
            AI help you identify its category.
          </p>
        </section>

        {/* Action Cards */}

        <section className="grid sm:grid-cols-2 gap-5 mb-7">
          <button
            onClick={() => {
              document.getElementById("flower-upload").click();
            }}
            disabled={loading}
            className="bg-white border border-gray-200 rounded-2xl p-6 text-left hover:border-green-500 hover:shadow-md transition disabled:opacity-50"
          >
            <div className="bg-green-100 text-green-700 w-12 h-12 flex items-center justify-center rounded-xl mb-4">
              <Upload size={25} />
            </div>

            <h3 className="text-lg font-semibold">Upload Image</h3>

            <p className="text-sm text-gray-500 mt-2">
              Choose a flower image from your device.
            </p>
          </button>

          <button
            onClick={() => setCameraOpen(true)}
            disabled={loading}
            className="bg-white border border-gray-200 rounded-2xl p-6 text-left hover:border-green-500 hover:shadow-md transition disabled:opacity-50"
          >
            <div className="bg-green-100 text-green-700 w-12 h-12 flex items-center justify-center rounded-xl mb-4">
              <Camera size={25} />
            </div>

            <h3 className="text-lg font-semibold">Use Camera</h3>

            <p className="text-sm text-gray-500 mt-2">
              Capture a flower photograph directly.
            </p>
          </button>
        </section>

        {/* Hidden File Input */}

        <input
          id="flower-upload"
          type="file"
          accept="image/jpeg,image/png,image/webp"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];

            if (file) {
              handleImageSelect(file);
            }

            e.target.value = "";
          }}
        />

        {/* Main Content */}

        <section className="grid lg:grid-cols-[1.5fr_1fr] gap-6">
          <div>
            <ImageUploader
              image={image}
              preview={preview}
              onImageSelect={handleImageSelect}
              onReset={handleReset}
            />

            {/* Identify Button */}

            <button
              disabled={!image || loading}
              onClick={identifyFlower}
              className="w-full mt-5 bg-green-600 hover:bg-green-700 disabled:bg-gray-300 disabled:cursor-not-allowed text-white font-semibold py-4 rounded-xl flex items-center justify-center gap-2 transition"
            >
              {loading ? (
                <>
                  <LoaderCircle className="animate-spin" />
                  Analyzing Flower...
                </>
              ) : (
                <>
                  <Sparkles size={20} />
                  Identify Flower
                </>
              )}
            </button>

            {/* Error Message */}

            {error && (
              <p className="text-red-600 text-sm mt-3 text-center">{error}</p>
            )}
          </div>

          {/* Prediction Result */}

          <div>
            <PredictionResult result={result} />
          </div>
        </section>

        {/* Supported Classes */}

        <section className="mt-12 text-center">
          <h3 className="font-semibold text-gray-700">
            Supported Flower Categories
          </h3>

          <p className="text-sm text-gray-500 mt-2">
            Our dataset currently includes 10 flower categories.
          </p>

          <div className="flex flex-wrap justify-center gap-3 mt-5">
            {[
              "Aster",
              "Daisy",
              "Iris",
              "Lavender",
              "Lily",
              "Marigold",
              "Orchid",
              "Poppy",
              "Rose",
              "Sunflower",
            ].map((flower) => (
              <span
                key={flower}
                className="bg-white border border-green-100 px-4 py-2 rounded-full text-sm text-green-700"
              >
                {flower}
              </span>
            ))}
          </div>
        </section>
      </main>

      {/* Footer */}

      <footer className="border-t bg-white mt-16 py-6 text-center">
        <p className="text-sm text-gray-500">
          Flora AI © 2026 | Powered by Deep Learning
        </p>
      </footer>

      {/* Camera Modal */}

      {cameraOpen && (
        <CameraCapture
          onCapture={handleCapture}
          onClose={() => setCameraOpen(false)}
        />
      )}
    </div>
  );
}

export default Home;
