import { Sparkles, Flower2, AlertTriangle } from "lucide-react";

const CONFIDENCE_THRESHOLD = 60;

function PredictionResult({ result }) {
  // No prediction available
  if (!result) {
    return (
      <div className="bg-white border rounded-2xl p-6">
        <h3 className="font-semibold text-gray-800 mb-5">Prediction Result</h3>

        <div className="text-center py-10">
          <Flower2 size={45} className="mx-auto text-green-300" />

          <p className="text-gray-500 mt-4">
            Your prediction will appear here.
          </p>

          <p className="text-xs text-gray-400 mt-2">
            Select an image to get started.
          </p>
        </div>
      </div>
    );
  }

  const flowerName = result.flower_name;

  const confidence = Number(result.confidence);

  // Check whether confidence is sufficient
  const isIdentified =
    Number.isFinite(confidence) && confidence >= CONFIDENCE_THRESHOLD;

  // LOW CONFIDENCE RESULT
  if (!isIdentified) {
    return (
      <div className="bg-orange-50 border border-orange-200 rounded-2xl p-6">
        <div className="flex items-center gap-2 text-orange-700">
          <AlertTriangle size={21} />

          <span className="font-semibold">Flower Not Identified</span>
        </div>

        <div className="text-center py-8">
          <Flower2 size={55} className="mx-auto text-orange-400" />

          <h2 className="text-2xl font-bold text-gray-800 mt-5">
            Uncertain Result
          </h2>

          <p className="text-gray-600 mt-3 leading-relaxed">
            We couldn't confidently identify this image as one of our supported
            flowers.
          </p>

          <div className="mt-6">
            <p className="text-sm text-gray-500">Model confidence</p>

            <p className="text-2xl font-bold text-orange-600 mt-1">
              {Number.isFinite(confidence)
                ? `${confidence.toFixed(2)}%`
                : "Unavailable"}
            </p>
          </div>

          <div className="bg-orange-100 rounded-xl p-4 mt-6 text-left">
            <p className="text-sm font-semibold text-orange-800">
              Try these suggestions:
            </p>

            <ul className="text-sm text-orange-700 mt-2 space-y-2">
              <li>• Upload a clear flower photograph.</li>

              <li>• Make sure the flower is visible.</li>

              <li>• Avoid blurry or dark images.</li>

              <li>• Try an image from our supported categories.</li>
            </ul>
          </div>
        </div>
      </div>
    );
  }

  // SUCCESSFUL IDENTIFICATION

  const confidenceLevel =
    confidence >= 80 ? "High Confidence" : "Moderate Confidence";

  return (
    <div className="bg-green-50 border border-green-200 rounded-2xl p-6">
      <div className="flex items-center gap-2 text-green-700">
        <Sparkles size={20} />

        <span className="font-semibold">Prediction Result</span>
      </div>

      <h2 className="text-3xl font-bold text-gray-800 mt-5 capitalize">
        {flowerName}
      </h2>

      <span className="inline-block mt-3 bg-green-100 text-green-700 px-3 py-1 rounded-full text-xs font-semibold">
        {confidenceLevel}
      </span>

      <p className="text-gray-600 mt-4">Confidence: {confidence.toFixed(2)}%</p>

      <div className="bg-gray-200 h-2 rounded-full mt-3 overflow-hidden">
        <div
          className="bg-green-600 h-full rounded-full transition-all duration-500"
          style={{
            width: `${confidence}%`,
          }}
        />
      </div>

      <p className="text-xs text-gray-500 mt-3">
        Predicted class index: {result.predicted_index}
      </p>
    </div>
  );
}

export default PredictionResult;
