import { Upload, Image as ImageIcon, X } from "lucide-react";

function ImageUploader({ image, preview, onImageSelect, onReset }) {
  const handleChange = (e) => {
    const file = e.target.files?.[0];

    if (file) {
      onImageSelect(file);
    }

    e.target.value = "";
  };

  return (
    <div className="bg-white border border-gray-200 rounded-2xl p-6">
      <div className="flex justify-between items-center mb-5">
        <h3 className="font-semibold text-gray-800">Image Preview</h3>

        {image && (
          <button
            onClick={onReset}
            className="text-red-500 hover:bg-red-50 p-2 rounded-lg"
          >
            <X size={19} />
          </button>
        )}
      </div>

      {preview ? (
        <div className="relative bg-gray-50 rounded-xl p-3">
          <img
            src={preview}
            alt="Selected flower"
            className="w-full h-80 object-contain rounded-xl"
          />

          <p className="text-sm text-gray-500 text-center mt-3">
            {image?.name}
          </p>
        </div>
      ) : (
        <label className="cursor-pointer border-2 border-dashed border-green-200 hover:border-green-500 bg-green-50/40 rounded-xl min-h-72 flex flex-col items-center justify-center transition">
          <div className="bg-green-100 p-4 rounded-full">
            <ImageIcon size={35} className="text-green-700" />
          </div>

          <p className="font-medium text-gray-700 mt-4">No image selected</p>

          <p className="text-sm text-gray-400 mt-1">
            Upload a flower image to get started
          </p>

          <span className="mt-4 text-green-700 text-sm font-semibold flex items-center gap-2">
            <Upload size={17} />
            Choose Image
          </span>

          <input
            type="file"
            accept="image/jpeg,image/png,image/webp,image/bmp"
            onChange={handleChange}
            className="hidden"
          />
        </label>
      )}
    </div>
  );
}

export default ImageUploader;
