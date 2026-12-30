import { Flower2, Sparkles } from "lucide-react";

function Navbar() {
  return (
    <nav className="sticky top-0 z-50 bg-white/90 backdrop-blur-md border-b border-green-100">
      <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className="bg-green-100 p-2 rounded-xl">
            <Flower2 className="text-green-700" size={25} />
          </div>

          <span className="text-xl font-bold text-gray-800">
            Flora<span className="text-green-600">AI</span>
          </span>
        </div>

        <div className="hidden sm:flex items-center gap-2 text-sm text-green-700">
          <Sparkles size={16} />
          AI Flower Recognition
        </div>
      </div>
    </nav>
  );
}

export default Navbar;
