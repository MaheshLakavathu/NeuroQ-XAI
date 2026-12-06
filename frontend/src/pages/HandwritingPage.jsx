import React, { useState } from 'react';
import { PenTool, Upload, Image as ImageIcon } from 'lucide-react';
import { api } from '../api';

export default function HandwritingPage({ handwritingResult, setHandwritingResult }) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleFile = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError('');
    try {
      const data = await api.analyzeHandwriting(file);
      setHandwritingResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const runDemo = async (type) => {
    setLoading(true);
    setError('');
    try {
      const data = await api.analyzeHandwriting(null, type);
      setHandwritingResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const previewStages = handwritingResult
    ? [
        { label: '1. Resized Input (256×256)', src: handwritingResult.previews.original },
        { label: '2. Grayscale Conversion', src: handwritingResult.previews.grayscale },
        { label: '3. Otsu Binary Threshold', src: handwritingResult.previews.thresholded },
        { label: '4. Stroke Width Distance Map', src: handwritingResult.previews.stroke_width_map },
      ]
    : [];

  return (
    <div className="space-y-6">
      <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-6 shadow-sm">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div>
            <h2 className="text-2xl font-bold text-[#315C4C] flex items-center gap-2">
              <PenTool className="w-6 h-6" /> Handwriting Motor Kinematics Analysis
            </h2>
            <p className="text-sm text-[#1E3A30]/80 mt-1">
              Upload a spiral or wave handwriting image to perform resizing, grayscale conversion, thresholding,
              and extract Stroke Width, Writing Pressure, Texture, and Shape features.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              onClick={() => runDemo('parkinson')}
              disabled={loading}
              className="px-4 py-2 rounded-xl bg-[#F2A7B5] hover:bg-[#e592a2] text-[#1E3A30] font-semibold text-xs transition"
            >
              Load PD Spiral Demo
            </button>
            <button
              onClick={() => runDemo('healthy')}
              disabled={loading}
              className="px-4 py-2 rounded-xl bg-[#315C4C] hover:bg-[#224236] text-[#FFF7E8] font-semibold text-xs transition"
            >
              Load Healthy Spiral Demo
            </button>
          </div>
        </div>

        <label className="mt-5 flex flex-col items-center justify-center border-2 border-dashed border-[#315C4C]/40 hover:border-[#315C4C] rounded-2xl p-8 bg-[#FFF7E8] cursor-pointer transition">
          <Upload className="w-8 h-8 text-[#315C4C] mb-2" />
          <span className="text-sm font-semibold text-[#315C4C]">
            {loading ? 'Running OpenCV preprocessing...' : 'Click to upload handwriting image (.png, .jpg)'}
          </span>
          <input type="file" accept="image/*" onChange={handleFile} className="hidden" />
        </label>

        {error && <p className="mt-3 text-sm text-red-700 font-medium">{error}</p>}
      </div>

      {handwritingResult && (
        <div className="space-y-6">
          {/* Preprocessing Pipeline Visuals */}
          <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-6">
            <div className="flex items-center justify-between mb-4">
              <h3 className="font-bold text-lg text-[#315C4C] flex items-center gap-2">
                <ImageIcon className="w-5 h-5" /> OpenCV Preprocessing Stages
              </h3>
              <span className="text-xs px-3 py-1 rounded-full bg-[#FFF7E8] border border-[#E6DEC8] text-[#315C4C] font-medium">
                {handwritingResult.preprocessing.resized_shape} • {handwritingResult.preprocessing.color_space}
              </span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              {previewStages.map((stage) => (
                <div key={stage.label} className="rounded-xl bg-[#FFF7E8] border border-[#E6DEC8] p-3 text-center">
                  <img
                    src={stage.src}
                    alt={stage.label}
                    className="w-full h-44 object-contain rounded-lg bg-white border border-[#E6DEC8]"
                  />
                  <p className="mt-2 text-xs font-semibold text-[#315C4C]">{stage.label}</p>
                </div>
              ))}
            </div>
          </div>

          {/* Extracted Features */}
          <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-6">
            <h3 className="font-bold text-lg text-[#315C4C] mb-4">Extracted Stroke, Pressure, Texture &amp; Shape Features</h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
              {Object.entries(handwritingResult.features).map(([k, val]) => (
                <div key={k} className="rounded-xl bg-[#FFF7E8] border border-[#E6DEC8] p-3.5 flex items-center justify-between">
                  <div>
                    <div className="text-xs font-mono text-[#315C4C] font-semibold">{k}</div>
                    <div className="text-[11px] text-[#1E3A30]/70">
                      Z-norm: {handwritingResult.normalized_features?.[k]}
                    </div>
                  </div>
                  <span className="text-base font-bold text-[#1E3A30]">{val}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
