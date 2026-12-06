import React, { useState } from 'react';
import { Mic, Upload, CheckCircle2, Waves } from 'lucide-react';
import { api } from '../api';

export default function SpeechPage({ speechResult, setSpeechResult }) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleFile = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError('');
    try {
      const data = await api.analyzeSpeech(file);
      setSpeechResult(data);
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
      const data = await api.analyzeSpeech(null, type);
      setSpeechResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-6 shadow-sm">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div>
            <h2 className="text-2xl font-bold text-[#315C4C] flex items-center gap-2">
              <Mic className="w-6 h-6" /> Speech Acoustic Biomarker Analysis
            </h2>
            <p className="text-sm text-[#1E3A30]/80 mt-1">
              Upload a sustained-vowel <code className="font-mono">.wav</code> recording to run noise removal, normalization,
              and extract MFCC, Jitter, Shimmer, Fundamental Frequency (F0), and HNR.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              onClick={() => runDemo('parkinson')}
              disabled={loading}
              className="px-4 py-2 rounded-xl bg-[#F2A7B5] hover:bg-[#e592a2] text-[#1E3A30] font-semibold text-xs transition"
            >
              Load PD Voice Demo
            </button>
            <button
              onClick={() => runDemo('healthy')}
              disabled={loading}
              className="px-4 py-2 rounded-xl bg-[#315C4C] hover:bg-[#224236] text-[#FFF7E8] font-semibold text-xs transition"
            >
              Load Healthy Voice Demo
            </button>
          </div>
        </div>

        <label className="mt-5 flex flex-col items-center justify-center border-2 border-dashed border-[#315C4C]/40 hover:border-[#315C4C] rounded-2xl p-8 bg-[#FFF7E8] cursor-pointer transition">
          <Upload className="w-8 h-8 text-[#315C4C] mb-2" />
          <span className="text-sm font-semibold text-[#315C4C]">
            {loading ? 'Processing acoustic signal...' : 'Click to upload voice recording (.wav)'}
          </span>
          <input type="file" accept=".wav,audio/wav" onChange={handleFile} className="hidden" />
        </label>

        {error && <p className="mt-3 text-sm text-red-700 font-medium">{error}</p>}
      </div>

      {speechResult && (
        <div className="space-y-6">
          {/* Preprocessing & Waveform */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-5 space-y-2">
              <div className="flex items-center gap-2 text-[#315C4C] font-bold">
                <CheckCircle2 className="w-5 h-5" /> Denoising &amp; Normalization
              </div>
              <div className="text-xs space-y-1.5 text-[#1E3A30]/85 pt-2">
                <p><strong>Source:</strong> {speechResult.source}</p>
                <p><strong>Sample Rate:</strong> {speechResult.sample_rate} Hz ({speechResult.duration_sec}s)</p>
                <p><strong>Filter:</strong> {speechResult.preprocessing.noise_removal}</p>
                <p><strong>Noise Floor:</strong> {speechResult.preprocessing.noise_floor_db} dB</p>
                <p><strong>SNR Gain:</strong> +{speechResult.preprocessing.snr_gain_db} dB</p>
                <p><strong>Scaling:</strong> {speechResult.preprocessing.normalization}</p>
              </div>
            </div>

            <div className="lg:col-span-2 rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-5">
              <div className="flex items-center gap-2 text-[#315C4C] font-bold mb-3">
                <Waves className="w-5 h-5" /> Cleaned Voice Envelope
              </div>
              <div className="h-36 flex items-end gap-[2px] bg-[#FFF7E8] p-3 rounded-xl border border-[#E6DEC8]">
                {(speechResult.waveform_preview || []).map((amp, idx) => (
                  <div
                    key={idx}
                    style={{ height: `${Math.max(8, Math.min(100, amp * 100))}%` }}
                    className="flex-1 rounded-t bg-[#315C4C] hover:bg-[#F2A7B5] transition-colors"
                    title={`Frame ${idx + 1}: ${amp}`}
                  />
                ))}
              </div>
            </div>
          </div>

          {/* Extracted Features Table */}
          <div className="rounded-2xl bg-[#FFFCF5] border border-[#E6DEC8] p-6">
            <h3 className="font-bold text-lg text-[#315C4C] mb-4">Extracted Acoustic Features</h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
              {Object.entries(speechResult.features).map(([k, val]) => (
                <div key={k} className="rounded-xl bg-[#FFF7E8] border border-[#E6DEC8] p-3.5 flex items-center justify-between">
                  <div>
                    <div className="text-xs font-mono text-[#315C4C] font-semibold">{k}</div>
                    <div className="text-[11px] text-[#1E3A30]/70">
                      Z-norm: {speechResult.normalized_features?.[k]}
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
