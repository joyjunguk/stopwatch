"""Generate Korean narration clips with the offline Supertonic 3 model (via sherpa-onnx)."""
import json, os, sys
import numpy as np
import sherpa_onnx as s
import soundfile as sf

MODEL = sys.argv[1]          # folder with the reassembled Supertonic files
OUT = sys.argv[2]            # output folder for wav clips
SID = int(sys.argv[3]) if len(sys.argv) > 3 else 1

LINES = {
    "hook":   "도자기 컵 하나, 얼마나 걸릴까요?",
    "center": "중심 잡기부터 고비. 조금만 놓쳐도 털썩.",
    "trim":   "말리고, 뒤집어서 굽 깎고.",
    "vase":   "손이 몇십 번은 가요.",
    "kiln":   "초벌, 유약, 재벌. 가마만 두 번.",
    "crack":  "한 달을 기다렸는데, 쩍.",
    "proud":  "그래도 완성한 순간, 이 뿌듯함!",
    "outro":  "제 취미는, 도자기예요.",
}

m = MODEL.rstrip("/") + "/"
sc = s.OfflineTtsSupertonicModelConfig(
    m + "duration_predictor.onnx", m + "text_encoder.onnx", m + "vector_estimator.onnx",
    m + "vocoder.onnx", m + "tts.json", m + "unicode_indexer.bin", m + "voice.bin")
mc = s.OfflineTtsModelConfig()
mc.supertonic = sc
mc.num_threads = 4
tts = s.OfflineTts(s.OfflineTtsConfig(model=mc))

os.makedirs(OUT, exist_ok=True)
durations = {}
for key, text in LINES.items():
    g = s.GenerationConfig()
    g.sid = SID
    g.num_steps = 16
    g.speed = 1.05
    g.extra = {"lang": "ko"}
    a = tts.generate(text, g)
    x = np.array(a.samples, dtype=np.float32)
    # trim leading/trailing near-silence
    thr = 0.01
    idx = np.where(np.abs(x) > thr)[0]
    if len(idx):
        x = x[max(0, idx[0] - 800): idx[-1] + 2000]
    x = x / (np.abs(x).max() + 1e-6) * 0.9
    sf.write(f"{OUT}/{key}.wav", x, a.sample_rate)
    durations[key] = len(x) / a.sample_rate
    print(f"{key:8s} {durations[key]:.2f}s  {text}")

json.dump({"sr": a.sample_rate, "durations": durations, "lines": LINES},
          open(f"{OUT}/narration.json", "w"), ensure_ascii=False, indent=1)
