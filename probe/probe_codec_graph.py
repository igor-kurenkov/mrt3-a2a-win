"""Can the SpectroStream encoder/decoder be CUDA-graphed on Windows?

Fixed-shape encoder input (always 12 frames, zero padded), fixed one-frame
decoder input, stateful decoder buffers captured in the graph pool. Measures
eager vs graph replay for each half.
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def log(*args):
    print(*args, flush=True)


def bench(fn, reps=50, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / reps


def main():
    import soundfile as sf
    sys.path.insert(0, str(ROOT / "code"))
    import mrt3_torch.spectrostream_encoder as se
    from mrt3_torch.engine import ENCODER_WINDOW, FRAME, codes_to_embeddings, load_models, rvq_encode

    dev = "cuda"
    torch.cuda.init()
    wav, sr = sf.read(str(ROOT / "audio" / "input.wav"), dtype="float32")
    assert sr == 48000

    model, enc, dec, quant = load_models(str(ROOT / "weights"), device=dev, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    log(f"loaded | allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    log(f"enc dtype {next(enc.parameters()).dtype} | dec dtype {next(dec.parameters()).dtype}"
        f" | quant dtype {quant.dtype}")

    # ---- patch stft: cache the window on GPU (the original copies CPU->GPU per call) ----
    win = torch.from_numpy(se._hann_window(se.FRAME_LENGTH)).to(dev, torch.float32)
    fl, fs = se.FRAME_LENGTH, se.FRAME_STEP

    def stft_fixed(w):
        b, S, C = w.shape
        wp = F.pad(w, (0, 0, 0, fl - 1))
        nf = (wp.shape[1] - fl) // fs + 1
        idx = (torch.arange(fl, device=w.device)[None, :]
               + torch.arange(nf, device=w.device)[:, None] * fs)
        frames = wp[:, idx, :] * win[None, None, :, None]
        spec = torch.fft.rfft(frames.float(), n=se.FFT_LENGTH, dim=2)
        sfr = torch.view_as_real(spec).reshape(b, nf, se.FFT_LENGTH // 2 + 1, C * 2)
        return sfr[:, :, :-1, :].permute(0, 3, 1, 2).contiguous()

    se.stft_forward = stft_fixed

    # Eager reference (uses patched stft) and correctness check against original.
    win_buf = torch.zeros(1, ENCODER_WINDOW * FRAME, 2, device=dev)
    win_buf[0, -10 * FRAME:] = torch.from_numpy(
        np.concatenate([wav[i * FRAME:(i + 1) * FRAME] for i in range(10)])).to(dev)
    codes_eager = rvq_encode(enc.forward_features(win_buf), quant, 8)
    torch.cuda.synchronize()
    log(f"encoder out (eager): {tuple(codes_eager.shape)}")

    # ---- encoder graph ----
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            rvq_encode(enc.forward_features(win_buf), quant, 8)
    torch.cuda.current_stream().wait_stream(s)
    t0 = time.perf_counter()
    g_enc = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_enc):
        codes_g = rvq_encode(enc.forward_features(win_buf), quant, 8)
    torch.cuda.synchronize()
    log(f"encoder capture: {time.perf_counter() - t0:.1f} s | {tuple(codes_g.shape)}")
    log(f"encoder replay matches: {torch.equal(codes_g, codes_eager)}")

    # ---- decoder graph ----
    emb_buf = torch.zeros(1, 1, 256, device=dev, dtype=quant.dtype)
    st = {}
    for _ in range(3):
        dec.decode_streaming(emb_buf, st)
    torch.cuda.synchronize()
    log(f"decoder warm state keys: {len(st)} | warm={st.get('_warm')}")

    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            dec.decode_streaming(emb_buf, st)
    torch.cuda.current_stream().wait_stream(s)

    g_dec = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dec):
        audio_g = dec.decode_streaming(emb_buf, st)
    torch.cuda.synchronize()
    log(f"decoder capture: {tuple(audio_g.shape)} | warm={st.get('_warm')}")

    # Replay timing (codec only).
    ms_enc_eager = bench(lambda: rvq_encode(enc.forward_features(win_buf), quant, 8), reps=30)
    ms_enc_graph = bench(lambda: g_enc.replay(), reps=100)
    ms_dec_eager = bench(lambda: dec.decode_streaming(emb_buf, st), reps=30)
    ms_dec_graph = bench(lambda: g_dec.replay(), reps=100)
    log(f"encoder: eager {ms_enc_eager:.2f} ms | graph {ms_enc_graph:.2f} ms")
    log(f"decoder: eager {ms_dec_eager:.2f} ms | graph {ms_dec_graph:.2f} ms")
    log(f"combined save: {ms_enc_eager + ms_dec_eager - ms_enc_graph - ms_dec_graph:.2f} ms")
    log(f"Vram allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB"
        f" | reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
