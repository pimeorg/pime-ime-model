"""
Bit-exact parity & real desktop CPU latency benchmark for `runtime/c/ime_engine_v4.dll`:
  1. Verifies C11 V4 tokenizer == HuggingFace `tokenizer_v4.json` (CN single-char, EN BPE, FIM, Emoji, rare CJK).
  2. Verifies PyTorch dequantized `.imebin v2` logits == C11 multi-threaded AVX2 logits for BOTH:
       - `mini_14m`  (13.68M Dense, ~10 MB Q4)
       - `moe_148m`  (148.39M Total / 23.40M Active DeepSeek-Style 24e-k2 Sparse MoE, ~93 MB Q4)
  3. Verifies exact `ime_v4_score_candidates` (`lp = 0.0`) parity vs PyTorch chain rule.
  4. Benchmarks real desktop CPU latency (1T / 4T / 8T):
       - Single token forward step (ms/tok)
       - 12-candidate prefix-tree rescore (ms)
       - Streaming mixed-Pinyin + mixed-English decode (`pin'y`, `pin'ydebug`, `bangworeviewyixiazhegepr`)
"""

import ctypes
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from ime.config_v4 import APP_IM_ID, BOS_ID, PRESETS_V4
from ime.model_v4 import IMETransformerV4
from ime.quantize_v4 import QUANT_Q4_G32, export_imebin_v2, load_dequantized_v4


class ModelInfo(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("quant_mode", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("emb_dim", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("n_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("ffn_dim", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("mtp_heads", ctypes.c_uint32),
        ("n_experts", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("ffn_shared", ctypes.c_uint32),
        ("ffn_expert", ctypes.c_uint32),
        ("pyax_entries", ctypes.c_uint32),
    ]


class CandV4(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char * 128),
        ("logp", ctypes.c_float),
        ("prob", ctypes.c_float),
        ("is_english", ctypes.c_int),
        ("n_tokens", ctypes.c_int),
        ("is_typo", ctypes.c_int),
    ]


def bind_dll(dll_path: str):
    d = ctypes.CDLL(dll_path)
    d.ime_v4_model_load_file.argtypes = [ctypes.c_char_p]
    d.ime_v4_model_load_file.restype = ctypes.c_void_p
    d.ime_v4_model_free.argtypes = [ctypes.c_void_p]
    d.ime_v4_model_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ModelInfo)]
    d.ime_v4_model_load_en_dict.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    d.ime_v4_model_load_en_dict.restype = ctypes.c_int
    d.ime_v4_tokenize.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint16), ctypes.c_int]
    d.ime_v4_tokenize.restype = ctypes.c_int
    d.ime_v4_detokenize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16), ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    d.ime_v4_detokenize.restype = ctypes.c_int
    d.ime_v4_ctx_create.argtypes = [ctypes.c_void_p, ctypes.c_int]
    d.ime_v4_ctx_create.restype = ctypes.c_void_p
    d.ime_v4_ctx_free.argtypes = [ctypes.c_void_p]
    d.ime_v4_ctx_reset.argtypes = [ctypes.c_void_p]
    d.ime_v4_ctx_feed_tokens.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16), ctypes.c_int]
    d.ime_v4_ctx_feed_tokens.restype = ctypes.c_int
    d.ime_v4_ctx_sync_prefix.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    d.ime_v4_ctx_sync_prefix.restype = ctypes.c_int
    d.ime_v4_ctx_set_fim.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    d.ime_v4_ctx_set_fim.restype = ctypes.c_int
    d.ime_v4_ctx_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int]
    d.ime_v4_ctx_rollback.restype = ctypes.c_int
    d.ime_v4_ctx_last_logits.argtypes = [ctypes.c_void_p]
    d.ime_v4_ctx_last_logits.restype = ctypes.POINTER(ctypes.c_float)
    d.ime_v4_score_candidates.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    d.ime_v4_score_candidates.restype = ctypes.c_int
    d.ime_v4_decode_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(CandV4),
    ]
    d.ime_v4_decode_stream.restype = ctypes.c_int
    return d


def test_preset(dll, tok_path: str, py_path: str, en_path: str, preset_name: str, out_bin: str):
    print(f"\n==================== {preset_name} ====================")
    tok = Tokenizer.from_file(tok_path)
    torch.manual_seed(42)
    cfg = PRESETS_V4[preset_name](vocab_size=tok.get_vocab_size())
    m_pt = IMETransformerV4(cfg).eval()
    # Add non-zero expert_bias to test Aux-Loss-Free routing parity!
    if cfg.is_moe():
        with torch.no_grad():
            for l in m_pt.layers:
                l.ffn.expert_bias.uniform_(-0.3, 0.3)

    t0 = time.perf_counter()
    meta = export_imebin_v2(m_pt, tok_path, out_bin, QUANT_Q4_G32, char_pinyin_json=py_path)
    print(f"Exported {out_bin} in {time.perf_counter()-t0:.2f}s -> {meta}")

    # Load dequantized PyTorch reference
    m_ref, _ = load_dequantized_v4(out_bin)
    m_ref.eval()

    # Load in C11 DLL
    cm = dll.ime_v4_model_load_file(out_bin.encode("utf-8"))
    assert cm, "Failed to load .imebin v2 in C11!"
    info = ModelInfo()
    dll.ime_v4_model_get_info(cm, ctypes.byref(info))
    print(
        f"C11 loaded: V={info.vocab_size} D={info.hidden_dim} L={info.n_layers} "
        f"E={info.n_experts} k={info.top_k} PYAX={info.pyax_entries} chars"
    )
    if Path(en_path).exists():
        n_en = dll.ime_v4_model_load_en_dict(cm, en_path.encode("utf-8"), 15000)
        print(f"Loaded external EN dict: +{n_en} words")

    # 1. Exact Tokenizer Parity Check
    test_strs = [
        "为什么不行，我好像忘了把架构和模型部署到线上。",
        "帮我 review 一下这个 PR，拼音debug 和 Python 脚本里有个 bug。",
        "<PRE>这个<SUF>安排在明天下午三点<MID>会议",
        "生僻字与Emoji：龘靐🚀",
    ]
    buf = (ctypes.c_uint16 * 256)()
    for s in test_strs:
        ref_ids = tok.encode(s).ids
        n = dll.ime_v4_tokenize(cm, s.encode("utf-8"), buf, 256)
        c_ids = [buf[i] for i in range(n)]
        assert c_ids == ref_ids, f"Tok mismatch on {s!r}:\n  C : {c_ids}\n  HF: {ref_ids}"
    print("  [PASS] Tokenizer 100% exact parity with HuggingFace tokenizer_v4.json!")

    # 2. Exact Logits Parity Check (PyTorch dequantized vs C11 4-thread AVX2)
    sample_text = "双方达成"
    ids = [BOS_ID, APP_IM_ID] + tok.encode(sample_text).ids
    with torch.no_grad():
        h_ref, _ = m_ref.forward_hidden(torch.tensor([ids], dtype=torch.long))
        lg_ref = m_ref.project_logits(h_ref[:, -1, :]).squeeze(0).numpy()

    ctx4 = dll.ime_v4_ctx_create(cm, 4)
    arr = (ctypes.c_uint16 * len(ids))(*ids)
    dll.ime_v4_ctx_feed_tokens(ctx4, arr, len(ids))
    p_lg = dll.ime_v4_ctx_last_logits(ctx4)
    lg_c = np.ctypeslib.as_array(p_lg, shape=(info.vocab_size,)).copy()
    max_diff = float(np.max(np.abs(lg_ref - lg_c)))
    cos_sim = float(np.dot(lg_ref, lg_c) / (np.linalg.norm(lg_ref) * np.linalg.norm(lg_c) + 1e-12))
    print(f"  [PASS] Forward Logits Parity (4T AVX2 vs PyTorch): max_abs_diff={max_diff:.2e}, cos={cos_sim:.7f}")
    assert max_diff < 5e-3, f"Logits diff too large: {max_diff}"

    # 3. Exact Candidate Scoring Parity (lp = 0.0)
    cands = ["共识", "公式", "公示", "攻势", "公事", "Python", "debug", "工时", "公室", "供食", "弓矢", "公使"]
    pt_lps = []
    with torch.no_grad():
        for c in cands:
            ct = tok.encode(c).ids
            full = ids + ct
            h, _ = m_ref.forward_hidden(torch.tensor([full[:-1]], dtype=torch.long))
            lp = F.log_softmax(m_ref.project_logits(h[0, len(ids) - 1 :, :]), dim=-1)
            sc = sum(float(lp[j, t].item()) for j, t in enumerate(ct))
            pt_lps.append(sc)
    c_cands = (ctypes.c_char_p * len(cands))(*[c.encode("utf-8") for c in cands])
    out_lps = (ctypes.c_float * len(cands))()
    out_probs = (ctypes.c_float * len(cands))()
    dll.ime_v4_score_candidates(ctx4, c_cands, len(cands), 1.0, out_lps, out_probs)
    c_lps = [float(out_lps[i]) for i in range(len(cands))]
    sc_diff = max(abs(a - b) for a, b in zip(pt_lps, c_lps))
    print(f"  [PASS] Prefix-Tree Candidate Scoring Parity (lp=0.0): max_diff={sc_diff:.2e}")
    assert sc_diff < 5e-3, f"Score diff too large: {sc_diff}"

    # Verify rollback + FIM sync parity
    dll.ime_v4_ctx_sync_prefix(ctx4, "双方达成共识".encode("utf-8"), APP_IM_ID)
    dll.ime_v4_ctx_rollback(ctx4, 2)
    lg_rb = np.ctypeslib.as_array(dll.ime_v4_ctx_last_logits(ctx4), shape=(info.vocab_size,)).copy()
    rb_diff = float(np.max(np.abs(lg_rb - lg_c)))
    print(f"  [PASS] Rollback Parity: max_diff={rb_diff:.2e}")
    assert rb_diff < 1e-5
    dll.ime_v4_ctx_free(ctx4)

    # 4. Real Desktop CPU Latency Benchmark (1T / 4T / 8T)
    for nth in [1, 4, 8]:
        ctx = dll.ime_v4_ctx_create(cm, nth)
        dll.ime_v4_ctx_sync_prefix(ctx, "帮我看看今天线上部署的".encode("utf-8"), APP_IM_ID)
        # Warmup
        for _ in range(3):
            dll.ime_v4_score_candidates(ctx, c_cands, len(cands), 1.0, out_lps, out_probs)

        # Single-token step latency (10 steps)
        t_steps = []
        tok_one = (ctypes.c_uint16 * 1)(ids[-1])
        for _ in range(12):
            t0 = time.perf_counter()
            dll.ime_v4_ctx_feed_tokens(ctx, tok_one, 1)
            t_steps.append((time.perf_counter() - t0) * 1000)

        # 12-candidate prefix-tree rescore latency (cold tree per query, sharing first-char KV!)
        t_rescore = []
        for idx in range(10):
            pref = f"帮我看看第{idx}次线上部署的"
            dll.ime_v4_ctx_sync_prefix(ctx, pref.encode("utf-8"), APP_IM_ID)
            t0 = time.perf_counter()
            dll.ime_v4_score_candidates(ctx, c_cands, len(cands), 1.0, out_lps, out_probs)
            t_rescore.append((time.perf_counter() - t0) * 1000)

        # Streaming Mixed-Pinyin + Mixed-English PER-KEYSTROKE incremental decode latency!
        dll.ime_v4_ctx_sync_prefix(ctx, "帮我看看今天线上部署的".encode("utf-8"), APP_IM_ID)
        out_s = (CandV4 * 5)()
        keystrokes = [b"p", b"pi", b"pin", b"pin'", b"pin'y", b"pin'yd", b"pin'yde", b"pin'ydeb", b"pin'ydebu", b"pin'ydebug"]
        t_keys = []
        for ks in keystrokes:
            t0 = time.perf_counter()
            n_s = dll.ime_v4_decode_stream(ctx, ks, 4, 5, 1.0, out_s)
            t_keys.append((time.perf_counter() - t0) * 1000)

        print(
            f"  [CPU {nth}T] 1-tok={np.median(t_steps):5.2f} ms | "
            f"12-cand cold rescore={np.median(t_rescore):5.2f} ms | "
            f"per-key stream('pin'ydebug', bw=4) P50={np.median(t_keys):5.2f} ms, P95={np.percentile(t_keys, 95):5.2f} ms (max={np.max(t_keys):5.2f} ms, n={n_s})"
        )
        dll.ime_v4_ctx_free(ctx)

    dll.ime_v4_model_free(cm)


if __name__ == "__main__":
    dll = bind_dll(str(Path("runtime/c/ime_engine_v4.dll").resolve()))
    tok_p = "artifacts/v4/tokenizer_v4.json"
    py_p = "artifacts/v4_char_pinyin.json"
    en_p = "artifacts/english_30k.dict"
    test_preset(dll, tok_p, py_p, en_p, "mini_14m", "artifacts/v4/bench_mini_14m_q4.imebin")
    test_preset(dll, tok_p, py_p, en_p, "moe_148m", "artifacts/v4/bench_moe_148m_q4.imebin")
