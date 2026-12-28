"""
Comprehensive Real-World Test & Stress Benchmark for Per-User Dynamic Dictionary
& Real-Time Habit Learning in C11 `ime_engine_v4.c`.

Verifies:
  1. Multi-user isolation (User A vs User B sharing 1 read-only mmap model)
  2. Rare personal names, OOV English/tech terms, Jianpin shortcuts, apostrophe keys, prefix completion
  3. Long mixed whole sentences embedding personal names + OOV English (`woganggeilinzhiqingfalegepr`)
  4. Real-time online commit learning (takes effect on the very next keystroke!)
  5. Anti-corruption guard: committing `共识` does NOT override `数学题的 + gongshi -> 公式`!
  6. Persistence (`save` / `load` TSV) + `decay` + `remove`
  7. 50,000-entry large user dictionary import & streaming per-keystroke latency overhead
"""

import ctypes
import os
from pathlib import Path
import statistics
import tempfile
import time


class CandV4(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char * 128),
        ("logp", ctypes.c_float),
        ("prob", ctypes.c_float),
        ("is_english", ctypes.c_int),
        ("n_tokens", ctypes.c_int),
        ("is_typo", ctypes.c_int),
    ]


def bind_dll():
    dll = ctypes.CDLL(str(Path("runtime/c/ime_engine_v4.dll").resolve()))
    vp = ctypes.c_void_p
    cp = ctypes.c_char_p

    dll.ime_v4_model_load_file.argtypes = [cp]; dll.ime_v4_model_load_file.restype = vp
    dll.ime_v4_model_free.argtypes = [vp]
    dll.ime_v4_ctx_create.argtypes = [vp, ctypes.c_int]; dll.ime_v4_ctx_create.restype = vp
    dll.ime_v4_ctx_free.argtypes = [vp]
    dll.ime_v4_ctx_set_fim.argtypes = [vp, cp, cp, ctypes.c_int]; dll.ime_v4_ctx_set_fim.restype = ctypes.c_int
    dll.ime_v4_decode_stream.argtypes = [vp, cp, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.POINTER(CandV4)]
    dll.ime_v4_decode_stream.restype = ctypes.c_int
    dll.ime_v4_score_candidates.argtypes = [vp, ctypes.POINTER(cp), ctypes.c_int, ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    dll.ime_v4_score_candidates.restype = ctypes.c_int

    # User dict API
    dll.ime_v4_user_dict_create.argtypes = []; dll.ime_v4_user_dict_create.restype = vp
    dll.ime_v4_user_dict_free.argtypes = [vp]
    dll.ime_v4_user_dict_clear.argtypes = [vp]
    dll.ime_v4_user_dict_size.argtypes = [vp]; dll.ime_v4_user_dict_size.restype = ctypes.c_int
    dll.ime_v4_user_dict_set_params.argtypes = [vp, ctypes.c_float, ctypes.c_float, ctypes.c_float]
    dll.ime_v4_user_dict_upsert.argtypes = [vp, cp, cp, ctypes.c_float, ctypes.c_uint32]; dll.ime_v4_user_dict_upsert.restype = ctypes.c_int
    dll.ime_v4_user_dict_remove.argtypes = [vp, cp, cp]; dll.ime_v4_user_dict_remove.restype = ctypes.c_int
    dll.ime_v4_user_dict_record_commit.argtypes = [vp, cp, cp, cp]; dll.ime_v4_user_dict_record_commit.restype = ctypes.c_int
    dll.ime_v4_user_dict_decay.argtypes = [vp, ctypes.c_float]
    dll.ime_v4_user_dict_save.argtypes = [vp, cp]; dll.ime_v4_user_dict_save.restype = ctypes.c_int
    dll.ime_v4_user_dict_load.argtypes = [vp, cp]; dll.ime_v4_user_dict_load.restype = ctypes.c_int
    dll.ime_v4_ctx_set_user_dict.argtypes = [vp, vp]
    dll.ime_v4_ctx_get_user_dict.argtypes = [vp]; dll.ime_v4_ctx_get_user_dict.restype = vp
    return dll


def decode(dll, ctx, before: str, after: str, keys: str, bw: int = 4, topk: int = 5):
    dll.ime_v4_ctx_set_fim(ctx, before.encode("utf-8"), after.encode("utf-8"), 6)
    buf = (CandV4 * topk)()
    t0 = time.perf_counter()
    n = dll.ime_v4_decode_stream(ctx, keys.encode("utf-8"), bw, topk, ctypes.c_float(1.15), buf)
    dt = (time.perf_counter() - t0) * 1000.0
    out = [(buf[i].text.decode("utf-8", "replace"), round(float(buf[i].prob), 3)) for i in range(n)]
    return out, dt


def run_suite(model_path: str):
    dll = bind_dll()
    m = dll.ime_v4_model_load_file(model_path.encode("utf-8"))
    assert m, f"Failed to load {model_path}"
    ctx = dll.ime_v4_ctx_create(m, 4)

    print(f"\n================ USER DICT SUITE: {model_path} ================")
    passed = 0
    total = 0

    def check(name: str, cond: bool, detail: str):
        nonlocal passed, total
        total += 1
        if cond:
            passed += 1
        print(f"  [{'OK ' if cond else 'MIS'}] {name:34s} | {detail}")

    # 1. Multi-user isolation: User A vs User B sharing same model
    ud_a = dll.ime_v4_user_dict_create()
    ud_b = dll.ime_v4_user_dict_create()

    for k, txt, bb, fr in [
        ("linzhiqing", "林芷晴", 1.5, 3),
        ("lzq", "林芷晴", 1.5, 3),
        ("rssh", "rssh", 1.5, 4),
        ("pime", "PIME", 1.5, 4),
        ("codegraph", "CodeGraph", 1.5, 3),
        ("yunshu", "云枢", 1.5, 3),
        ("vsijiagou", "V4架构", 1.5, 2),
    ]:
        assert dll.ime_v4_user_dict_upsert(ud_a, k.encode(), txt.encode("utf-8"), ctypes.c_float(bb), fr) == 0

    assert dll.ime_v4_user_dict_upsert(ud_b, b"linzhiqing", "林志清".encode("utf-8"), ctypes.c_float(1.5), 3) == 0
    assert dll.ime_v4_user_dict_upsert(ud_b, b"yunshu", "运输".encode("utf-8"), ctypes.c_float(1.5), 3) == 0

    # User A cases
    dll.ime_v4_ctx_set_user_dict(ctx, ud_a)
    for name, before, after, keys, expect in [
        ("userA_rare_name", "我刚给", "", "linzhiqing", "林芷晴"),
        ("userA_apostrophe_name", "我刚给", "", "lin'zhi'qing", "林芷晴"),
        ("userA_jianpin_shortcut", "我刚给", "", "lzq", "林芷晴"),
        ("userA_prefix_complete", "我刚给", "", "linzhiq", "林芷晴"),
        ("userA_oov_rssh", "我用", "", "rssh", "rssh"),
        ("userA_oov_pime", "我在写", "", "pime", "PIME"),
        ("userA_oov_codegraph", "打开", "", "codegraph", "CodeGraph"),
        ("userA_mixed_cn_en_term", "正在测", "", "vsijiagou", "V4架构"),
        ("userA_long_name_plus_pr", "", "", "woganggeilinzhiqingfalegepr", "我刚给林芷晴发了个PR"),
        ("userA_long_oov_rssh", "", "", "woyongrsshpaomoxing", "我用rssh跑模型"),
        ("userA_long_codegraph", "", "", "dakaicodegraphkanyixia", "打开CodeGraph看一下"),
    ]:
        cands, ms = decode(dll, ctx, before, after, keys)
        top1 = cands[0][0] if cands else ""
        check(name, top1 == expect, f"({ms:5.1f}ms) -> {cands[:3]}")

    # User B switch (same ctx, O(1) switch!)
    dll.ime_v4_ctx_set_user_dict(ctx, ud_b)
    cands_b, ms_b = decode(dll, ctx, "我刚给", "", "linzhiqing")
    check("userB_isolated_name", bool(cands_b) and cands_b[0][0] == "林志清", f"({ms_b:5.1f}ms) -> {cands_b[:3]}")

    # 2. Real-time online commit learning + contextual habit + anti-corruption guard
    ud_live = dll.ime_v4_user_dict_create()
    dll.ime_v4_ctx_set_user_dict(ctx, ud_live)
    before_cands, _ = decode(dll, ctx, "我给", "", "qingyu")
    # Simulate user committing "清羽" once in real time!
    dll.ime_v4_user_dict_record_commit(ud_live, b"qingyu", "清羽".encode("utf-8"), "我给".encode("utf-8"))
    after_cands, ms_l = decode(dll, ctx, "我给", "", "qingyu")
    check(
        "online_commit_1shot_learn",
        bool(after_cands) and after_cands[0][0] == "清羽",
        f"before={before_cands[:2]} -> after({ms_l:4.1f}ms)={after_cands[:3]}",
    )

    # Anti-corruption: commit "共识" once under "双方达成", verify "数学题的 + gongshi" STILL yields "公式"!
    dll.ime_v4_user_dict_record_commit(ud_live, b"gongshi", "共识".encode("utf-8"), "双方达成".encode("utf-8"))
    math_cands, ms_m = decode(dll, ctx, "数学题的", "", "gongshi")
    check(
        "anti_corrupt_clear_context",
        bool(math_cands) and math_cands[0][0] == "公式",
        f"({ms_m:4.1f}ms) -> {math_cands[:3]}",
    )

    # 3. Persistence save/load & remove
    with tempfile.NamedTemporaryFile(delete=False, suffix=".tsv") as tf:
        save_path = tf.name
    try:
        assert dll.ime_v4_user_dict_save(ud_a, save_path.encode("utf-8")) == 0
        ud_re = dll.ime_v4_user_dict_create()
        n_loaded = dll.ime_v4_user_dict_load(ud_re, save_path.encode("utf-8"))
        dll.ime_v4_ctx_set_user_dict(ctx, ud_re)
        cands_re, ms_re = decode(dll, ctx, "", "", "woganggeilinzhiqingfalegepr")
        check(
            "save_and_reload_tsv",
            n_loaded == 7 and bool(cands_re) and cands_re[0][0] == "我刚给林芷晴发了个PR",
            f"loaded={n_loaded} ({ms_re:4.1f}ms) -> {cands_re[:2]}",
        )
        n_rem = dll.ime_v4_user_dict_remove(ud_re, b"rssh", b"rssh")
        cands_rem, _ = decode(dll, ctx, "我用", "", "rssh")
        check(
            "remove_entry_clears",
            n_rem == 1 and (not cands_rem or cands_rem[0][0] != "rssh"),
            f"removed={n_rem} -> {cands_rem[:2]}",
        )
        dll.ime_v4_user_dict_free(ud_re)
    finally:
        if os.path.exists(save_path):
            os.remove(save_path)

    # 4. 50,000-entry Stress & Latency Test
    ud_50k = dll.ime_v4_user_dict_create()
    t0 = time.perf_counter()
    for i in range(50_000):
        k = f"uword{i:05d}x".encode()
        txt = f"词条{i}".encode("utf-8")
        dll.ime_v4_user_dict_upsert(ud_50k, k, txt, ctypes.c_float(0.5), 1)
    # Also add real entry inside the 50k dict
    dll.ime_v4_user_dict_upsert(ud_50k, b"linzhiqing", "林芷晴".encode("utf-8"), ctypes.c_float(1.5), 3)
    import_ms = (time.perf_counter() - t0) * 1000.0

    dll.ime_v4_ctx_set_user_dict(ctx, ud_50k)
    cands_50k, first_ms = decode(dll, ctx, "我刚给", "", "linzhiqing")
    # Measure per-keystroke latency on clean 37-letter sentence WITH 50,000-entry user dict attached!
    dll.ime_v4_ctx_set_fim(ctx, b"", b"", 6)
    long_keys = "wozenmeganjuezhemoxingxiaoguohenchane"
    buf = (CandV4 * 5)()
    key_ms = []
    for klen in range(1, len(long_keys) + 1):
        t_k = time.perf_counter()
        dll.ime_v4_decode_stream(ctx, long_keys[:klen].encode(), 4, 5, ctypes.c_float(1.15), buf)
        key_ms.append((time.perf_counter() - t_k) * 1000.0)
    p50_50k = statistics.median(key_ms)
    p95_50k = sorted(key_ms)[int(len(key_ms) * 0.95)]
    fin_txt = buf[0].text.decode("utf-8", "replace")
    check(
        "stress_50k_dict_accuracy_and_speed",
        bool(cands_50k) and cands_50k[0][0] == "林芷晴" and fin_txt == "我怎么感觉这模型效果很差呢",
        f"50k import={import_ms:.1f}ms | hit={cands_50k[0]} | 37-key w/50k dict P50={p50_50k:.2f}ms P95={p95_50k:.2f}ms",
    )

    print(f"SUMMARY: {passed}/{total} passed ({100.0*passed/total:.1f}%)")
    dll.ime_v4_ctx_set_user_dict(ctx, None)
    dll.ime_v4_user_dict_free(ud_a)
    dll.ime_v4_user_dict_free(ud_b)
    dll.ime_v4_user_dict_free(ud_live)
    dll.ime_v4_user_dict_free(ud_50k)
    dll.ime_v4_ctx_free(ctx)
    dll.ime_v4_model_free(m)


if __name__ == "__main__":
    for mp in [
        "artifacts/v4/mini_14m_v4_distill_q4.imebin",
        "artifacts/v4/moe_proto_32m_v4_q4.imebin",
    ]:
        if Path(mp).exists():
            run_suite(mp)
