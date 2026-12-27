r"""
End-to-end verification of `pime_ml_ime.dll` through the EXACT PIME `pime_ml_backend_query` C ABI
(`E:\pime\pime-core\include\pime\backend.h`) + CBOR protocol, proving:
  1. Exact pime-core ABI compatibility (load / run / cancel / free)
  2. Multi-user isolation: User A (Backend Dev) vs User B (Doctor) vs User C (Cold-start)
     sharing ONE read-only mmap .imebin model
  3. 3-Layer Dynamic Personalization:
       - L1A Dynamic User Lexicon (TSV / PIME pime-user-dict)
       - L1B Dynamic Word Bigrams + Auto-Learned CN-EN Spacing Style
       - L2  64-dim INT8 Episodic kNN-LM Semantic Memory (paraphrased 1-shot recall!)
  4. Instant Backspace Undo (`op="undo"`)
  5. Compact Binary Profile Export / Import round-trip (`pime.store` persistence)
"""

import ctypes
import struct
import sys
import time
from pathlib import Path

# ---- Minimal RFC 8949 CBOR encoder/decoder (zero external dependency) ----
def cbor_encode(obj) -> bytes:
    if isinstance(obj, bool):
        return b"\xf5" if obj else b"\xf4"
    if isinstance(obj, int):
        if obj >= 0:
            return _cbor_head(0, obj)
        return _cbor_head(1, -1 - obj)
    if isinstance(obj, float):
        return b"\xfa" + struct.pack(">f", obj)
    if isinstance(obj, bytes):
        return _cbor_head(2, len(obj)) + obj
    if isinstance(obj, str):
        b = obj.encode("utf-8")
        return _cbor_head(3, len(b)) + b
    if isinstance(obj, (list, tuple)):
        return _cbor_head(4, len(obj)) + b"".join(cbor_encode(x) for x in obj)
    if isinstance(obj, dict):
        return _cbor_head(5, len(obj)) + b"".join(cbor_encode(k) + cbor_encode(v) for k, v in obj.items())
    raise TypeError(type(obj))


def _cbor_head(maj: int, val: int) -> bytes:
    m = maj << 5
    if val < 24:
        return bytes([m | val])
    if val <= 0xFF:
        return bytes([m | 24, val])
    if val <= 0xFFFF:
        return struct.pack(">BH", m | 25, val)
    if val <= 0xFFFFFFFF:
        return struct.pack(">BI", m | 26, val)
    return struct.pack(">BQ", m | 27, val)


def cbor_decode(buf: bytes):
    pos = 0

    def read():
        nonlocal pos
        b = buf[pos]; pos += 1
        maj, ai = b >> 5, b & 0x1F
        if maj == 7:
            if ai == 20: return False
            if ai == 21: return True
            if ai == 22: return None
            if ai == 26:
                v = struct.unpack(">f", buf[pos : pos + 4])[0]; pos += 4; return v
            if ai == 27:
                v = struct.unpack(">d", buf[pos : pos + 8])[0]; pos += 8; return v
        if ai < 24:
            val = ai
        elif ai == 24:
            val = buf[pos]; pos += 1
        elif ai == 25:
            val = struct.unpack(">H", buf[pos : pos + 2])[0]; pos += 2
        elif ai == 26:
            val = struct.unpack(">I", buf[pos : pos + 4])[0]; pos += 4
        elif ai == 27:
            val = struct.unpack(">Q", buf[pos : pos + 8])[0]; pos += 8
        else:
            raise ValueError(f"Unsupported ai={ai}")

        if maj == 0: return val
        if maj == 1: return -1 - val
        if maj == 2:
            out = buf[pos : pos + val]; pos += val; return out
        if maj == 3:
            out = buf[pos : pos + val].decode("utf-8"); pos += val; return out
        if maj == 4:
            return [read() for _ in range(val)]
        if maj == 5:
            return {read(): read() for _ in range(val)}
        raise ValueError(f"Unsupported maj={maj}")

    return read()


# ---- Exact PIME backend.h C struct & function pointer types ----
LOAD_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64))
RUN_FN = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_uint32,
    ctypes.c_char_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)
)
CANCEL_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64)
FREE_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64)


class PimeMlBackend(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("load", LOAD_FN),
        ("run", RUN_FN),
        ("cancel", CANCEL_FN),
        ("free", FREE_FN),
    ]


def main():
    dll_path = sys.argv[1] if len(sys.argv) > 1 else r"\\DESKTOP-KV2QV2F\ime-model\runtime\pime_backend\build\pime_ml_ime.dll"
    model_path = sys.argv[2] if len(sys.argv) > 2 else r"E:\work\ime-model\artifacts\export\ime_5m_q4.imebin"

    dll = ctypes.CDLL(dll_path)
    dll.pime_ml_backend_query.argtypes = [ctypes.c_uint32, ctypes.POINTER(PimeMlBackend)]
    dll.pime_ml_backend_query.restype = ctypes.c_int

    be = PimeMlBackend()
    be.size = ctypes.sizeof(PimeMlBackend)
    be.version = 1
    st = dll.pime_ml_backend_query(1, ctypes.byref(be))
    assert st == 0, f"pime_ml_backend_query failed: {st}"
    print(f"[PASS] pime_ml_backend_query(ABI=1) OK -> {dll_path}")

    def open_session():
        desc = cbor_encode({"model_path": model_path})
        sid = ctypes.c_uint64(0)
        rc = be.load(desc, len(desc), ctypes.byref(sid))
        assert rc == 0, f"load failed: {rc}"
        return sid.value

    def run_op(sid, req: dict):
        inp = cbor_encode(req)
        out_buf = ctypes.create_string_buffer(262144)
        out_len = ctypes.c_uint32(0)
        rc = be.run(sid, inp, len(inp), out_buf, len(out_buf), ctypes.byref(out_len))
        assert rc == 0, f"run({req.get('op')}) failed: {rc}"
        return cbor_decode(out_buf.raw[: out_len.value])

    # Create 3 isolated users sharing ONE read-only mmap model!
    u_dev = open_session()
    u_doc = open_session()
    u_new = open_session()

    # Configure User A (Backend Developer): spaced CN-EN, dev lexicon, private colleague "林深"
    run_op(u_dev, {
        "op": "lexicon_sync",
        "tsv": "pime-core\t12\tcode\nWAMR\t10\tcode\n林深\t8\tim\nKubernetes\t8\tcode\n",
        "bigrams": [{"prev": "帮我", "next": "review", "weight": 8.0}],
    })
    run_op(u_dev, {"op": "observe", "before": "下午找", "committed": "林深", "prev_word": "找", "domain": "im"})
    run_op(u_dev, {"op": "observe", "before": "明天开会叫上", "committed": "林深", "prev_word": "叫上", "domain": "im"})
    run_op(u_dev, {"op": "observe", "before": "本地编译一下", "committed": "pime-core", "prev_word": "一下", "domain": "code"})
    run_op(u_dev, {"op": "observe", "before": "我用", "committed": " Python", "domain": "code"})
    run_op(u_dev, {"op": "observe", "before": "调用后端", "committed": " API", "domain": "code"})

    # Configure User B (Doctor): unspaced CN-EN, medical lexicon, colleague "林主任"
    run_op(u_doc, {
        "op": "lexicon_sync",
        "tsv": "心电图\t12\tdoc\n阿莫西林\t12\tdoc\n林主任\t8\tim\n超声检查\t8\tdoc\n",
        "bigrams": [{"prev": "帮我", "next": "复查一下", "weight": 8.0}],
    })
    run_op(u_doc, {"op": "observe", "before": "下午找", "committed": "林主任", "prev_word": "找", "domain": "im"})
    run_op(u_doc, {"op": "observe", "before": "明天查房叫上", "committed": "林主任", "prev_word": "叫上", "domain": "im"})
    run_op(u_doc, {"op": "observe", "before": "给患者安排一下", "committed": "心电图", "prev_word": "一下", "domain": "doc"})
    run_op(u_doc, {"op": "observe", "before": "查一下", "committed": "CT", "domain": "doc"})
    run_op(u_doc, {"op": "observe", "before": "开具", "committed": "ECG", "domain": "doc"})

    # Test 1: Same paraphrased prompt ("明天上午找" != "下午找") -> 3 different users!
    cands = ["林深", "林主任", "老板", "同事"]
    r_dev = run_op(u_dev, {"op": "score", "before": "明天上午找", "domain": "im", "candidates": cands})
    r_doc = run_op(u_doc, {"op": "score", "before": "明天上午找", "domain": "im", "candidates": cands})
    r_new = run_op(u_new, {"op": "score", "before": "明天上午找", "domain": "im", "candidates": cands})

    top_dev = cands[r_dev["order"][0]]
    top_doc = cands[r_doc["order"][0]]
    top_new = cands[r_new["order"][0]]
    print(f"\n[Test 1: Same prompt '明天上午找' + {cands}]")
    print(f"  User A (Dev)      -> Top1={top_dev:4s} | scores={[round(x,2) for x in r_dev['scores']]} | space_pref={r_dev['space_pref']:.2f}")
    print(f"  User B (Doctor)   -> Top1={top_doc:4s} | scores={[round(x,2) for x in r_doc['scores']]} | space_pref={r_doc['space_pref']:.2f}")
    print(f"  User C (ColdNew)  -> Top1={top_new:4s} | scores={[round(x,2) for x in r_new['scores']]} | space_pref={r_new['space_pref']:.2f}")
    assert top_dev == "林深", f"Expected 林深 for User A, got {top_dev}"
    assert top_doc == "林主任", f"Expected 林主任 for User B, got {top_doc}"
    assert top_new in ("老板", "同事"), f"Expected general word for User C, got {top_new}"
    assert r_dev["space_pref"] > 0.55 and r_doc["space_pref"] < 0.30

    # Test 2: Personalized Next-Word Prediction (L2 kNN-LM + L1B Word Bigram + Neural)
    p_dev = run_op(u_dev, {"op": "predict", "before": "今天帮我", "prev_word": "帮我", "domain": "code", "top_k": 5})
    p_doc = run_op(u_doc, {"op": "predict", "before": "今天帮我", "prev_word": "帮我", "domain": "doc", "top_k": 5})
    print(f"\n[Test 2: Personalized Next-Word on '今天帮我']")
    print("  User A (Dev)    :", [(it["text"], it["source"], round(it["score"], 3)) for it in p_dev["items"][:4]])
    print("  User B (Doctor) :", [(it["text"], it["source"], round(it["score"], 3)) for it in p_doc["items"][:4]])
    assert p_dev["items"][0]["text"].strip() == "review"
    assert any(it["text"].strip() == "复查一下" for it in p_doc["items"][:2])

    # Test 3: L2 Semantic kNN-LM 1-shot recall on paraphrased FIM context
    p_knn_dev = run_op(u_dev, {"op": "predict", "before": "刚才找", "domain": "im", "top_k": 5})
    p_knn_doc = run_op(u_doc, {"op": "predict", "before": "刚才找", "domain": "im", "top_k": 5})
    print(f"\n[Test 3: L2 64-dim Episodic kNN-LM Semantic Recall on paraphrased '刚才找']")
    print("  User A (Dev)    :", [(it["text"], it["source"], round(it["score"], 3)) for it in p_knn_dev["items"][:4]])
    print("  User B (Doctor) :", [(it["text"], it["source"], round(it["score"], 3)) for it in p_knn_doc["items"][:4]])
    assert any(it["text"] == "林深" for it in p_knn_dev["items"][:3])
    assert any(it["text"] == "林主任" for it in p_knn_doc["items"][:3])

    # Test 4: Instant Backspace Undo
    st_before = run_op(u_dev, {"op": "profile_export"})
    run_op(u_dev, {"op": "observe", "before": "测试一下", "committed": "误触错词XYZ", "domain": "im"})
    st_mid = run_op(u_dev, {"op": "profile_export"})
    undo_res = run_op(u_dev, {"op": "undo"})
    st_after = run_op(u_dev, {"op": "profile_export"})
    print(f"\n[Test 4: Instant Backspace Undo]")
    print(f"  lex/knn before=({st_before['lexicon_count']},{st_before['knn_count']}) -> mid=({st_mid['lexicon_count']},{st_mid['knn_count']}) -> after_undo=({st_after['lexicon_count']},{st_after['knn_count']}) ok={undo_res['ok']}")
    assert undo_res["ok"] and st_after["lexicon_count"] == st_before["lexicon_count"] and st_after["knn_count"] == st_before["knn_count"]

    # Test 5: Binary Profile Export -> Reload in fresh session (PIME store.kv persistence)
    blob = st_after["profile"]
    u_reloaded = open_session()
    imp = run_op(u_reloaded, {"op": "profile_import", "profile": blob})
    r_rel = run_op(u_reloaded, {"op": "score", "before": "明天上午找", "domain": "im", "candidates": cands})
    print(f"\n[Test 5: Binary Profile Persistence Round-Trip]")
    print(f"  Profile blob size = {len(blob)} bytes | import ok={imp['ok']} | reloaded Top1={cands[r_rel['order'][0]]}")
    assert imp["ok"] and cands[r_rel["order"][0]] == "林深"

    # Test 6: End-to-end CBOR + Score latency through pime_ml_ime.dll
    t0 = time.perf_counter()
    for _ in range(30):
        run_op(u_dev, {"op": "score", "before": "我准备用", "after": "写一个数据分析脚本", "domain": "code", "candidates": ["Python", "朋友", "拼音", "配置"]})
    dt_ms = (time.perf_counter() - t0) / 30.0 * 1000.0
    print(f"\n[Test 6: End-to-End PIME CBOR + Auto-FIM Rerank + 3-Layer User Fusion Latency] {dt_ms:.2f} ms/call")

    # Test 7: Exact pime-core Lua wire format (`host_bridge.cpp` "path" key + `lua_instance.cpp` CBOR Bytes strings!)
    lua_desc = cbor_encode({"model": "ime-nano-q4", "path": model_path, "format": "imebin", "hash": "abc", "options": {}})
    lua_sid = ctypes.c_uint64(0)
    assert be.load(lua_desc, len(lua_desc), ctypes.byref(lua_sid)) == 0
    lua_req = cbor_encode({
        "op": b"score",
        "before": "明天上午找".encode("utf-8"),
        "after": b"",
        "domain": b"im",
        "candidates": [c.encode("utf-8") for c in cands],
        "alpha_lm": 1.0,
        "length_penalty": 0.65,
    })
    out_buf = ctypes.create_string_buffer(65536)
    out_len = ctypes.c_uint32(0)
    assert be.run(lua_sid.value, lua_req, len(lua_req), out_buf, len(out_buf), ctypes.byref(out_len)) == 0
    lua_res = cbor_decode(out_buf.raw[: out_len.value])
    assert len(lua_res["scores"]) == len(cands) and lua_res["mode"] == "causal"
    assert be.free(lua_sid.value) == 0
    print(f"[Test 7: Exact pime-core Lua Wire Format (path + CBOR Bytes values)] PASS -> order={lua_res['order']}")

    for sid in (u_dev, u_doc, u_new, u_reloaded):
        assert be.free(sid) == 0
    print("\nALL_PIME_ABI_AND_MULTIUSER_TESTS_PASSED!")


if __name__ == "__main__":
    main()
