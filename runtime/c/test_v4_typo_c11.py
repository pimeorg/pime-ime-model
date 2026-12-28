"""
Live C11 AVX2 Neural Pinyin + English Typo Correction, Fuzzy Pinyin, and Anti-Overcorrection Suite.
Runs directly inside zero-dependency `runtime/c/ime_engine_v4.dll` on trained `.imebin v2` weights!
"""

import ctypes
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_v4_parity_bench import CandV4, ModelInfo, bind_dll

DOM_MAP = {"im": 6, "doc": 7, "code": 8, "search": 9}
OPT_DEFAULT = (1 << 0) | (1 << 5)
OPT_WITH_FUZZY = OPT_DEFAULT | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)


def run_suite(imebin_path: str, temp: float = 1.15):
    dll = bind_dll(str(Path("runtime/c/ime_engine_v4.dll").resolve()))
    dll.ime_v4_ctx_set_options.argtypes = [ctypes.c_void_p, ctypes.c_uint32]

    cm = dll.ime_v4_model_load_file(imebin_path.encode("utf-8"))
    assert cm, f"Failed to load {imebin_path}"
    ctx = dll.ime_v4_ctx_create(cm, 4)
    out_c = (CandV4 * 6)()

    print(f"\n================ {imebin_path} ================")
    cases = [
        # (group, opts, dom, before, after, keys, expected_set)
        ("cross_swap", OPT_DEFAULT, "im", "", "", "shemne", {"什么"}),
        ("cross_swap", OPT_DEFAULT, "im", "", "", "wmoen", {"我们"}),
        ("cross_swap", OPT_DEFAULT, "im", "", "", "weishemne", {"为什么"}),
        ("intra_swap", OPT_DEFAULT, "im", "", "", "nihoa", {"你好"}),
        ("intra_swap", OPT_DEFAULT, "im", "", "", "zheeg", {"这个"}),
        ("intra_swap", OPT_DEFAULT, "im", "", "", "jintain", {"今天"}),
        ("intra_swap", OPT_DEFAULT, "doc", "双方达成", "", "gnogshi", {"共识"}),
        ("intra_swap", OPT_DEFAULT, "doc", "数学题的", "", "gnogshi", {"公式"}),
        ("neighbor",   OPT_DEFAULT, "im", "", "", "wpmen", {"我们"}),
        ("neighbor",   OPT_DEFAULT, "code", "这", "", "moxung", {"模型"}),
        ("neighbor",   OPT_DEFAULT, "im", "", "", "jintuan", {"今天"}),
        ("soft_ctx",   OPT_DEFAULT, "im", "帮我", "一下这个问题", "jieshu", {"解释"}),
        ("omission",   OPT_DEFAULT, "im", "", "", "shnme", {"什么"}),
        ("omission",   OPT_DEFAULT, "im", "", "", "jintan", {"今天"}),
        ("omission",   OPT_DEFAULT, "im", "我", "", "xangqu", {"想去"}),
        ("double_tap", OPT_DEFAULT, "im", "", "", "sheenme", {"什么"}),
        ("double_tap", OPT_DEFAULT, "code", "这", "", "moxingg", {"模型"}),
        ("en_typo",    OPT_DEFAULT, "code", "我用", "", "pyhton", {"Python", "python"}),
        ("en_typo",    OPT_DEFAULT, "code", "帮我", "", "deubg", {"debug"}),
        ("en_typo",    OPT_DEFAULT, "code", "帮我", "", "reveiw", {"review"}),
        ("en_typo",    OPT_DEFAULT, "code", "我准备", "", "woyongpyhton", {"我用Python", "我用python"}),
        ("fuzzy",      OPT_WITH_FUZZY, "im", "我", "", "zidaole", {"知道了"}),
        ("fuzzy",      OPT_WITH_FUZZY, "im", "", "", "pingyin", {"拼音"}),
        ("anti_over",  OPT_DEFAULT, "code", "把模型", "到线上", "bushu", {"部署"}),
        ("anti_over",  OPT_DEFAULT, "doc", "写了一张", "启事", "xunwu", {"寻物"}),
        ("anti_over",  OPT_DEFAULT, "doc", "需要大量", "", "shijian", {"时间"}),
        ("anti_over",  OPT_DEFAULT, "doc", "双方达成", "", "gongshi", {"共识"}),
        ("anti_over",  OPT_DEFAULT, "doc", "数学题的", "", "gongshi", {"公式"}),
    ]

    ok1 = ok3 = 0
    lat = []
    for grp, opts, dom_s, bef, aft, keys, exp in cases:
        dll.ime_v4_ctx_set_options(ctx, opts)
        dom = DOM_MAP.get(dom_s, 6)
        if aft:
            dll.ime_v4_ctx_set_fim(ctx, bef.encode("utf-8"), aft.encode("utf-8"), dom)
        else:
            dll.ime_v4_ctx_sync_prefix(ctx, bef.encode("utf-8"), dom)

        t0 = time.perf_counter()
        n = dll.ime_v4_decode_stream(ctx, keys.encode("utf-8"), 6, 5, temp, out_c)
        dt = (time.perf_counter() - t0) * 1000
        lat.append(dt)
        cands = [(out_c[i].text.decode("utf-8", errors="ignore"), round(float(out_c[i].prob), 3)) for i in range(n)]
        texts = [t for t, _ in cands]
        h1 = len(texts) > 0 and texts[0] in exp
        h3 = any(t in exp for t in texts[:3])
        ok1 += int(h1)
        ok3 += int(h3)
        mark = "OK " if h1 else ("T3 " if h3 else "MIS")
        print(f"  [{mark}] {grp:10s} | ({bef}|{aft}) + {keys:13s} ({dt:5.1f}ms) -> {cands[:3]}")

    print(
        f"SUMMARY: Top-1={ok1}/{len(cases)} ({100*ok1/len(cases):.1f}%) | "
        f"Top-3={ok3}/{len(cases)} ({100*ok3/len(cases):.1f}%) | "
        f"Cold single-shot decode P50={np.median(lat):.2f} ms, P95={np.percentile(lat, 95):.2f} ms"
    )
    dll.ime_v4_ctx_free(ctx)
    dll.ime_v4_model_free(cm)


if __name__ == "__main__":
    run_suite("artifacts/v4/mini_14m_v4_distill_q4.imebin", temp=1.15)
    run_suite("artifacts/v4/moe_proto_32m_v4_q4.imebin", temp=1.35)
