"""
Export trained IME-5.5M checkpoint to cross-platform single-file .imebin binaries:
  - ime_5m_q4.imebin (~3.8 MB: Q4_G32 backbone + W8 emb/proj + embedded 12K tokenizer)
  - ime_5m_w8.imebin (~5.8 MB: W8 all weights + embedded 12K tokenizer)
And verify exact PyTorch <-> .imebin round-trip numerical parity.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ime.config import IMEConfig
from ime.model import IMETransformer
from ime.quantize import QUANT_Q4_G32, QUANT_W8, export_imebin, load_dequantized_to_pytorch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="artifacts/student/student_qat_best.pt")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    ap.add_argument("--out_dir", default="artifacts/export")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = IMEConfig.from_dict(ckpt["config"])
    model = IMETransformer(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    info_q4 = export_imebin(model, args.tokenizer, str(out_dir / "ime_5m_q4.imebin"), quant_mode=QUANT_Q4_G32)
    info_w8 = export_imebin(model, args.tokenizer, str(out_dir / "ime_5m_w8.imebin"), quant_mode=QUANT_W8)
    print("Exported Q4_G32:", json.dumps(info_q4, indent=2))
    print("Exported W8    :", json.dumps(info_w8, indent=2))

    # Verify exact parity between fake-quant QAT forward and exported .imebin dequant forward!
    test_ids = torch.tensor([[1, 6, 100, 200, 300, 400, 500]], dtype=torch.long)
    with torch.no_grad():
        model.enable_qat("q4_g32", "w8")
        qat_logits, _ = model(test_ids)
        model.disable_qat()
        fp_logits, _ = model(test_ids)

        q4_model, _ = load_dequantized_to_pytorch(str(out_dir / "ime_5m_q4.imebin"))
        q4_model.eval()
        q4_logits, _ = q4_model(test_ids)

        w8_model, _ = load_dequantized_to_pytorch(str(out_dir / "ime_5m_w8.imebin"))
        w8_model.eval()
        w8_logits, _ = w8_model(test_ids)

    diff_qat_q4 = (qat_logits - q4_logits).abs().max().item()
    diff_fp_w8 = (fp_logits - w8_logits).abs().max().item()
    diff_fp_q4 = (fp_logits - q4_logits).abs().max().item()
    print(f"[Parity Check] max |QAT_STE - Q4_imebin| = {diff_qat_q4:.6e} (should be ~0!)")
    print(f"[Parity Check] max |FP32    - W8_imebin| = {diff_fp_w8:.6f}")
    print(f"[Parity Check] max |FP32    - Q4_imebin| = {diff_fp_q4:.6f}")


if __name__ == "__main__":
    main()
