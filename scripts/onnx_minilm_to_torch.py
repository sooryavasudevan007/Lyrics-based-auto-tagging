"""Build a PyTorch (transformers BertModel) copy of all-MiniLM-L6-v2 for fine-tuning (Obj. 1 PI5).

The Hugging Face hub was not reachable from our compute environment, so the exact fp32
weights are taken from the Xenova fp32 ONNX export (the same model.onnx used by
scripts/embed_lyrics.py). ONNX stores the linear layers as anonymous MatMul tensors; an fp16
safetensors copy of the same model is used only to work out which tensor is which. The
result is checked against the ONNX model's outputs (max abs difference ~2.5e-6).

Usage: python scripts/onnx_minilm_to_torch.py <model.onnx> <dir with config.json,
       model.fp16.safetensors, tokenizer.json> <output dir>
If you can reach Hugging Face, simply download sentence-transformers/all-MiniLM-L6-v2 instead.
"""
import sys, json, numpy as np, onnx, torch, onnxruntime as ort
from onnx import numpy_helper
from safetensors.numpy import load_file
from transformers import BertConfig, BertModel
from tokenizers import Tokenizer
onx_p, st_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = BertConfig.from_json_file(f"{st_dir}/config.json")
m = BertModel(cfg, add_pooling_layer=False).eval()
sd16 = {k.replace("bert.", ""): v.astype(np.float32) for k, v in load_file(f"{st_dir}/model.fp16.safetensors").items()}
onx = {i.name: numpy_helper.to_array(i) for i in onnx.load(onx_p).graph.initializer}
new = {}
for k, v in onx.items():
    if not k.startswith("onnx::") and k in m.state_dict():
        new[k] = v
mats = {k: v for k, v in onx.items() if k.startswith("onnx::MatMul")}
lin = [k for k in m.state_dict() if k.endswith(".weight") and m.state_dict()[k].ndim == 2 and "embeddings" not in k]
used = set()
for k in lin:
    W = sd16[k].T
    best = min((n for n in mats if mats[n].shape == W.shape and n not in used), key=lambda n: np.abs(mats[n] - W).max())
    assert np.abs(mats[best] - W).max() < 1e-2, k
    used.add(best); new[k] = mats[best].T.copy()
missing = [k for k in m.state_dict() if k not in new and "position_ids" not in k]
print("missing", missing)
m.load_state_dict({k: torch.tensor(v) for k, v in new.items()}, strict=False)
# verify against ONNX
tok = Tokenizer.from_file(f"{st_dir}/tokenizer.json")
s = ["i walk alone on the empty street tonight", "summer sun and the beach"]
enc = [tok.encode(x).ids for x in s]; L = max(map(len, enc))
ii = np.array([e + [0] * (L - len(e)) for e in enc]); mm = (ii > 0).astype(np.int64)
ref = ort.InferenceSession(onx_p).run(None, {"input_ids": ii, "attention_mask": mm, "token_type_ids": np.zeros_like(ii)})[0]
with torch.no_grad():
    h = m(input_ids=torch.tensor(ii), attention_mask=torch.tensor(mm)).last_hidden_state.numpy()
print("max abs diff vs ONNX:", float(np.abs((h - ref) * mm[..., None]).max()))
m.save_pretrained(out); cfg.save_pretrained(out)
import shutil; shutil.copy(f"{st_dir}/tokenizer.json", out)
