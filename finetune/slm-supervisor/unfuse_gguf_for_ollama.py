"""Rewrite an Unsloth (new llama.cpp) Qwen3.5 GGUF into the layout Ollama 0.34 loads.

Splits attn_qkv_gate -> attn_qkv + attn_gate and ssm_beta_alpha -> ssm_beta + ssm_alpha
(plain row concatenation, checked against the base GGUF: r = 0.997 vs ~0 for other orders),
and drops the multi-token-prediction block (blk.32 nextn.*), which Ollama 0.34 does not load.
Quantized rows are sliced byte-wise, so no weight is re-quantized.
"""
import sys
import numpy as np
import gguf
sys.path.insert(0, gguf.__path__[0] + "/scripts")
from gguf_new_metadata import MetadataDetails

src, dst = sys.argv[1], sys.argv[2]
reader = gguf.GGUFReader(src)
arch = "qwen35"
blocks = int(reader.get_field(f"{arch}.block_count").contents())
mtp = int(reader.get_field(f"{arch}.nextn_predict_layers").contents())
keep_blocks = blocks - mtp
writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)

for field in reader.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF.") or field.name == f"{arch}.nextn_predict_layers":
        continue
    val_type = field.types[0]
    sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
    value = keep_blocks if field.name == f"{arch}.block_count" else field.contents()
    if field.name.startswith(arch + ".") and isinstance(value, list) and len(value) == blocks:
        value = value[:keep_blocks]  # per-layer arrays (e.g. attention.recurrent_layers) lose the MTP layer
        print("trimmed", field.name)
    writer.add_key_value(field.name, value, val_type, sub_type=sub_type)

out = []
for t in reader.tensors:
    if t.name.startswith(f"blk.{keep_blocks}.") or any(t.name.startswith(f"blk.{b}.") for b in range(keep_blocks + 1, blocks)):
        continue
    if t.name.endswith(".attn_qkv_gate.weight"):
        rows = int(t.shape[1]); gate_rows = rows // 3  # qkv 8192 + gate 4096
        prefix = t.name[: -len("attn_qkv_gate.weight")]
        out += [(prefix + "attn_qkv.weight", t.data[: rows - gate_rows], t.tensor_type), (prefix + "attn_gate.weight", t.data[rows - gate_rows:], t.tensor_type)]
    elif t.name.endswith(".ssm_beta_alpha.weight"):
        half = int(t.shape[1]) // 2
        prefix = t.name[: -len("ssm_beta_alpha.weight")]
        out += [(prefix + "ssm_beta.weight", t.data[:half], t.tensor_type), (prefix + "ssm_alpha.weight", t.data[half:], t.tensor_type)]
    else:
        out.append((t.name, t.data, t.tensor_type))

out = [(n, np.ascontiguousarray(d), q) for n, d, q in out]
for name, data, qtype in out:
    writer.add_tensor_info(name, data.shape, data.dtype, data.nbytes, qtype)
writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_ti_data_to_file()
for name, data, qtype in out:
    writer.write_tensor_data(data, tensor_endianess=reader.endianess)
writer.close()
print("wrote", dst, len(out), "tensors,", keep_blocks, "blocks")
