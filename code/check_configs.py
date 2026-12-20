"""Re-read the published config.json of every 2025-2026 model the book prints
architecture numbers for, and check each printed value.
Run from the book folder:  python3 code/check_configs.py   (needs network access)
Llama-3.1 configs are gated on Hugging Face and are not fetched here."""
import json, sys, urllib.request

def cfg(repo):
    url = f"https://huggingface.co/{repo}/resolve/main/config.json"
    with urllib.request.urlopen(url, timeout=60) as r:
        c = json.load(r)
    return c.get("text_config", c)

BAD = []
def chk(model, name, val, want):
    ok = val == want
    print(f"{'OK ' if ok else 'BAD'} {model:22s} {name:34s} {val!r}")
    if not ok:
        BAD.append((model, name, val, want))

c = cfg("deepseek-ai/DeepSeek-V3")
chk("DeepSeek-V3", "kv_lora_rank", c["kv_lora_rank"], 512)
chk("DeepSeek-V3", "qk_rope_head_dim", c["qk_rope_head_dim"], 64)
chk("DeepSeek-V3", "num_key_value_heads", c["num_key_value_heads"], 128)
chk("DeepSeek-V3", "num_hidden_layers", c["num_hidden_layers"], 61)

c = cfg("deepseek-ai/DeepSeek-V3.2")
chk("DeepSeek-V3.2", "index_topk", c["index_topk"], 2048)
chk("DeepSeek-V3.2", "index_n_heads", c["index_n_heads"], 64)

c = cfg("deepseek-ai/DeepSeek-V4-Pro")
r = c["compress_ratios"][:c["num_hidden_layers"]]
chk("DeepSeek-V4-Pro", "num_hidden_layers", c["num_hidden_layers"], 61)
chk("DeepSeek-V4-Pro", "CSA layers (ratio 4)", r.count(4), 30)
chk("DeepSeek-V4-Pro", "HCA layers (ratio 128)", r.count(128), 31)
chk("DeepSeek-V4-Pro", "index_topk", c["index_topk"], 1024)
chk("DeepSeek-V4-Pro", "sliding_window", c["sliding_window"], 128)
chk("DeepSeek-V4-Pro", "head_dim", c["head_dim"], 512)
chk("DeepSeek-V4-Pro", "num_key_value_heads", c["num_key_value_heads"], 1)
chk("DeepSeek-V4-Pro", "max_position_embeddings", c["max_position_embeddings"], 1048576)
rs = c["rope_scaling"]
chk("DeepSeek-V4-Pro", "yarn factor x original",
    rs["factor"] * rs["original_max_position_embeddings"], 1048576)

c = cfg("openai/gpt-oss-120b")
chk("gpt-oss-120b", "sliding layers", c["layer_types"].count("sliding_attention"), 18)
chk("gpt-oss-120b", "sliding_window", c["sliding_window"], 128)
chk("gpt-oss-120b", "heads q/kv", (c["num_attention_heads"], c["num_key_value_heads"]), (64, 8))

c = cfg("google/gemma-4-31B")
chk("Gemma 4 31B", "sliding layers", c["layer_types"].count("sliding_attention"), 50)
chk("Gemma 4 31B", "layers", c["num_hidden_layers"], 60)
chk("Gemma 4 31B", "sliding_window", c["sliding_window"], 1024)
chk("Gemma 4 31B", "max_position_embeddings", c["max_position_embeddings"], 262144)
chk("Gemma 4 31B", "kv heads (window, global)",
    (c["num_key_value_heads"], c["num_global_key_value_heads"]), (16, 4))
chk("Gemma 4 31B", "head dims (window, global)", (c["head_dim"], c["global_head_dim"]), (256, 512))
chk("Gemma 4 31B", "attention_k_eq_v", c["attention_k_eq_v"], True)
chk("Gemma 4 31B", "global partial_rotary_factor",
    c["rope_parameters"]["full_attention"]["partial_rotary_factor"], 0.25)

c = cfg("MiniMaxAI/MiniMax-M3")
sa = c["sparse_attention_config"]
chk("MiniMax M3", "sparse layers", sum(sa["sparse_attention_freq"]), 57)
chk("MiniMax M3", "block size x top blocks", sa["sparse_block_size"] * sa["sparse_topk_blocks"], 2048)
chk("MiniMax M3", "index heads", sa["sparse_num_index_heads"], 4)
chk("MiniMax M3", "heads q/kv/dim",
    (c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]), (64, 4, 128))
chk("MiniMax M3", "use_qk_norm", c["use_qk_norm"], True)
chk("MiniMax M3", "rotary_dim", c["rotary_dim"], 64)

c = cfg("Qwen/Qwen3-Next-80B-A3B-Instruct")
chk("Qwen3-Next", "full_attention_interval", c["full_attention_interval"], 4)
chk("Qwen3-Next", "layers", c["num_hidden_layers"], 48)
chk("Qwen3-Next", "linear value heads x 128 x 128",
    c["linear_num_value_heads"] * c["linear_key_head_dim"] * c["linear_value_head_dim"], 524288)

c = cfg("Qwen/Qwen3.5-397B-A17B")
chk("Qwen3.5-397B", "linear layers", c["layer_types"].count("linear_attention"), 45)
chk("Qwen3.5-397B", "attn_output_gate", c["attn_output_gate"], True)

c = cfg("Qwen/Qwen4-35B-A3B")
chk("Qwen4-35B-A3B", "linear layers", c["layer_types"].count("linear_attention"), 30)
chk("Qwen4-35B-A3B", "indexer_budget", c["indexer_budget"], 2048)
chk("Qwen4-35B-A3B", "indexer_compress_ratio", c["indexer_compress_ratio"], 4)
chk("Qwen4-35B-A3B", "max_position_embeddings", c["max_position_embeddings"], 1048576)
chk("Qwen4-35B-A3B", "output_gate_type", c["output_gate_type"], "sigmoid")
chk("Qwen4-35B-A3B", "partial_rotary_factor", c["partial_rotary_factor"], 0.25)

c = cfg("moonshotai/Kimi-Linear-48B-A3B-Instruct")
la = c["linear_attn_config"]
chk("Kimi Linear", "KDA / MLA layers", (len(la["kda_layers"]), len(la["full_attn_layers"])), (20, 7))
chk("Kimi Linear", "mla_use_nope", c["mla_use_nope"], True)

c = cfg("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16")
p = c["hybrid_override_pattern"]
chk("Nemotron 3 Nano", "Mamba-2 / attention", (p.count("M"), p.count("*")), (23, 6))
chk("Nemotron 3 Nano", "kv heads x head_dim", (c["num_key_value_heads"], c["head_dim"]), (2, 128))

c = cfg("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16")
p = c["hybrid_override_pattern"]
chk("Nemotron 3 Super", "Mamba-2 / attention", (p.count("M"), p.count("*")), (40, 8))

c = cfg("inclusionAI/Ling-2.5-1T")
chk("Ling 2.5 1T", "layer_group_size (7 linear + 1 MLA)", c["layer_group_size"], 8)

c = cfg("ibm-granite/granite-4.0-h-small")
chk("Granite 4.0-H Small", "mamba / attention",
    (c["layer_types"].count("mamba"), c["layer_types"].count("attention")), (36, 4))

c = cfg("deepseek-ai/DeepSeek-V4.1-Flash")
chk("DeepSeek-V4.1-Flash", "num_hidden_layers", c["num_hidden_layers"], 40)
chk("DeepSeek-V4.1-Flash", "kv_source_layer_ids", c["kv_source_layer_ids"], [2, 8, 14, 20])
chk("DeepSeek-V4.1-Flash", "index_source_layer_ids (count)", len(c["index_source_layer_ids"]), 8)
chk("DeepSeek-V4.1-Flash", "index_topk", c["index_topk"], 512)
chk("DeepSeek-V4.1-Flash", "heads q/kv", (c["num_attention_heads"], c["num_key_value_heads"]), (64, 1))
chk("DeepSeek-V4.1-Flash", "sliding_window", c["sliding_window"], 128)

c = cfg("moonshotai/Kimi-K3.1-Pro")
la = c["linear_attn_config"]
chk("Kimi K3.1 Pro", "KDA / MLA layers", (len(la["kda_layers"]), len(la["full_attn_layers"])), (69, 24))

for repo, shared, layers in [("google/gemma-4-E2B-it", 20, 35), ("google/gemma-4-E4B-it", 18, 42)]:
    c = cfg(repo)
    chk(repo.split("/")[1], "num_kv_shared_layers / layers", (c["num_kv_shared_layers"], c["num_hidden_layers"]), (shared, layers))
c = cfg("deepseek-ai/DeepSeek-V4.1-Flash")
chk("DeepSeek-V4.1-Flash", "candidate pool blocks x size", (c["candidate_topk_blocks"], c["candidate_block_size"]), (2048, 8))
r = c["compress_ratios"][:40]
chk("DeepSeek-V4.1-Flash", "ratio-2 / ratio-1 layers", (r.count(2), r.count(1)), (18, 20))

print(len(BAD), "mismatches")
sys.exit(1 if BAD else 0)
