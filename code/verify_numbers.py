"""Recompute every derived number printed in Attention in Language Models: Where the Weight Goes (run before each build).
Config values are copied from each model's published config.json; code/check_configs.py
re-reads them from Hugging Face."""
import math
R = {}; BAD = []
def chk(name, val, expect, tol=1e-9):
    ok = abs(val - expect) <= tol * max(1, abs(expect))
    R[name] = val
    print(f"{'OK ' if ok else 'BAD'} {name:38s} {val!r}  (printed {expect})")
    if not ok: BAD.append(name)

# ---- Ch 2 position: Llama-3.1-8B rope_theta 500000, d_h 128, llama3 scaling factor 8, low 1, high 4, orig 8192
base, dh = 500000.0, 128
theta = [base ** (-2 * i / dh) for i in range(dh // 2)]
wl = [2 * math.pi / t for t in theta]
chk("pairs", dh // 2, 64)
chk("wavelength pair0", round(wl[0], 2), 6.28)
chk("theta63 (x1e-6)", round(theta[63] * 1e6, 2), 2.46)
chk("wavelength pair63 (M tokens)", round(wl[63] / 1e6, 2), 2.56)
chk("angle pair63 over 8192", round(theta[63] * 8192, 3), 0.020)
chk("pairs full turn within 8192", sum(w <= 8192 for w in wl), 35)
orig, fac, lo, hi = 8192, 8, 1, 4
low_wl, high_wl = orig / lo, orig / hi
keep = sum(w < high_wl for w in wl); slow = sum(w > low_wl for w in wl); band = 64 - keep - slow
chk("llama3 keep (wl<2048)", keep, 29); chk("llama3 slowed (wl>8192)", slow, 29); chk("llama3 blended", band, 6)
chk("theta63 scaled (x1e-7)", round(theta[63] / fac * 1e7, 2), 3.07)
chk("angle63 scaled over 131072", round(theta[63] / fac * 131072, 3), 0.040)
chk("llama3 length gain", 131072 / 8192, 16)
chk("dsv3 yarn 4096x40", 4096 * 40, 163840)
# Qwen3-Next partial rotary
chk("q3next rotated dims", 256 * 0.25, 64)
chk("q3next rotated pairs", 256 * 0.25 / 2, 32)
wlq = [2 * math.pi / (1e7 ** (-2 * i / 64)) for i in range(32)]
chk("q3next slowest wavelength (M)", round(wlq[-1] / 1e6, 1), 38.0)

# ---- Ch 3 fast exact attention
S = 131072
chk("score entries per head 128K (bn)", round(S * S / 1e9, 1), 17.2)
chk("score entries 8K per head (M)", round(8192 ** 2 / 1e6, 1), 67.1)
ml = 3 * math.exp(-3) + 1
chk("online softmax merge toy", round(ml, 3), 1.149)

# ---- Ch 5 fewer tokens
chk("gptoss sliding layers", 36 // 2, 18)
chk("longformer reach 18 sliding x 128 (toy all-window 36)", 36 * 128, 4608)
chk("dsv4 hca entries 1M/128", 1048576 / 128, 8192)
chk("dsv4 csa entries 1M/4", 1048576 / 4, 262144)
chk("dsa share of 128K read", round(2048 / 131072 * 100, 2), 1.56)

# ---- Ch 6 fixed state (Qwen3-Next)
state = 32 * 128 * 128
chk("gdn state per layer", state, 524288)
per_tok = 2 * 2 * 256
chk("attn numbers per token per layer", per_tok, 1024)
chk("break-even tokens", state / per_tok, 512)
chk("attn at 262144", 262144 * per_tok, 268435456)
chk("ratio at 262144", 262144 * per_tok / state, 512)
chk("full attention layers", 48 // 4, 12)
chk("linear head state d128", 128 * 128, 16384)
chk("kimi linear MLA layers", 7, 7); chk("kimi KDA layers", 27 - 7, 20)

# ---- Ch 7 per-token cache, numbers per token per layer (no bytes)
chk("L8B GQA per token per layer", 2 * 8 * 128, 2048)
chk("L8B MHA per token per layer", 2 * 32 * 128, 8192)
chk("DSV3 MLA per token per layer", 512 + 64, 576)
chk("DSV3 MHA-equivalent per token per layer", 128 * (192 + 128), 40960)
chk("DSV3 ratio", round(40960 / 576, 1), 71.1)
chk("gptoss full layer per token", 2 * 8 * 64, 1024)
chk("V4 shared entry", 512, 512)
print(len(R), "checks;", "BAD:", BAD); assert not BAD

# ---- Book Author edition: byte consequences (2 bytes per number, BF16)
chk("L8B KV bytes/token (KiB)", 2*8*128*32*2/1024, 128)
chk("L8B KV full ctx (GiB)", 2*8*128*32*2*131072/2**30, 16)
chk("L70B KV bytes/token (KiB)", 2*8*128*80*2/1024, 320)
chk("L70B MHA bytes/token (MiB)", 2*64*128*80*2/2**20, 2.5)
chk("L70B MHA full ctx (GiB)", 2*64*128*80*2*131072/2**30, 320)
chk("score matrix 8K bytes (MiB)", 8192**2*2/2**20, 128)
chk("32 heads (GiB)", 8192**2*2*32/2**30, 4)
chk("QKVO 8K (MiB)", (8192*4096*2*2 + 8192*1024*2*2)/2**20, 160)
print(len(R), "checks;", "BAD:", BAD); assert not BAD

# ---- Book rules edition (17 Dec 2026): new and changed numbers
KiB, MiB, GiB = 1024, 2**20, 2**30
# Ch 1
chk("L8B QKV weights per layer (M)", round((4096*4096 + 2*4096*1024)/1e6, 1), 25.2)
chk("WK share of WQ", 4096*1024/(4096*4096), 0.25)
chk("e^sqrt(128) (approx 82,000)", round(math.exp(math.sqrt(128)), -3), 82000)
def softmax(z):
    e = [math.exp(x - max(z)) for x in z]; s = sum(e); return [x/s for x in e]
toy = [-2, -1, 0, 1, 2]
p_s = max(softmax(toy)); p_u = max(softmax([x*math.sqrt(128) for x in toy]))
chk("toy top weight scaled", round(p_s, 2), 0.64)
chk("toy top weight unscaled", round(p_u, 5), 0.99999)
chk("slope scaled", round(p_s*(1-p_s), 2), 0.23)
chk("slope unscaled (x1e-6)", round(p_u*(1-p_u)*1e6), 12)
ratio = (p_s*(1-p_s))/(p_u*(1-p_u))
chk("slope ratio (approx 19,000)", round(ratio, -3), 19000)
chk("signal ratio after scale (approx 1,700)", round(ratio/math.sqrt(128), -2), 1700)
chk("sink toy each", round(1/(math.exp(2)+4), 3), 0.088)
chk("sink toy total", round(4/(math.exp(2)+4), 2), 0.35)
chk("causal pairs 131072 (bn)", round(131072*131073/2/1e9, 2), 8.59)
# Ch 2
chk("DSV4 yarn 65536 x 16", 65536*16, 1048576)
chk("Qwen4 rotated dims", 256*0.25, 64)
chk("MiniMax M3 rotated share", 64/128, 0.5)
chk("Gemma 4 global rotated dims", 512*0.25, 128)
# Ch 3
chk("8K scores / 8K x 128 query matrix", 8192**2/(8192*128), 64)
chk("Q per head at 8K (M numbers)", round(8192*128/1e6, 2), 1.05)
# Ch 4
chk("L8B FP8 KiB/token", 2*8*128*32*1/KiB, 64)
chk("L8B FP8 full ctx GiB", 2*8*128*32*1*131072/GiB, 8)
chk("V4 entry bytes FP8+BF16 rope", 448*1 + 64*2, 576)
chk("V4 entry bytes pure BF16", 512*2, 1024)
mla_w = 7168*576 + 512*32768; full_w = 7168*128*(192+128)
chk("DSV3 KV path weights", mla_w, 20905984)
chk("DSV3 KV path ratio", round(full_w/mla_w, 0), 14)
# Ch 5
chk("Gemma 4 window reach", 50*1024, 51200)
chk("Gemma 4 reach share of 262144", round(51200/262144, 2), 0.2)
sl = 50*1024*2*16*256                  # window layers, capped at 1,024 tokens
gl_kv = 10*262144*2*4*512              # global layers, keys and values stored
gl_k = 10*262144*4*512                 # global layers, one vector stored
chk("Gemma global share >90% (k and v)", gl_kv/(gl_kv+sl) > 0.9, True)
chk("Gemma global share >90% (k=v)", gl_k/(gl_k+sl) > 0.9, True)
chk("M3 tokens read (16 blocks x 128)", 16*128, 2048)
chk("M3 sparse layers", 60-3, 57)
chk("M3 KiB/token BF16", 2*4*128*60*2/KiB, 120)
v4pro = [128] + [128, 4]*30 + [0]      # compress_ratios, last entry = MTP layer
chk("V4-Pro CSA layers", v4pro[:61].count(4), 30)
chk("V4-Pro HCA layers", v4pro[:61].count(128), 31)
chk("Qwen4 512 blocks x 4", 512*4, 2048)
# Ch 6 (layer patterns copied from the configs)
nano = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
chk("Nemotron 3 Nano layers", len(nano), 52)
chk("Nemotron 3 Nano Mamba-2", nano.count("M"), 23)
chk("Nemotron 3 Nano attention", nano.count("*"), 6)
chk("Qwen3.5 layers 45 + 15", 60//4*3 + 60//4, 60)
chk("Qwen4 layers 30 + 10", 40//4*3 + 40//4, 40)
chk("Granite 4.0-H Small 36:4", 36/4, 9)
chk("Nemotron 3 Super 40:8", 40/8, 5)
# Ch 7, Table 7.2 (131,072 tokens)
S = 131072
t72 = {
  "L8B BF16": 2*8*128*32*2, "L8B FP8": 2*8*128*32,
  "M3": 2*4*128*60*2, "DSV3": 576*61*2, "gpt-oss": 18*1024*2,
  "Qwen3-Next": 12*1024*2, "Qwen4": 10*1024*2 + 10*128/4*2,
  "V4-Pro": 30*(576/4 + 128*0.5/4) + 31*576/128,
}
want_kib = {"L8B BF16": 128, "L8B FP8": 64, "M3": 120, "DSV3": 68.6,
            "gpt-oss": 36, "Qwen3-Next": 24, "Qwen4": 20.6, "V4-Pro": 4.8}
want_gib = {"L8B BF16": 16, "L8B FP8": 8, "M3": 15, "DSV3": 8.6,
            "gpt-oss": 4.5, "Qwen3-Next": 3, "Qwen4": 2.6, "V4-Pro": 0.6}
for k, b in t72.items():
    chk(f"T7.2 {k} KiB/token", round(b/KiB, 1), want_kib[k])
    chk(f"T7.2 {k} GiB", round(b*S/GiB, 1), want_gib[k])
chk("T7.2 gpt-oss window layers MiB", 18*128*1024*2/MiB, 4.5)
chk("T7.2 Qwen3-Next states MiB", 36*524288*2/MiB, 36)
M = 1048576
v4_1m = 30*(M//4)*(576 + 64) + 31*(M//128)*576
gqa8 = 2*8*128*2*61*M
chk("V4-Pro cache at 1M (GiB)", round(v4_1m/GiB, 1), 4.8)
chk("GQA-8 BF16 61 layers at 1M (GiB)", gqa8/GiB, 244)
chk("V4 share of GQA-8 (%)", round(v4_1m/gqa8*100, 1), 2.0)
chk("40 GiB / L8B BF16 contexts", int(40 // 16), 2)
chk("40 GiB / L8B FP8 contexts", int(40 // 8), 5)
chk("40 GiB / V4-Pro contexts > 60", 40*GiB/(t72["V4-Pro"]*S) > 60, True)
# ---- Close-for-Leanpub edition (20 Dec 2026): new and changed numbers
GB = 1e9
# Ch 3: decode read time, Llama-3.1-8B BF16 at 131,072 tokens, H100 SXM 3.35 TB/s
cache_b = 2*8*128*2*32*131072
chk("L8B cache GB", round(cache_b/GB, 1), 17.2)
chk("L8B cache read ms", round(cache_b/3.35e12*1e3, 1), 5.1)
w_b = 8.03e9*2
chk("L8B weights GB", round(w_b/GB, 1), 16.1)
chk("L8B weights read ms", round(w_b/3.35e12*1e3, 1), 4.8)
chk("decode read ms total", round((cache_b+w_b)/3.35e12*1e3, 1), 9.9)
chk("tokens/s ceiling ~100", round(1/((cache_b+w_b)/3.35e12), -1), 100)
chk("L8B cache 8K GiB", 2*8*128*2*32*8192/GiB, 1)
chk("L8B cache 8K read ms", round(2*8*128*2*32*8192/3.35e12*1e3, 1), 0.3)
# Ch 4: V4.1-Flash cross-layer sharing (config kv_source/index_source; report 890 B/token)
kv_src, idx_src, csa2_layers = [2, 8, 14, 20], [2, 8, 14, 20, 24, 28, 32, 36], 40 - 2
chk("V4.1 storing layers", len(kv_src), 4)
chk("V4.1 CSA2 layers", csa2_layers, 38)
chk("V4.1 indexer layers", len(idx_src), 8)
chk("V4.1 about one in ten store", round(csa2_layers/len(kv_src)), 10)
chk("V4-Flash 3514 B / 890 B ~ 4", round(3514/890), 4)
# MiniMax M4: one 256-wide key=value vector vs M3 GQA 2x4x128
chk("M4 entry vs M3 (quarter)", (2*4*128)/256, 4)
# Ch 5: Gemma 4 window reach
chk("Gemma4 reach 50x1024", 50*1024, 51200)
# Ch 7, Table 7.2: Gemma 4 and V4.1-Flash at 131,072
g_glob = 2*4*512*2*10
chk("Gemma4 global KiB/token", g_glob/KiB, 80)
chk("Gemma4 global GiB", g_glob*S/GiB, 10)
g_win = 50*1024*2*16*256*2
chk("Gemma4 window GiB", round(g_win/GiB, 2), 0.78)
chk("Gemma4 total GiB", round((g_glob*S+g_win)/GiB, 1), 10.8)
chk("Gemma4 global share >90% at 262144", g_glob*262144/(g_glob*262144+g_win) > 0.9, True)
chk("V4.1 KiB/token", round(890/KiB, 2), 0.87)
chk("V4.1 GiB at 131072", round(890*S/GiB, 2), 0.11)
chk("T7.2 largest/smallest > 140", t72["L8B BF16"]/890 > 140, True)
chk("40 GiB / V4.1 contexts > 300", 40*GiB/(890*S) > 300, True)
# MiniMax M4 (no public config): constants from the MSA2 paper (arXiv 2612.07395) and the M4 report (arXiv 2612.11484)
m4_layers, m4_q, m4_kv, m4_w, m4_blk, m4_top = 68, 128, 1, 256, 16, 128
chk("M4 entry numbers per token per layer", m4_kv*m4_w, 256)
chk("M4 value dims (non-rotary)", 192, 256-64)
chk("M4 selected tokens", m4_blk*m4_top, 2048)
chk("M4 main KV per token KiB (BF16)", m4_layers*m4_w*2/KiB, 34)
# V4.1-Flash candidate pool (config candidate_topk_blocks x candidate_block_size)
chk("V4.1 candidate pool", 2048*8, 16384)
print(len(R), "checks;", "BAD:", BAD); assert not BAD
