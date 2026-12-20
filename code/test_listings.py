"""Run every Python block of every chapter, in order, one namespace per chapter,
and check each printed result against what the text says it prints.
Then run the variants the text describes in prose (e.g. "set T = 1 and it
still prints True") and check those too.
Run from the book folder:  python3 code/test_listings.py   (needs PyTorch, CPU is enough)"""
import glob, re, io, contextlib, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Substrings the text says each chapter's blocks print, in order of appearance.
EXPECT = {
    "04_ch01.md": ["tensor([1., 0., 0., 0., 0.])", "tensor([1., 1., 1., 1., 1.])", "True"],
    "05_ch02.md": ["6.28318", "2559195.5", "\n35\n", "True"],
    "06_ch03.md": ["True"],
    "07_ch04.md": ["[True, True, True, True, False, False, False, False]", "True\n", "True"],
    "08_ch05.md": ["[16, 4, 7]", "torch.Size([1, 16, 8]) True"],
    "09_ch06.md": ["16 True"],
    "10_ch07.md": [
        "Llama-3.1-8B        GQA 32/8",
        "DeepSeek-V3.2       MLA, latent 512 + rope 64; indexer picks 2048",
        "gpt-oss-120b        GQA 64/8; window 128 in 18 of 36 layers",
        "Gemma-4-31B         GQA 32/16; window 1024 in 50 of 60 layers",
        "DeepSeek-V4-Pro     MQA 128/1; window 128; merge [4, 128] tokens per entry; indexer picks 1024",
        "Qwen4-35B-A3B       GQA 16/2; indexer picks 2048; linear layers, 1 in 4 full",
        "DeepSeek-V4.1-Flash MQA 64/1; window 128; merge [2] tokens per entry; indexer picks 512; KV stored in 4 layers",
    ],
}

ok = True
spaces = {}
for p in sorted(glob.glob(os.path.join(ROOT, "build", "md", "*_ch0*.md"))):
    name = os.path.basename(p)
    blocks = re.findall(r"```python\n(.*?)```", open(p, encoding="utf-8").read(), re.S)
    ns, buf = {}, io.StringIO()
    for k, b in enumerate(blocks):
        long = [ln for ln in b.splitlines() if len(ln) > 64]
        if long:
            ok = False; print("LONG LINE", name, k, long)
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(b, f"{name}:{k}", "exec"), ns)
        except Exception as e:
            ok = False; print("FAIL", name, k, e)
    out = buf.getvalue()
    pos = 0
    for s in EXPECT.get(name, []):
        j = out.find(s, pos)
        if j < 0:
            ok = False; print("MISMATCH", name, repr(s))
        else:
            pos = j + len(s)
    spaces[name] = (blocks, ns)
    print(f"== {name}: {len(blocks)} blocks\n{out}")


def run(src, ns=None):
    ns = {} if ns is None else ns
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(src, ns)
    return buf.getvalue()


def variant(label, name, block, old, new, expect):
    global ok
    src = spaces[name][0][block]
    assert old in src, (label, old)
    out = run(src.replace(old, new))
    good = expect in out
    ok &= good
    print(f"{'OK ' if good else 'BAD'} variant {label}: {out.strip()[-80:]!r}")


# Prose claims about edited listings
variant("2.1 key at 51 -> False", "05_ch02.md", 0,
        "rope(k, 50)", "rope(k, 51)", "False")
variant("3.1 T = 1 -> True", "06_ch03.md", 0, "S, d_h, T = 256, 64, 32",
        "S, d_h, T = 256, 64, 1", "True")
variant("3.1 T = 256 -> True", "06_ch03.md", 0, "S, d_h, T = 256, 64, 32",
        "S, d_h, T = 256, 64, 256", "True")
variant("3.1 drop fix on o -> False", "06_ch03.md", 0,
        "o = o * fix + p @ v", "o = o + p @ v", "False")
variant("4.1 repeat -> 0,1,0,1", "07_ch04.md", 0,
        "repeat_interleave(group, dim=0)", "repeat(group, 1, 1)",
        "[True, False, True, False, True, False, True, False]")
variant("6.1 S = 600 -> 16 True", "09_ch06.md", 0,
        "S, d_k, d_v = 6, 4, 4", "S, d_k, d_v = 600, 4, 4", "16 True")
src7 = spaces["10_ch07.md"][0][0]
cut = src7.replace('    if c.get("kv_lora_rank"):\n        parts.append(f"MLA, latent {c[\'kv_lora_rank\']}"\n                     f" + rope {c[\'qk_rope_head_dim\']}")\n    elif kv == 1:', '    if kv == 1:')
assert cut != src7
out = run(cut)
good = "DeepSeek-V3.2       MHA; indexer picks 2048" in out
ok &= good
print(f"{'OK ' if good else 'BAD'} variant 7.1 without MLA branch -> MHA")

# GQA averaging is not the MHA output (4.1 prose: "the average of 4 heads is a new head")
ns4 = spaces["07_ch04.md"][1]
import torch
torch.set_default_dtype(torch.float32)  # Listing 6.1 set float64
torch.manual_seed(1)
d, n_h, n_kv, d_h, S, group = ns4["d"], ns4["n_h"], ns4["n_kv"], ns4["d_h"], ns4["S"], ns4["group"]
W_Km = torch.randn(d, n_h * d_h) / d ** 0.5
W_Vm = torch.randn(d, n_h * d_h) / d ** 0.5
km, vm = ns4["heads"](W_Km, n_h), ns4["heads"](W_Vm, n_h)
sdpa = ns4["sdpa"]
mha = sdpa(ns4["q"], km, vm, is_causal=True)
kp, vp = (t.view(n_kv, group, S, d_h).mean(1) for t in (km, vm))
gqa = sdpa(ns4["q"], kp, vp, is_causal=True, enable_gqa=True)
good = not torch.allclose(gqa, mha, atol=1e-6)
ok &= good
print(f"{'OK ' if good else 'BAD'} averaged GQA differs from MHA")

print("ALL LISTINGS OK" if ok else "LISTING CHECKS FAILED")
sys.exit(0 if ok else 1)
