"""Self-check on untrained weights: python test_opal.py"""
import json, os, tempfile
import torch
from opal import tokenizer as tk

tmp = tempfile.mkdtemp()
if not os.path.exists(tk.PATH):              # before data.py has run: learn a tiny vocabulary just for the test
    tk.PATH = os.path.join(tmp, "tokenizer.json")
    tk.train(["Hello there, how are you? I'm fine. Draw a dog. é ü 日本"] * 50)
assert tk.decode_text(tk.encode_text("Hello é 日本 ok")) == "Hello é 日本 ok"

from opal.model import Opal, Config, load
from opal.vq import VQ
from server import Reader, chat

torch.manual_seed(0)
small = dict(dim=64, n_layers=2, n_heads=4, hidden=128, n_groups=3)
m = Opal(Config(groups=[0, 1, 2], **small))

# training step with 3 groups: loss is finite; the selector and every group get gradient
x = torch.randint(0, tk.VOCAB_SIZE, (2, 64))
_, loss, ce = m(x[:, :-1], x[:, 1:])
loss.backward()
assert torch.isfinite(loss) and m.blocks[0].moe.selector.weight.grad is not None
assert all(g.w1.grad is not None and g.w1.grad.abs().sum() > 0 for g in m.blocks[0].moe.groups.values())

# the fast GPU expert kernel computes the same thing as the plain CPU path
if torch.cuda.is_available():
    g = m.blocks[0].moe.groups["0"]
    h = torch.randn(300, 64)
    cpu = g(h)[0]
    gpu = g.cuda()(h.cuda())[0].cpu()
    assert (cpu - gpu).abs().max() / cpu.abs().max() < 0.05, "grouped GEMM disagrees with the CPU path"
    g.cpu()

# checkpoints split into backbone / groups / selector and load back identically
os.makedirs(os.path.join(tmp, "ck"))
json.dump(small, open(os.path.join(tmp, "ck", "config.json"), "w"))
for part in ["backbone", "selector", 0, 1, 2]:
    torch.save(m.part(part), os.path.join(tmp, "ck", "group_%d.pt" % part if isinstance(part, int) else part + ".pt"))
m2, found = load([0, 1, 2], path=os.path.join(tmp, "ck"), device="cpu", dtype=torch.float32)
assert found == ["backbone", "selector", 0, 1, 2]
with torch.no_grad():
    assert torch.allclose(m(x)[0], m2(x)[0], atol=1e-5)
one, _ = load([1], path=os.path.join(tmp, "ck"), device="cpu", dtype=torch.float32)   # a stage trains one group alone
assert len(one.blocks[0].moe.groups) == 1 and torch.isfinite(one(x)).all()

# KV-cached decoding matches a full forward pass
ids = tk.encode_chat([{"role": "user", "content": "hi"}])
caches = [[] for _ in m.blocks]
with torch.no_grad():
    m(torch.tensor([ids[:-1]]), caches=caches)
    step = m(torch.tensor([ids[-1:]]), caches=caches, pos=len(ids) - 1)[0, -1]
    assert torch.allclose(step, m(torch.tensor([ids]))[0, -1], atol=1e-4)

# a prompt fed in chunks matches one pass; shared keys/values (GQA) and a YaRN-stretched window still run
with torch.no_grad():
    ids = torch.randint(0, tk.VOCAB_SIZE, (1, 50))
    caches = [[] for _ in m.blocks]
    m(ids[:, :30], caches=caches)
    assert torch.allclose(m(ids[:, 30:], caches=caches, pos=30)[0, -1], m(ids)[0, -1], atol=1e-4)
    g = Opal(Config(groups=[0], n_kv_heads=2, ctx=256, rope_ctx=64, **small))
    caches = [[] for _ in g.blocks]
    g(ids[:, :30], caches=caches)
    assert caches[0][0].shape[1] == 2 and torch.allclose(g(ids[:, 30:], caches=caches, pos=30)[0, -1], g(ids)[0, -1], atol=1e-4)
from opal.model import rope_freqs
f0, s0 = rope_freqs(Config(**small), "cpu")
f1, s1 = rope_freqs(Config(ctx=262144, **small), "cpu")
assert s0 == 1.0 and s1 > 1 and torch.allclose(f1[0], f0[0]) and torch.allclose(f1[-1], f0[-1] / 64)   # fast kept, slow stretched

# 8-bit expert weights (for running): about the same next-word odds, half the expert memory
from opal.model import to_q8
import copy
q = to_q8(copy.deepcopy(m)).eval()
with torch.no_grad():
    full, small8 = m(x)[0].float().log_softmax(-1), q(x)[0].float().log_softmax(-1)
assert (full.exp() * (full - small8)).sum(-1).mean() < 0.01, "8-bit Opal drifts too far"
assert q.blocks[0].moe.groups["0"].w1.dtype == torch.int8
q2, _ = load([0, 1, 2], path=os.path.join(tmp, "ck"), device="cpu", dtype=torch.float32, q8=True)   # shrunk while loading
with torch.no_grad():
    assert torch.allclose(q2(x)[0], q(x)[0], atol=1e-4)

# 3 Opals at once, thinking capped at 20 tokens, and never a picture (Opal 1 doesn't draw)
ids = tk.encode_chat([{"role": "user", "content": "draw a dog"}], think=True)
rows = [[] for _ in range(3)]
for s in m.generate(ids, n=3, think_budget=20, max_new=300):
    for b, t in enumerate(s):
        if t >= 0: rows[b].append(t)
for r in rows:
    assert tk.END_THINK not in r or r.index(tk.END_THINK) <= 20, r[:30]
    assert not any(t in (tk.IMAGE, tk.END_IMAGE) or t >= tk.IMG0 for t in r), r[:30]

# image tokenizer: 256x256 picture <-> 1024 codes
vq = VQ()
codes = vq.encode(torch.rand(1, 3, tk.IMG_SIZE, tk.IMG_SIZE) * 2 - 1)
assert codes.shape == (1, tk.IMG_TOKENS) and vq.decode(codes).shape == (1, 3, tk.IMG_SIZE, tk.IMG_SIZE)

# server: token stream -> UI events (UTF-8 split across tokens, thinking)
r = Reader(thinking=True)
toks = tk.encode_text("é 日本") + [tk.END_THINK] + tk.encode_text("ok")
ev = [e for t in toks for e in r.feed(t)]
join = lambda kind: "".join(v for k, v in ev if k == kind)
assert join("think") == "é 日本" and join("text") == "ok"

# full request through the server path, every thinking level, with an attached picture
import base64, io
from PIL import Image
buf = io.BytesIO(); Image.new("RGB", (300, 200), "red").save(buf, "PNG")
pic = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
for level in ["low", "medium", "high", "extra high", "ultra"]:
    ev = list(chat({"messages": [{"role": "user", "content": "what is this?", "image": pic}], "level": level}))
    assert [k for k, _ in ev].count("image") == 0 and any(k == "text" for k, _ in ev), level
    if level == "ultra":
        st = [v for k, v in ev if k == "status"]
        assert st[-1].endswith("doing the final pass...") and len(st) == int(st[0].split()[3]) <= 10, st
try:
    list(chat({"messages": [{"role": "system", "content": "x"}]})); raise AssertionError("bad role accepted")
except ValueError:
    pass
# Opal Code over real HTTP: runs clicked commands, refuses requests from other websites
import json, os, threading, urllib.request, urllib.error
from http.server import ThreadingHTTPServer
from server import Handler
srv = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
def post(path, body, headers):
    req = urllib.request.Request("http://127.0.0.1:8000" + path, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    return json.load(urllib.request.urlopen(req))
try:
    post("/run", {"cmd": "echo hi", "cwd": os.getcwd()}, {}); raise AssertionError("request without X-Opal was run")
except urllib.error.HTTPError as e:
    assert e.code == 403
r = post("/run", {"cmd": "echo hi-from-opal", "cwd": os.getcwd()}, {"X-Opal": "1"})
assert r["code"] == 0 and "hi-from-opal" in r["output"], r
assert post("/run", {"cmd": "echo x", "cwd": "Z:/no/such/folder"}, {"X-Opal": "1"})["code"] == -1
assert b"Opal Code" in urllib.request.urlopen("http://127.0.0.1:8000/code").read()
srv.shutdown()
print("all checks passed")
