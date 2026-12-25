"""Unit & integration tests for LoomLlama PyTorch training, Triton fwd+bwd kernels, and `fast_inference` alignment."""
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

PYTORCH_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PYTORCH_ROOT not in sys.path:
  sys.path.insert(0, PYTORCH_ROOT)

import fast_inference  # noqa: E402
from loomformer import LoomFormerConfig, LoomFormerForCausalLM  # noqa: E402
from train_loom import (  # noqa: E402
    build_model_config_from_args,
    build_optimizer,
    parse_args,
    resolve_grad_accum,
    verify_inference_alignment,
)
from training.configs import (  # noqa: E402
    build_loomllama_160m_config,
    build_loomllama_medium_config,
    build_loomllama_xl_config,
    count_parameters,
)
from training.data import FINEWEB_MAGIC, FINEWEB_VERSION, FineWebShardLoader, HEADER_INT32  # noqa: E402
from training.engine import build_train_model  # noqa: E402
from training.triton_ops import _select_kernel_config  # noqa: E402


def _mean_kl(p: torch.Tensor, q: torch.Tensor) -> float:
  lp, lq = F.log_softmax(p.float(), dim=-1), F.log_softmax(q.float(), dim=-1)
  return float((lp.exp() * (lp - lq)).sum(dim=-1).mean().item())


class LoomTrainingTest(unittest.TestCase):

  def test_write_v_norm_config(self):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yml") as config_file:
      config_file.write("m_emb_norm: true\nm_ffn_norm: false\n")
      config_file.flush()
      cfg = build_model_config_from_args(parse_args(["--config", config_file.name, "--m-ffn-norm"]))
      self.assertTrue(cfg.m_emb_norm)
      self.assertTrue(cfg.m_ffn_norm)
      cfg = build_model_config_from_args(parse_args(["--config", config_file.name, "--no-m-emb-norm"]))
      self.assertFalse(cfg.m_emb_norm)
      self.assertFalse(cfg.m_ffn_norm)

  @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton training test.")
  def test_write_v_norm_triton_train_parity(self):
    torch.manual_seed(123)
    cfg = build_loomllama_160m_config(
        vocab_size=512, num_hidden_layers=2, hidden_size=256, num_attention_heads=4,
        intermediate_size=256, ffn_m_dim=128, last_ffn_x_dim=320,
        m_emb_norm=True, m_ffn_norm=True,
    )
    model = LoomFormerForCausalLM(cfg).cuda().train()
    train_model = build_train_model(model)
    ids = torch.randint(1, cfg.vocab_size, (2, 64), device="cuda")
    targets = torch.randint(1, cfg.vocab_size, ids.shape, device="cuda")
    parameters = (model.model.embed_write.W_e.weight, model.model.layers[0].ffn_m.down.weight)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
      logits_ref = model(ids, use_cache=False).logits
      logits_tri = train_model(ids)
      loss_ref = F.cross_entropy(logits_ref.flatten(0, 1), targets.flatten())
      loss_tri = F.cross_entropy(logits_tri.flatten(0, 1), targets.flatten())
    self.assertLess(abs(loss_ref.item() - loss_tri.item()), 2.5e-3)
    self.assertLess(_mean_kl(logits_ref, logits_tri), 1e-4)
    for ref, tri in zip(torch.autograd.grad(loss_ref, parameters), torch.autograd.grad(loss_tri, parameters)):
      self.assertGreater(ref.norm().item(), 0.0)
      self.assertTrue(torch.isfinite(tri).all())
      self.assertGreater(F.cosine_similarity(ref.flatten(), tri.flatten(), dim=0).item(), 0.99)
    with self.assertRaisesRegex(NotImplementedError, "WriteVNorm"):
      fast_inference.build(model)

  def test_jax_aligned_initialization_and_wd_mask(self):
    """Verify JAX-aligned gate/q_bar/clone_vo initialization and AdamW weight-decay grouping."""
    cfg = build_loomllama_160m_config(loom_enabled=True, vocab_size=512, num_hidden_layers=3)
    model = LoomFormerForCausalLM(cfg)
    mha0 = model.model.layers[0].loom_mha

    self.assertEqual(mha0.W_sg.weight.abs().max().item(), 0.0)
    self.assertAlmostEqual(mha0.W_sg.bias.mean().item(), 0.0, places=5)
    self.assertAlmostEqual(model.model.embed_write.W_wg.bias.mean().item(), math.log(0.1 / 0.9), places=5)
    self.assertAlmostEqual(mha0.W_wg.bias.mean().item(), math.log(0.1 / 0.9), places=5)
    self.assertAlmostEqual(model.model.layers[0].ffn_W_wg.bias.mean().item(), math.log(0.1 / 0.9), places=5)
    for arm in ("q", "k", "o", "v"):
      self.assertEqual(getattr(mha0, f"W_rg_{arm}").weight.abs().max().item(), 0.0)
      self.assertAlmostEqual(getattr(mha0, f"W_rg_{arm}").bias.mean().item(), math.log(0.05 / 0.95), places=5)
      self.assertEqual(getattr(mha0, f"W_rg_bar_{arm}").weight.abs().max().item(), 0.0)
      self.assertAlmostEqual(getattr(mha0, f"W_rg_bar_{arm}").bias.mean().item(), math.log(0.99 / 0.11), places=5)
    self.assertGreater(mha0.q_bar_v.std().item(), 0.1)
    self.assertEqual(mha0.q_bar_q.abs().max().item(), 0.0)
    self.assertTrue(torch.equal(mha0.W_r2_v.weight, mha0.W_r2_o.weight))

    opt = build_optimizer(model, lr=1e-3, weight_decay=0.1)
    no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
    decay_ids = {id(p) for p in opt.param_groups[0]["params"]}
    self.assertIn(id(mha0.c_qk), no_decay_ids)
    self.assertIn(id(mha0.c_vo), no_decay_ids)
    self.assertIn(id(mha0.W_sg.bias), no_decay_ids)
    self.assertIn(id(model.model.layers[0].ln_1.weight), no_decay_ids)
    self.assertIn(id(mha0.q_bar_v), decay_ids)
    self.assertIn(id(mha0.W_o.weight), decay_ids)

  def test_triton_train_grad_parity_and_inference_alignment(self):
    """Verify full LoomLlama & Llama fwd+bwd parity (Triton vs PyTorch ref) and `fast_inference` alignment."""
    if not torch.cuda.is_available():
      self.skipTest("CUDA required for Triton training test.")

    for loom_on in (True, False):
      cfg = build_loomllama_160m_config(loom_enabled=loom_on, vocab_size=1024, num_hidden_layers=4)
      torch.manual_seed(123 + int(loom_on))
      model = LoomFormerForCausalLM(cfg).cuda()
      with torch.no_grad():
        for name, p in model.named_parameters():
          if any(tag in name for tag in ("W_rg", "W_sg", "q_bar")):
            p.add_(0.05 * torch.randn_like(p))

      ids = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")
      targets = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")

      # Reference forward + backward (pure PyTorch HF model)
      model.zero_grad()
      with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_ref = model(ids, use_cache=False).logits
        loss_ref = F.cross_entropy(logits_ref.flatten(0, 1), targets.flatten())
      loss_ref.backward()
      grads_ref = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

      # Triton accelerated forward + backward (`build_train_model` sharing live parameters)
      train_model = build_train_model(model)
      model.zero_grad()
      with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_tri = train_model(ids)
        loss_tri = F.cross_entropy(logits_tri.flatten(0, 1), targets.flatten())
      loss_tri.backward()
      grads_tri = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

      self.assertLess(abs(loss_ref.item() - loss_tri.item()), 2.5e-3)
      self.assertLess(_mean_kl(logits_ref, logits_tri), 1e-4)
      self.assertEqual(set(grads_ref.keys()), set(grads_tri.keys()))
      for k in grads_ref:
        a, b = grads_tri[k].float().flatten(), grads_ref[k].float().flatten()
        self.assertTrue(torch.isfinite(a).all(), f"Non-finite grad in {k}")
        if b.norm().item() > 1e-5 and b.numel() > 1:
          cos = F.cosine_similarity(a[None], b[None]).item()
          self.assertGreater(cos, 0.99, f"Low grad cosine {cos:.5f} in {k} (loom={loom_on})")

      # Verify alignment with `fast_inference.build(...)`
      align = verify_inference_alignment(model, seq_len=128, prefill_len=96, batch_size=2)
      if loom_on:
        self.assertEqual(align["fast_kernels_active"], 1.0, "Expected fast_inference Triton kernels active")
      self.assertLess(align["kl_train_vs_fast_full"], 5e-4, f"Alignment KL too high (loom={loom_on}): {align}")
      self.assertLess(align["kl_hf_ref_vs_fast_full"], 5e-4, f"HF ref vs fast KL too high (loom={loom_on}): {align}")

  def test_fineweb_shard_loader(self):
    """Verify binary shard header validation and DDP rank slicing in `FineWebShardLoader`."""
    with tempfile.TemporaryDirectory() as tmp:
      shard_path = os.path.join(tmp, "fineweb_train_000001.bin")
      num_toks = 4096
      header = np.zeros(HEADER_INT32, dtype=np.int32)
      header[0] = FINEWEB_MAGIC
      header[1] = FINEWEB_VERSION
      header[2] = num_toks
      toks = np.arange(num_toks, dtype=np.uint16)
      with open(shard_path, "wb") as f:
        f.write(header.tobytes())
        f.write(toks.tobytes())

      l0 = FineWebShardLoader([shard_path], micro_batch_size=2, seq_len=64, rank=0, world_size=2, device="cpu")
      l1 = FineWebShardLoader([shard_path], micro_batch_size=2, seq_len=64, rank=1, world_size=2, device="cpu")
      x0, y0 = l0.next_batch()
      x1, y1 = l1.next_batch()
      self.assertEqual(tuple(x0.shape), (2, 64))
      self.assertTrue(torch.equal(y0[:, :-1], x0[:, 1:]))
      # Rank 0 covers [0..127], Rank 1 covers [128..255]
      self.assertEqual(int(x0[0, 0]), 0)
      self.assertEqual(int(x1[0, 0]), 128)
      # Next step advances by world_size * B * T = 256
      x0_next, _ = l0.next_batch()
      self.assertEqual(int(x0_next[0, 0]), 256)

  def test_training_steps_decrease_loss_and_align_after_updates(self):
    """Run 10 real AdamW steps on synthetic data for both LoomLlama and Llama and verify loss drops & inference aligns."""
    if not torch.cuda.is_available():
      self.skipTest("CUDA required for training smoke test.")

    for loom_on in (True, False):
      cfg = build_loomllama_160m_config(loom_enabled=loom_on, vocab_size=512, num_hidden_layers=3)
      torch.manual_seed(7)
      model = LoomFormerForCausalLM(cfg).cuda()
      train_model = build_train_model(model)
      opt = build_optimizer(model, lr=1e-3, weight_decay=0.1)

      x = torch.randint(1, cfg.vocab_size, (4, 128), device="cuda")
      y = torch.roll(x, -1, dims=1)
      losses = []
      for _ in range(10):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
          logits = train_model(x)
          loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

      self.assertLess(losses[-1], losses[0], f"Loss failed to decrease (loom={loom_on}): {losses}")
      align = verify_inference_alignment(model, seq_len=128, prefill_len=96, batch_size=2)
      self.assertLess(align["kl_train_vs_fast_full"], 5e-4, f"Post-train alignment failed (loom={loom_on}): {align}")

      # Verify HF save_pretrained -> from_pretrained preserves exact trained weights (no re-init in transformers 5.x)
      with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        reloaded = LoomFormerForCausalLM.from_pretrained(tmp).cuda().eval()
        for name, p in model.named_parameters():
          self.assertTrue(
              torch.equal(p.data, reloaded.get_parameter(name).data),
              f"from_pretrained altered parameter {name} (loom={loom_on})",
          )
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
          l_orig = F.cross_entropy(train_model.eval()(x).flatten(0, 1), y.flatten()).item()
          l_load = F.cross_entropy(build_train_model(reloaded).eval()(x).flatten(0, 1), y.flatten()).item()
        self.assertAlmostEqual(l_orig, l_load, places=5, msg=f"from_pretrained loss mismatch (loom={loom_on})")

  def test_torch_compile_triton_zero_breaks_and_parity(self):
    """Verify `torch.compile` traces `FastTrainModel` with 0 graph breaks and matches eager grads."""
    if not torch.cuda.is_available():
      self.skipTest("CUDA required for torch.compile test.")

    for loom_on in (True, False):
      torch._dynamo.reset()
      cfg = build_loomllama_160m_config(loom_enabled=loom_on, vocab_size=512, num_hidden_layers=3)
      torch.manual_seed(99 + int(loom_on))
      model = LoomFormerForCausalLM(cfg).cuda().train()
      train_model = build_train_model(model).train()
      ids = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")
      targets = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")

      def _step(x, y):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
          logits = train_model(x)
          return F.cross_entropy(logits.flatten(0, 1), y.flatten())

      exp = torch._dynamo.explain(_step)(ids, targets)
      self.assertEqual(exp.graph_break_count, 0, f"Unexpected Dynamo graph breaks (loom={loom_on}): {exp.break_reasons}")

      model.zero_grad(set_to_none=True)
      loss_eager = _step(ids, targets)
      loss_eager.backward()
      g_eager = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}

      compiled_model = torch.compile(train_model)
      compiled_ce = torch.compile(lambda lg, tg: F.cross_entropy(lg.flatten(0, 1), tg.flatten()))
      model.zero_grad(set_to_none=True)
      with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_c = compiled_model(ids)
        loss_comp = compiled_ce(logits_c, targets)
      loss_comp.backward()
      g_comp = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}

      self.assertLess(abs(loss_eager.item() - loss_comp.item()), 2.5e-3)
      self.assertEqual(set(g_eager.keys()), set(g_comp.keys()))
      for k in g_eager:
        a, b = g_comp[k].flatten(), g_eager[k].flatten()
        self.assertTrue(torch.isfinite(a).all(), f"Non-finite compiled grad in {k}")
        if b.norm().item() > 1e-5 and b.numel() > 1:
          cos = F.cosine_similarity(a[None], b[None]).item()
          self.assertGreater(cos, 0.99, f"Low compiled grad cosine {cos:.5f} in {k} (loom={loom_on})")

  def test_160m_head_dim_64_triton_compile_and_inference(self):
    """Verify 162M config (head_dim=64, d_k=24, rope_dim=16) param match, Triton fwd/bwd, compile & fast_inference."""
    cfg_loom = build_loomllama_160m_config(loom_enabled=True)
    cfg_llama = build_loomllama_160m_config(loom_enabled=False)
    with torch.device("meta"):
      c_loom = count_parameters(LoomFormerForCausalLM(cfg_loom))["total"]
      c_llama = count_parameters(LoomFormerForCausalLM(cfg_llama))["total"]
    self.assertEqual(c_llama, 162_220_800)
    self.assertEqual(c_loom, 162_223_020)
    self.assertLess(abs(c_loom - c_llama) / c_llama, 1e-4)

    if not torch.cuda.is_available():
      self.skipTest("CUDA required for head_dim=64 Triton test.")

    torch._dynamo.reset()
    cfg = build_loomllama_160m_config(loom_enabled=True, vocab_size=512, num_hidden_layers=3)
    torch.manual_seed(2026)
    model = LoomFormerForCausalLM(cfg).cuda().train()
    train_model = build_train_model(model).train()
    with torch.no_grad():
      for name, p in model.named_parameters():
        if any(tag in name for tag in ("W_rg", "W_sg", "q_bar")):
          p.add_(0.05 * torch.randn_like(p))

    ids = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")
    targets = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")

    # 1. Pure PyTorch reference fwd + bwd
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
      logits_ref = model(ids, use_cache=False).logits
      loss_ref = F.cross_entropy(logits_ref.flatten(0, 1), targets.flatten())
    loss_ref.backward()
    grads_ref = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}

    # 2. Triton head_dim=64 fwd + bwd
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
      logits_tri = train_model(ids)
      loss_tri = F.cross_entropy(logits_tri.flatten(0, 1), targets.flatten())
    loss_tri.backward()
    grads_tri = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}

    self.assertLess(abs(loss_ref.item() - loss_tri.item()), 2.5e-3)
    self.assertLess(_mean_kl(logits_ref, logits_tri), 1e-4)
    self.assertEqual(set(grads_ref.keys()), set(grads_tri.keys()))
    for k in grads_ref:
      a, b = grads_tri[k].flatten(), grads_ref[k].flatten()
      self.assertTrue(torch.isfinite(a).all(), f"Non-finite grad in {k}")
      if b.norm().item() > 1e-5 and b.numel() > 1:
        cos = F.cosine_similarity(a[None], b[None]).item()
        self.assertGreater(cos, 0.99, f"Low grad cosine {cos:.5f} in {k}")

    # 3. torch.compile 0 graph breaks + parity
    def _step(x, y):
      with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return F.cross_entropy(train_model(x).flatten(0, 1), y.flatten())

    exp = torch._dynamo.explain(_step)(ids, targets)
    self.assertEqual(exp.graph_break_count, 0, f"Unexpected Dynamo breaks: {exp.break_reasons}")

    compiled_model = torch.compile(train_model)
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
      loss_comp = F.cross_entropy(compiled_model(ids).flatten(0, 1), targets.flatten())
    loss_comp.backward()
    self.assertLess(abs(loss_tri.item() - loss_comp.item()), 2.5e-3)

    # 4. fast_inference Triton prefill + decode alignment (`fast_kernels_active == 1.0`)
    align = verify_inference_alignment(model, seq_len=128, prefill_len=96, batch_size=2)
    self.assertEqual(align["fast_kernels_active"], 1.0, "Expected fast_inference Triton kernels active for head_dim=64")
    self.assertLess(align["kl_train_vs_fast_full"], 5e-4, f"Alignment KL too high: {align}")
    self.assertLess(align["kl_hf_ref_vs_fast_full"], 5e-4, f"HF ref vs fast KL too high: {align}")

  def test_medium_head_dim_75_triton_compile_and_inference(self):
    """Verify paper Medium (~432M, odd head_dim=75) param match, Triton fwd/bwd, compile & fast_inference."""
    with torch.device("meta"):
      c_loom = count_parameters(LoomFormerForCausalLM(build_loomllama_medium_config(loom_enabled=True)))["total"]
      c_llama = count_parameters(LoomFormerForCausalLM(build_loomllama_medium_config(loom_enabled=False)))["total"]
    self.assertEqual(c_llama, 432_121_200)
    self.assertEqual(c_loom, 432_112_228)
    self.assertLess(abs(c_loom - c_llama) / c_llama, 1e-4)

    if not torch.cuda.is_available():
      self.skipTest("CUDA required for head_dim=75 Triton test.")

    for loom_on in (True, False):
      torch._dynamo.reset()
      cfg = build_loomllama_medium_config(loom_enabled=loom_on, vocab_size=512, num_hidden_layers=2)
      torch.manual_seed(75 + int(loom_on))
      model = LoomFormerForCausalLM(cfg).cuda().train()
      train_model = build_train_model(model).train()
      ids = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")
      targets = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")

      compiled = torch.compile(train_model)
      model.zero_grad(set_to_none=True)
      with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = F.cross_entropy(compiled(ids).flatten(0, 1), targets.flatten())
      loss.backward()
      for k, p in model.named_parameters():
        if p.grad is not None:
          self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite compiled grad in {k} (loom={loom_on})")

      align = verify_inference_alignment(model, seq_len=128, prefill_len=96, batch_size=2)
      if loom_on:
        self.assertEqual(align["fast_kernels_active"], 1.0)
      self.assertLess(align["kl_train_vs_fast_full"], 5e-4, f"Medium alignment KL too high (loom={loom_on}): {align}")

  def test_grad_checkpoint_compile_parity(self):
    """Verify `grad_checkpoint=True` matches `grad_checkpoint=False` grads with 0 Dynamo breaks."""
    if not torch.cuda.is_available():
      self.skipTest("CUDA required for grad_checkpoint test.")

    for loom_on in (True, False):
      torch._dynamo.reset()
      cfg = build_loomllama_160m_config(loom_enabled=loom_on, vocab_size=512, num_hidden_layers=3)
      torch.manual_seed(321 + int(loom_on))
      model = LoomFormerForCausalLM(cfg).cuda().train()
      ids = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")
      targets = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")

      tm_no_ckpt = build_train_model(model, grad_checkpoint=False).train()
      model.zero_grad(set_to_none=True)
      with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss_ref = F.cross_entropy(tm_no_ckpt(ids).flatten(0, 1), targets.flatten())
      loss_ref.backward()
      g_ref = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}

      tm_ckpt = build_train_model(model, grad_checkpoint=True).train()
      def _step(x, y):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
          return F.cross_entropy(tm_ckpt(x).flatten(0, 1), y.flatten())

      exp = torch._dynamo.explain(_step)(ids, targets)
      self.assertEqual(exp.graph_break_count, 0, f"Unexpected Dynamo breaks with grad_ckpt (loom={loom_on}): {exp.break_reasons}")

      compiled = torch.compile(tm_ckpt)
      model.zero_grad(set_to_none=True)
      with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss_ckpt = F.cross_entropy(compiled(ids).flatten(0, 1), targets.flatten())
      loss_ckpt.backward()
      g_ckpt = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}

      self.assertLess(abs(loss_ref.item() - loss_ckpt.item()), 2.5e-3)
      for k in g_ref:
        a, b = g_ckpt[k].flatten(), g_ref[k].flatten()
        self.assertTrue(torch.isfinite(a).all(), f"Non-finite grad in {k}")
        if b.norm().item() > 1e-5 and b.numel() > 1:
          cos = F.cosine_similarity(a[None], b[None]).item()
          self.assertGreater(cos, 0.995, f"Low grad_ckpt cosine {cos:.5f} in {k} (loom={loom_on})")

  def test_adaptive_kernel_config_selection(self):
    """Verify shape-adaptive Triton dispatch covers 160M through paper 2.8B geometries."""
    c_160m = _select_kernel_config(12, 64, 24)
    self.assertFalse(c_160m.use_fb_read)
    self.assertEqual((c_160m.read_fwd_warps, c_160m.write_fwd_warps, c_160m.write_bwd_warps), (2, 1, 1))

    c_large = _select_kernel_config(16, 96, 32)
    self.assertFalse(c_large.use_fb_read)
    self.assertEqual((c_large.read_fwd_warps, c_large.write_fwd_warps, c_large.write_bwd_warps), (2, 1, 1))

    c_xl = _select_kernel_config(20, 96, 40)
    self.assertTrue(c_xl.use_fb_read)
    self.assertEqual((c_xl.v0, c_xl.v1, c_xl.m_elems), (32, 16, 4608))
    self.assertEqual(
        (c_xl.read_fwd_warps, c_xl.read_fwd_fb_warps, c_xl.m_prep_warps,
         c_xl.read_bwd_fb_warps, c_xl.mshift_bwd_warps, c_xl.write_fwd_warps, c_xl.write_bwd_warps),
        (1, 1, 1, 4, 2, 2, 2),
    )

    # Paper LoomPythia-2.8B geometry: N=32, K=80, V=64 (V0=64, V1=0, m_elems=5120)
    c_2p8b = _select_kernel_config(32, 80, 64)
    self.assertTrue(c_2p8b.use_fb_read)
    self.assertEqual((c_2p8b.v0, c_2p8b.v1, c_2p8b.m_elems), (64, 0, 5120))
    self.assertEqual(
        (c_2p8b.read_fwd_warps, c_2p8b.read_fwd_fb_warps, c_2p8b.m_prep_warps,
         c_2p8b.read_bwd_fb_warps, c_2p8b.mshift_bwd_warps, c_2p8b.write_fwd_warps, c_2p8b.write_bwd_warps),
        (2, 1, 2, 2, 4, 2, 2),
    )

  def test_2p8b_geometry_triton_compile_ckpt_and_inference(self):
    """Verify paper 2.8B head/slot geometry (D=2560, N=32, K=80, V=64, D_r=640, r=20) fwd/bwd, ckpt+compile & fast_inference."""
    if not torch.cuda.is_available():
      self.skipTest("CUDA required for 2.8B geometry Triton test.")

    torch._dynamo.reset()
    cfg = build_loomllama_xl_config(
        loom_enabled=True,
        vocab_size=512,
        num_hidden_layers=2,
        hidden_size=2560,
        num_attention_heads=32,
        head_dim=80,
        d_k=64,
        d_r=640,
        rope_dim=20,
        intermediate_size=2048,
        ffn_m_dim=1024,
        last_ffn_x_dim=2560,
        embed_write_divisor=0.0020825863,
    )
    torch.manual_seed(2800)
    model = LoomFormerForCausalLM(cfg).cuda().train()
    with torch.no_grad():
      for name, p in model.named_parameters():
        if any(tag in name for tag in ("W_rg", "W_sg", "q_bar")):
          p.add_(0.05 * torch.randn_like(p))

    ids = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")
    targets = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")

    # 1. Pure PyTorch BF16 reference fwd + bwd
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
      logits_ref = model(ids, use_cache=False).logits
      loss_ref = F.cross_entropy(logits_ref.flatten(0, 1), targets.flatten())
    loss_ref.backward()
    grads_ref = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}

    # 2. Triton precomputed-FB cached path (`grad_checkpoint=False`)
    tm_cached = build_train_model(model, grad_checkpoint=False).train()
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
      logits_tri = tm_cached(ids)
      loss_tri = F.cross_entropy(logits_tri.flatten(0, 1), targets.flatten())
    loss_tri.backward()
    grads_tri = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}

    self.assertLess(abs(loss_ref.item() - loss_tri.item()), 2.5e-3)
    self.assertLess(_mean_kl(logits_ref, logits_tri), 1e-4)
    self.assertEqual(set(grads_ref.keys()), set(grads_tri.keys()))
    for k in grads_ref:
      a, b = grads_tri[k].flatten(), grads_ref[k].flatten()
      self.assertTrue(torch.isfinite(a).all(), f"Non-finite 2.8B grad in {k}")
      if b.norm().item() > 1e-5 and b.numel() > 1:
        cos = F.cosine_similarity(a[None], b[None]).item()
        self.assertGreater(cos, 0.99, f"Low 2.8B grad cosine {cos:.5f} in {k}")

    # 3. `grad_checkpoint=True` (FB recompute path) + `torch.compile` 0 graph breaks + grad parity
    tm_ckpt = build_train_model(model, grad_checkpoint=True).train()
    def _step(x, y):
      with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return F.cross_entropy(tm_ckpt(x).flatten(0, 1), y.flatten())

    exp = torch._dynamo.explain(_step)(ids, targets)
    self.assertEqual(exp.graph_break_count, 0, f"Unexpected 2.8B Dynamo breaks: {exp.break_reasons}")

    compiled = torch.compile(tm_ckpt)
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
      loss_comp = F.cross_entropy(compiled(ids).flatten(0, 1), targets.flatten())
    loss_comp.backward()
    self.assertLess(abs(loss_ref.item() - loss_comp.item()), 2.5e-3)
    for k in grads_ref:
      a, b = dict(model.named_parameters())[k].grad.detach().float().flatten(), grads_ref[k].flatten()
      self.assertTrue(torch.isfinite(a).all(), f"Non-finite 2.8B compiled grad in {k}")
      if b.norm().item() > 1e-5 and b.numel() > 1:
        cos = F.cosine_similarity(a[None], b[None]).item()
        self.assertGreater(cos, 0.99, f"Low 2.8B compiled grad cosine {cos:.5f} in {k}")

    # 4. fast_inference Triton prefill + decode alignment
    align = verify_inference_alignment(model, seq_len=128, prefill_len=96, batch_size=2)
    self.assertEqual(align["fast_kernels_active"], 1.0, "Expected fast_inference Triton kernels active for 2.8B geometry")
    self.assertLess(align["kl_train_vs_fast_full"], 5e-4, f"2.8B alignment KL too high: {align}")
    self.assertLess(align["kl_hf_ref_vs_fast_full"], 5e-4, f"2.8B HF ref vs fast KL too high: {align}")

  def test_yaml_configs_and_cli_override_precedence(self):
    """Verify all standalone `pytorch/configs/loomformer_*.yml` configs load, match params, and respect CLI overrides."""
    expected = [
        ("loomformer_160m.yml",   162_223_020,   162_220_800),
        ("loomformer_medium.yml", 432_112_228,   432_121_200),
        ("loomformer_large.yml",  777_849_500,   777_850_368),
        ("loomformer_xl.yml",   1_432_396_996, 1_432_398_720),
        ("loomformer_2p8b.yml", 2_773_824_032, 2_773_649_920),
    ]
    cfg_dir = os.path.join(PYTORCH_ROOT, "configs")
    for fname, loom_params, llama_params in expected:
      yml_path = os.path.join(cfg_dir, fname)
      self.assertTrue(os.path.isfile(yml_path), f"Missing config YAML: {yml_path}")

      args_loom = parse_args(["--config", yml_path])
      self.assertTrue(args_loom.loom_enabled)
      self.assertTrue(args_loom.compile)
      self.assertTrue(args_loom.grad_checkpoint)
      self.assertGreater(args_loom.head_dim, 0)
      self.assertEqual(args_loom.hidden_size, args_loom.num_heads * args_loom.head_dim)
      self.assertGreater(args_loom.grad_accum, 0)
      self.assertEqual(resolve_grad_accum(args_loom.batch_size, args_loom.micro_batch_size, 8, args_loom.grad_accum), args_loom.grad_accum)
      with self.assertRaises(ValueError):
        resolve_grad_accum(args_loom.batch_size, args_loom.micro_batch_size, 4, args_loom.grad_accum)
      self.assertEqual(resolve_grad_accum(args_loom.batch_size, args_loom.micro_batch_size, 4, 0), args_loom.grad_accum * 2)
      cfg_loom = build_model_config_from_args(args_loom)
      with torch.device("meta"):
        c_loom = count_parameters(LoomFormerForCausalLM(cfg_loom))["total"]
      self.assertEqual(c_loom, loom_params, f"Param mismatch in {fname} (Loom)")

      # `--no-loom` must automatically switch to the parameter-matched Llama baseline FFN width
      args_llama = parse_args(["--config", yml_path, "--no-loom"])
      self.assertFalse(args_llama.loom_enabled)
      cfg_llama = build_model_config_from_args(args_llama)
      with torch.device("meta"):
        c_llama = count_parameters(LoomFormerForCausalLM(cfg_llama))["total"]
      self.assertEqual(c_llama, llama_params, f"Param mismatch in {fname} (--no-loom)")

    # Verify explicit CLI flags override YAML defaults (including boolean toggles and model overrides)
    yml_2p8b = os.path.join(cfg_dir, "loomformer_2p8b.yml")
    args_ov = parse_args([
        "--config", yml_2p8b, "--steps", "10", "--no-compile", "--no-grad-checkpoint", "--rope-overwrite",
    ])
    self.assertEqual(args_ov.steps, 10)
    self.assertFalse(args_ov.compile)
    self.assertFalse(args_ov.grad_checkpoint)
    self.assertTrue(args_ov.rope_overwrite)
    cfg_ov = build_model_config_from_args(args_ov)
    self.assertTrue(cfg_ov.rope_overwrite)
    self.assertEqual(cfg_ov.qk_dim, cfg_ov.head_dim)

    # Verify inconsistent `hidden_size != num_heads * head_dim` raises ValueError
    with self.assertRaises(ValueError):
      build_model_config_from_args(parse_args(["--config", yml_2p8b, "--num-heads", "16"]))
    with self.assertRaises(ValueError):
      build_model_config_from_args(parse_args(["--config", yml_2p8b, "--head-dim", "64"]))
    with self.assertRaises(ValueError):
      build_model_config_from_args(parse_args(["--config", yml_2p8b, "--rope-dim", "17"]))
    # Consistent simultaneous override succeeds
    cfg_ok = build_model_config_from_args(parse_args(["--config", yml_2p8b, "--num-heads", "16", "--head-dim", "160"]))
    self.assertEqual((cfg_ok.hidden_size, cfg_ok.num_attention_heads, cfg_ok.head_dim), (2560, 16, 160))

    # Verify `--rope-overwrite` keeps Q/K width = head_dim without changing parameter count
    args_ro = parse_args(["--config", os.path.join(cfg_dir, "loomformer_large.yml"), "--rope-overwrite"])
    self.assertTrue(args_ro.rope_overwrite)
    cfg_ro = build_model_config_from_args(args_ro)
    self.assertTrue(cfg_ro.rope_overwrite)
    self.assertEqual(cfg_ro.qk_dim, cfg_ro.head_dim)
    with torch.device("meta"):
      self.assertEqual(count_parameters(LoomFormerForCausalLM(cfg_ro))["total"], 777_849_500)

  def test_rope_overwrite_triton_compile_and_inference(self):
    """Verify `--rope-overwrite` (RoPE overwrites tail r dims of Q/K, V stays full head_dim) parity across inline & FB paths."""
    if not torch.cuda.is_available():
      self.skipTest("CUDA required for rope_overwrite Triton test.")

    from training.configs import build_preset_config
    from training.triton_ops import _fa_head_dim

    for preset, expected_qw in (("160m", 64), ("medium", 96), ("large", 96), ("xl", 96), ("2.8b", 96)):
      torch._dynamo.reset()
      cfg = build_preset_config(
          preset, loom_enabled=True, vocab_size=512, num_hidden_layers=2,
          intermediate_size=1024, ffn_m_dim=512, last_ffn_x_dim=1280, rope_overwrite=True,
      )
      self.assertEqual(cfg.qk_dim, cfg.head_dim)
      self.assertEqual(_fa_head_dim(cfg.head_dim, cfg.rope_dim, rope_overwrite=True), expected_qw)

      torch.manual_seed(123)
      model = LoomFormerForCausalLM(cfg).cuda().train()
      with torch.no_grad():
        for name, p in model.named_parameters():
          if any(tag in name for tag in ("W_rg", "W_sg", "q_bar")):
            p.add_(0.05 * torch.randn_like(p))
      ids = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")
      targets = torch.randint(1, cfg.vocab_size, (2, 128), device="cuda")

      model.zero_grad(set_to_none=True)
      with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_ref = model(ids, use_cache=False).logits
        loss_ref = F.cross_entropy(logits_ref.flatten(0, 1), targets.flatten())
      loss_ref.backward()
      grads_ref = {k: p.grad.detach().clone().float() for k, p in model.named_parameters() if p.grad is not None}

      tm = build_train_model(model, grad_checkpoint=True).train()
      def _step(x, y):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
          return F.cross_entropy(tm(x).flatten(0, 1), y.flatten())
      exp = torch._dynamo.explain(_step)(ids, targets)
      self.assertEqual(exp.graph_break_count, 0, f"Unexpected Dynamo breaks in {preset} rope_overwrite: {exp.break_reasons}")

      compiled = torch.compile(tm)
      model.zero_grad(set_to_none=True)
      with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits_tri = compiled(ids)
        loss_tri = F.cross_entropy(logits_tri.flatten(0, 1), targets.flatten())
      loss_tri.backward()
      self.assertLess(abs(loss_ref.item() - loss_tri.item()), 2.5e-3)
      self.assertLess(_mean_kl(logits_ref, logits_tri), 1e-4)
      for k, gr in grads_ref.items():
        gt = dict(model.named_parameters())[k].grad.detach().float()
        self.assertTrue(torch.isfinite(gt).all(), f"Non-finite rope_overwrite grad in {preset}/{k}")
        if gr.norm().item() > 1e-5 and gr.numel() > 1:
          cos = F.cosine_similarity(gt.flatten()[None], gr.flatten()[None]).item()
          self.assertGreater(cos, 0.99, f"Low rope_overwrite grad cosine {cos:.5f} in {preset}/{k}")

      align = verify_inference_alignment(model, seq_len=128, prefill_len=96, batch_size=2)
      self.assertEqual(align["fast_kernels_active"], 1.0, f"Expected fast_inference Triton kernels active in {preset}")
      self.assertLess(align["kl_train_vs_fast_full"], 5e-4, f"{preset} rope_overwrite alignment KL too high: {align}")


if __name__ == "__main__":
  unittest.main()
