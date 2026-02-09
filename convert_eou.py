#!/usr/bin/env python3
"""Convert nvidia/parakeet_realtime_eou_120m-v1 .nemo checkpoint to safetensors.

Usage:
    .venv/bin/python3 convert_eou.py

Downloads the .nemo file from HuggingFace, extracts the PyTorch state dict,
remaps weight names to match our candle VarBuilder paths, and saves as safetensors.

Output: eou-model/ with model.safetensors, config.json, tokenizer.json
"""

import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

import torch
import yaml
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file


MODEL_ID = "nvidia/parakeet_realtime_eou_120m-v1"
OUTPUT_DIR = Path("eou-model")


def download_nemo():
    """Download the .nemo file from HuggingFace."""
    print("Downloading .nemo from HuggingFace...")
    path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="parakeet_realtime_eou_120m-v1.nemo",
    )
    print(f"Downloaded to: {path}")
    return path


def extract_nemo(nemo_path: str):
    """Extract only what we need from .nemo (tar format) without full extraction."""
    tmpdir = tempfile.mkdtemp(prefix="nemo_extract_", dir=".")
    print(f"Extracting .nemo to: {tmpdir}")
    with tarfile.open(nemo_path, "r") as tar:
        tar.extractall(tmpdir)
    return tmpdir


def load_state_dict(extract_dir: str):
    """Load PyTorch state dict from extracted .nemo directory."""
    ckpt_path = os.path.join(extract_dir, "model_weights.ckpt")
    print(f"Loading checkpoint: {ckpt_path}")
    return torch.load(ckpt_path, map_location="cpu", weights_only=True)


def load_config(extract_dir: str):
    """Load model config from extracted .nemo directory."""
    config_path = os.path.join(extract_dir, "model_config.yaml")
    print(f"Loading config: {config_path}")
    with open(config_path) as f:
        return yaml.safe_load(f)


def remap_key(k: str) -> str | None:
    """Remap a single NeMo key to our candle VarBuilder path.

    Actual NeMo key structure (from state dict inspection):
        encoder.pre_encode.conv.{0,2,3,5,6}.{weight|bias}
        encoder.pre_encode.out.{weight|bias}           (flat, NOT out.0)
        encoder.layers.{i}.{...}                       (already matches our naming!)
            feed_forward{1,2}.linear{1,2}.weight       (already correct)
            self_attn.linear_{q,k,v}.weight            (no bias, use_bias=false)
            self_attn.linear_out.weight
            self_attn.linear_pos.weight
            self_attn.pos_bias_{u,v}
            conv.{pointwise_conv1,depthwise_conv,pointwise_conv2}.weight
            conv.batch_norm.{weight|bias}
            norm_{feed_forward1,self_att,conv,feed_forward2,out}.{weight|bias}
        decoder.prediction.embed.weight                 [1027, 640]
        decoder.prediction.dec_rnn.lstm.{weight_ih_l0,...}
        joint.enc.{weight|bias}                         [640, 512]
        joint.pred.{weight|bias}                        [640, 640]
        joint.joint_net.2.{weight|bias}                 [1027, 640]
    """

    # === ENCODER: subsampling (pre_encode) ===
    if k.startswith("encoder.pre_encode.conv."):
        rest = k[len("encoder.pre_encode.conv."):]
        return f"encoder.subsampling.layers.{rest}"

    if k.startswith("encoder.pre_encode.out."):
        # encoder.pre_encode.out.weight -> encoder.subsampling.linear.weight
        rest = k[len("encoder.pre_encode.out."):]
        return f"encoder.subsampling.linear.{rest}"

    # === ENCODER: layers (names already match, just remap attention) ===
    if k.startswith("encoder.layers."):
        # Most keys pass through directly, but attention uses different names
        return remap_encoder_layer_key(k)

    # === DECODER: embedding ===
    if k.startswith("decoder.prediction.embed."):
        rest = k[len("decoder.prediction.embed."):]
        return f"decoder.embedding.{rest}"

    # === DECODER: LSTM ===
    if k.startswith("decoder.prediction.dec_rnn.lstm."):
        rest = k[len("decoder.prediction.dec_rnn.lstm."):]
        return f"decoder.lstm.{rest}"

    # === JOINT network ===
    if k.startswith("joint.enc."):
        rest = k[len("joint.enc."):]
        return f"decoder.joint_enc.{rest}"

    if k.startswith("joint.pred."):
        rest = k[len("joint.pred."):]
        return f"decoder.joint_pred.{rest}"

    if k.startswith("joint.joint_net.2."):
        rest = k[len("joint.joint_net.2."):]
        return f"decoder.joint_out.{rest}"

    return None


def remap_encoder_layer_key(k: str) -> str | None:
    """Remap encoder layer keys. Most match directly, attention needs renaming."""
    # Attention: linear_q -> q_proj, etc.
    k = k.replace(".self_attn.linear_q.", ".self_attn.q_proj.")
    k = k.replace(".self_attn.linear_k.", ".self_attn.k_proj.")
    k = k.replace(".self_attn.linear_v.", ".self_attn.v_proj.")
    k = k.replace(".self_attn.linear_out.", ".self_attn.o_proj.")
    k = k.replace(".self_attn.linear_pos.", ".self_attn.relative_k_proj.")
    k = k.replace(".self_attn.pos_bias_u", ".self_attn.bias_u")
    k = k.replace(".self_attn.pos_bias_v", ".self_attn.bias_v")
    # batch_norm -> norm
    k = k.replace(".conv.batch_norm.", ".conv.norm.")
    return k


def build_config(nemo_config: dict) -> dict:
    """Build our config.json from NeMo YAML config."""
    enc = nemo_config.get("encoder", {})
    dec = nemo_config.get("decoder", {})
    joint = nemo_config.get("joint", {})
    jointnet = joint.get("jointnet", {})

    config = {
        "vocab_size": joint.get("num_classes", 1026),
        "pad_token_id": joint.get("num_classes", 1026),  # blank = vocab_size (last index in embedding)
        "eou_token_id": 1024,
        "decoder_hidden_size": dec.get("prednet", {}).get("pred_hidden", 640),
        "joint_hidden_size": jointnet.get("joint_hidden", 640),
        "encoder_config": {
            "hidden_size": enc.get("d_model", 512),
            "num_hidden_layers": enc.get("n_layers", 17),
            "num_attention_heads": enc.get("n_heads", 8),
            "intermediate_size": enc.get("d_model", 512) * enc.get("ff_expansion_factor", 4),
            "conv_kernel_size": enc.get("conv_kernel_size", 9),
            "subsampling_factor": enc.get("subsampling_factor", 8),
            "subsampling_conv_channels": enc.get("subsampling_conv_channels", 256),
            "num_mel_bins": nemo_config.get("preprocessor", {}).get("features", 128),
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "max_position_embeddings": 5000,
            "att_context_size": enc.get("att_context_size", [70, 1]),
        },
    }
    return config


def build_tokenizer(nemo_config: dict, extract_dir: str) -> dict:
    """Build a tokenizer.json compatible with HuggingFace tokenizers from NeMo vocab.

    The NeMo model uses a SentencePiece tokenizer. We create a minimal
    tokenizer.json that the `tokenizers` Rust crate can load.
    """
    joint = nemo_config.get("joint", {})
    vocabulary = joint.get("vocabulary", [])

    # Add special tokens: <EOU> at 1024, <EOB> at 1025, <blank> at 1026
    # The vocabulary from NeMo joint config already has 1026 tokens (including EOU, EOB)
    # We also need a blank token at index 1026 to match embedding size 1027
    all_tokens = list(vocabulary) + ["<blank>"]

    vocab = {}
    for i, tok in enumerate(all_tokens):
        vocab[tok] = i

    # Build tokenizer.json in HuggingFace format
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 1024, "content": "<EOU>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1025, "content": "<EOB>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1026, "content": "<blank>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": {
            "type": "Metaspace",
            "replacement": "\u2581",
            "add_prefix_space": True,
        },
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": [[tok, 0.0] for tok in all_tokens],
        },
    }

    return tokenizer_json


def main():
    nemo_path = download_nemo()
    extract_dir = extract_nemo(nemo_path)

    # List contents
    print("\nExtracted contents:")
    for root, dirs, files in os.walk(extract_dir):
        for f in files:
            full = os.path.join(root, f)
            size_mb = os.path.getsize(full) / 1024 / 1024
            rel = os.path.relpath(full, extract_dir)
            print(f"  {rel} ({size_mb:.1f} MB)")

    nemo_config = load_config(extract_dir)
    state_dict = load_state_dict(extract_dir)

    # Remap weights
    remapped = {}
    skipped = []
    for nemo_key, tensor in state_dict.items():
        new_key = remap_key(nemo_key)
        if new_key is not None:
            remapped[new_key] = tensor
        else:
            skipped.append((nemo_key, list(tensor.shape)))

    # NeMo uses conv_norm_type=layer_norm, so the "batch_norm" weights are actually
    # LayerNorm weights. No running_mean/running_var needed.

    print(f"\nRemapped {len(remapped)}/{len(state_dict)} weights")
    if skipped:
        print(f"Skipped {len(skipped)} keys:")
        for k, s in skipped:
            print(f"  {k}: {s}")

    # Verify key counts
    encoder_keys = sum(1 for k in remapped if k.startswith("encoder."))
    decoder_keys = sum(1 for k in remapped if k.startswith("decoder."))
    print(f"Encoder keys: {encoder_keys}, Decoder keys: {decoder_keys}")

    # Build config
    config = build_config(nemo_config)
    print(f"\nConfig: {json.dumps(config, indent=2)}")

    # Build tokenizer
    tokenizer_json = build_tokenizer(nemo_config, extract_dir)

    # Create output directory
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Save safetensors
    st_path = OUTPUT_DIR / "model.safetensors"
    print(f"\nSaving safetensors to {st_path}...")
    save_file(remapped, str(st_path))
    size_mb = os.path.getsize(st_path) / 1024 / 1024
    print(f"Saved {size_mb:.1f} MB")

    # Save config
    config_path = OUTPUT_DIR / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Saved config to {config_path}")

    # Save tokenizer
    tok_path = OUTPUT_DIR / "tokenizer.json"
    with open(tok_path, "w") as f:
        json.dump(tokenizer_json, f, indent=2, ensure_ascii=False)
    print(f"Saved tokenizer to {tok_path}")

    # Verify
    print(f"\n=== Output files ===")
    for f in sorted(OUTPUT_DIR.iterdir()):
        size = os.path.getsize(f) / 1024 / 1024
        print(f"  {f.name}: {size:.2f} MB")

    # Print remapped keys for verification
    print(f"\n=== Remapped keys ===")
    for k in sorted(remapped.keys()):
        print(f"  {k}: {list(remapped[k].shape)}")

    # Cleanup
    shutil.rmtree(extract_dir)
    print("\nDone!")


if __name__ == "__main__":
    main()
