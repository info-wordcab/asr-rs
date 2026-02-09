#!/usr/bin/env python3
"""Convert nvidia/nemotron-speech-streaming-en-0.6b .nemo checkpoint to safetensors.

Usage:
    .venv/bin/python3 convert_nemotron.py

Downloads the .nemo file from HuggingFace, extracts the PyTorch state dict,
remaps weight names to match our candle VarBuilder paths, and saves as safetensors.

Output: nemotron-model/ with model.safetensors, config.json, tokenizer.json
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


MODEL_ID = "nvidia/nemotron-speech-streaming-en-0.6b"
OUTPUT_DIR = Path("nemotron-model")


def download_nemo():
    """Download the .nemo file from HuggingFace."""
    print("Downloading .nemo from HuggingFace...")
    path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="nemotron-speech-streaming-en-0.6b.nemo",
    )
    print(f"Downloaded to: {path}")
    return path


def extract_nemo(nemo_path: str):
    """Extract .nemo (tar format)."""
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

    NeMo Nemotron key structure (same as EOU with minor differences):
        encoder.pre_encode.conv.{0,2,3,5,6}.{weight|bias}
        encoder.pre_encode.out.{weight|bias}
        encoder.layers.{i}.{...}
        decoder.prediction.embed.weight
        decoder.prediction.dec_rnn.lstm.{weight_ih_l0,...}
        joint.enc.{weight|bias}
        joint.pred.{weight|bias}
        joint.joint_net.2.{weight|bias}
    """

    # === ENCODER: subsampling (pre_encode) ===
    if k.startswith("encoder.pre_encode.conv."):
        rest = k[len("encoder.pre_encode.conv."):]
        return f"encoder.subsampling.layers.{rest}"

    if k.startswith("encoder.pre_encode.out."):
        rest = k[len("encoder.pre_encode.out."):]
        return f"encoder.subsampling.linear.{rest}"

    # === ENCODER: layers ===
    if k.startswith("encoder.layers."):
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
    """Remap encoder layer keys. Attention needs renaming."""
    k = k.replace(".self_attn.linear_q.", ".self_attn.q_proj.")
    k = k.replace(".self_attn.linear_k.", ".self_attn.k_proj.")
    k = k.replace(".self_attn.linear_v.", ".self_attn.v_proj.")
    k = k.replace(".self_attn.linear_out.", ".self_attn.o_proj.")
    k = k.replace(".self_attn.linear_pos.", ".self_attn.relative_k_proj.")
    k = k.replace(".self_attn.pos_bias_u", ".self_attn.bias_u")
    k = k.replace(".self_attn.pos_bias_v", ".self_attn.bias_v")
    # batch_norm -> norm (NeMo uses conv_norm_type=layer_norm)
    k = k.replace(".conv.batch_norm.", ".conv.norm.")
    return k


def build_config(nemo_config: dict) -> dict:
    """Build our config.json from NeMo YAML config."""
    enc = nemo_config.get("encoder", {})
    dec = nemo_config.get("decoder", {})
    joint = nemo_config.get("joint", {})
    jointnet = joint.get("jointnet", {})
    preprocessor = nemo_config.get("preprocessor", {})

    config = {
        "vocab_size": joint.get("num_classes", 1025),
        "pad_token_id": joint.get("num_classes", 1025),
        "streaming": True,
        "eou_token_id": None,
        "decoder_hidden_size": dec.get("prednet", {}).get("pred_hidden", 640),
        "joint_hidden_size": jointnet.get("joint_hidden", 640),
        "decoder_rnn_layers": dec.get("prednet", {}).get("pred_rnn_layers", 1),
        "encoder_config": {
            "hidden_size": enc.get("d_model", 1024),
            "num_hidden_layers": enc.get("n_layers", 24),
            "num_attention_heads": enc.get("n_heads", 8),
            "intermediate_size": enc.get("d_model", 1024) * enc.get("ff_expansion_factor", 4),
            "conv_kernel_size": enc.get("conv_kernel_size", 9),
            "subsampling_factor": enc.get("subsampling_factor", 8),
            "subsampling_conv_channels": enc.get("subsampling_conv_channels", 256),
            "num_mel_bins": preprocessor.get("features", 128),
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "max_position_embeddings": 5000,
            "att_context_size": enc.get("att_context_size", [[70, 1]])[0],
            "att_context_size_groups": enc.get("att_context_size", [[70, 1]]),
        },
    }
    return config


def build_tokenizer(nemo_config: dict) -> dict:
    """Build tokenizer.json from NeMo vocabulary."""
    joint = nemo_config.get("joint", {})
    vocabulary = joint.get("vocabulary", [])

    # The vocabulary list + blank token at the end
    all_tokens = list(vocabulary) + ["<blank>"]

    added_tokens = []
    # Check if EOU/EOB tokens exist in vocabulary
    for i, tok in enumerate(all_tokens):
        if tok.startswith("<") and tok.endswith(">"):
            added_tokens.append({
                "id": i,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            })

    # If no special tokens found, add blank at the end
    if not added_tokens:
        added_tokens.append({
            "id": len(all_tokens) - 1,
            "content": "<blank>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        })

    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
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

    # Print some config details for verification
    enc = nemo_config.get("encoder", {})
    dec = nemo_config.get("decoder", {})
    joint = nemo_config.get("joint", {})
    preprocessor = nemo_config.get("preprocessor", {})
    print(f"\n=== NeMo Config ===")
    print(f"  encoder.d_model: {enc.get('d_model')}")
    print(f"  encoder.n_layers: {enc.get('n_layers')}")
    print(f"  encoder.n_heads: {enc.get('n_heads')}")
    print(f"  encoder.conv_kernel_size: {enc.get('conv_kernel_size')}")
    print(f"  encoder.att_context_size: {enc.get('att_context_size')}")
    print(f"  encoder.subsampling_factor: {enc.get('subsampling_factor')}")
    print(f"  encoder.subsampling_conv_channels: {enc.get('subsampling_conv_channels')}")
    print(f"  preprocessor.features: {preprocessor.get('features')}")
    print(f"  preprocessor.sample_rate: {preprocessor.get('sample_rate')}")
    print(f"  decoder.prednet.pred_hidden: {dec.get('prednet', {}).get('pred_hidden')}")
    print(f"  joint.num_classes: {joint.get('num_classes')}")
    print(f"  joint.jointnet.joint_hidden: {joint.get('jointnet', {}).get('joint_hidden')}")
    vocab = joint.get("vocabulary", [])
    print(f"  joint.vocabulary length: {len(vocab)}")
    if vocab:
        print(f"  first 5 tokens: {vocab[:5]}")
        print(f"  last 5 tokens: {vocab[-5:]}")

    # Remap weights
    remapped = {}
    skipped = []
    for nemo_key, tensor in state_dict.items():
        new_key = remap_key(nemo_key)
        if new_key is not None:
            remapped[new_key] = tensor
        else:
            skipped.append((nemo_key, list(tensor.shape)))

    print(f"\nRemapped {len(remapped)}/{len(state_dict)} weights")
    if skipped:
        print(f"Skipped {len(skipped)} keys:")
        for k, s in skipped:
            print(f"  {k}: {s}")

    encoder_keys = sum(1 for k in remapped if k.startswith("encoder."))
    decoder_keys = sum(1 for k in remapped if k.startswith("decoder."))
    print(f"Encoder keys: {encoder_keys}, Decoder keys: {decoder_keys}")

    # Build config
    config = build_config(nemo_config)
    print(f"\nConfig: {json.dumps(config, indent=2)}")

    # Build tokenizer
    tokenizer_json = build_tokenizer(nemo_config)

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
    print(f"\n=== Remapped keys (sample) ===")
    sorted_keys = sorted(remapped.keys())
    for k in sorted_keys[:20]:
        print(f"  {k}: {list(remapped[k].shape)}")
    if len(sorted_keys) > 20:
        print(f"  ... ({len(sorted_keys) - 20} more)")
    for k in sorted_keys[-10:]:
        print(f"  {k}: {list(remapped[k].shape)}")

    # Cleanup
    shutil.rmtree(extract_dir)
    print("\nDone!")


if __name__ == "__main__":
    main()
