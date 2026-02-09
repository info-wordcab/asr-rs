pub mod eou_engine;
pub mod parakeet_engine;
pub mod streaming_engine;

/// Read a file in fixed-size chunks.
///
/// Works around Unikraft 9pfs rejecting large `read()` syscalls (EINVAL)
/// when `std::fs::read()` passes a multi-GB buffer in a single call.
fn read_file(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let size = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let mut buf = Vec::with_capacity(size);
    let mut chunk = vec![0u8; 4 * 1024 * 1024]; // 4 MB
    loop {
        match f.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(buf)
}

pub fn load_parakeet_model_data(
    model_dir: &str,
) -> anyhow::Result<parakeet_engine::ParakeetModelData> {
    let model_path = std::path::Path::new(model_dir);

    let weights = read_file(&model_path.join("model.safetensors"))?;
    let tokenizer = read_file(&model_path.join("tokenizer.json"))?;
    let config = read_file(&model_path.join("config.json"))?;

    Ok(parakeet_engine::ParakeetModelData {
        weights,
        tokenizer,
        config,
    })
}

pub fn load_eou_model_data(model_dir: &str) -> anyhow::Result<eou_engine::EouModelData> {
    let model_path = std::path::Path::new(model_dir);

    let weights = read_file(&model_path.join("model.safetensors"))?;
    let tokenizer = read_file(&model_path.join("tokenizer.json"))?;
    let config = read_file(&model_path.join("config.json"))?;

    Ok(eou_engine::EouModelData {
        weights,
        tokenizer,
        config,
    })
}

pub fn load_streaming_model_data(
    model_dir: &str,
) -> anyhow::Result<streaming_engine::StreamingModelData> {
    let model_path = std::path::Path::new(model_dir);

    let weights = read_file(&model_path.join("model.safetensors"))?;
    let tokenizer = read_file(&model_path.join("tokenizer.json"))?;
    let config = read_file(&model_path.join("config.json"))?;

    Ok(streaming_engine::StreamingModelData {
        weights,
        tokenizer,
        config,
    })
}
