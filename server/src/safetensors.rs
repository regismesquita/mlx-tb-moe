use crate::{index::Tensor, invalid, protocol::Dtype};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufReader, Read};
use std::path::{Component, Path, PathBuf};

pub const INDEX_FILE: &str = "model.safetensors.index.json";

#[derive(Deserialize)]
struct ShardIndex {
    weight_map: BTreeMap<String, PathBuf>,
}

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

pub fn shard_map(path: &Path) -> io::Result<Option<BTreeMap<String, PathBuf>>> {
    let path = if path.is_dir() {
        let index = path.join(INDEX_FILE);
        if !index.try_exists()? {
            return Ok(None);
        }
        index
    } else if path.file_name().and_then(|name| name.to_str()) == Some(INDEX_FILE) {
        path.to_owned()
    } else {
        return Ok(None);
    };
    let root = path.parent().unwrap_or_else(|| Path::new("."));
    let ShardIndex { mut weight_map } =
        serde_json::from_reader(BufReader::new(File::open(path.as_path())?))?;
    for shard in weight_map.values_mut() {
        if shard.as_os_str().is_empty()
            || shard
                .components()
                .any(|part| !matches!(part, Component::Normal(_)))
        {
            return Err(invalid(format!("invalid shard path: {}", shard.display())));
        }
        *shard = root.join(&shard);
    }
    Ok(Some(weight_map))
}

pub fn read(file: &File, shard: usize) -> io::Result<Vec<Tensor>> {
    let mut file = BufReader::new(file);
    let len = file.get_ref().metadata()?.len();
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix)?;
    let header_bytes = u64::from_le_bytes(prefix);
    if header_bytes > 100_000_000 || header_bytes > len - 8 {
        return Err(invalid("invalid safetensors header size"));
    }
    let base = 8 + header_bytes;
    let mut header: BTreeMap<String, serde_json::Value> =
        serde_json::from_reader((&mut file).take(header_bytes))?;
    header.remove("__metadata__");
    let mut tensors = Vec::with_capacity(header.len());
    for (key, entry) in header {
        let Entry {
            dtype,
            shape,
            data_offsets: [start, end],
        } = serde_json::from_value(entry)?;
        let (dtype_id, bits) = dtype_info(&dtype)
            .ok_or_else(|| invalid(format!("unknown safetensors dtype: {dtype}")))?;
        let size_bits = shape
            .iter()
            .try_fold(bits, |size, dim| size.checked_mul(*dim));
        if start > end
            || end > len - base
            || size_bits != (end - start).checked_mul(8)
            || size_bits.is_none()
        {
            return Err(invalid(format!("invalid safetensors range for {key}")));
        }
        tensors.push(Tensor::new(
            key,
            shard,
            base + start,
            end - start,
            dtype,
            dtype_id,
            shape,
        ));
    }
    let mut ranges: Vec<_> = tensors.iter().map(|t| (t.data_offset, t.nbytes)).collect();
    ranges.sort_unstable();
    let mut end = base;
    for (start, size) in ranges {
        if start != end {
            return Err(invalid(
                "safetensors ranges must cover the data section without gaps or overlaps",
            ));
        }
        end += size;
    }
    if end != len {
        return Err(invalid("safetensors data section size mismatch"));
    }
    Ok(tensors)
}

fn dtype_info(dtype: &str) -> Option<(Dtype, u64)> {
    use Dtype::*;
    Some(match dtype {
        "U8" => (U8, 8),
        "U16" => (U16, 16),
        "U32" => (U32, 32),
        "I32" => (I32, 32),
        "F16" => (F16, 16),
        "BF16" => (BF16, 16),
        "F32" => (F32, 32),
        "F4" => (GgufRaw, 4),
        "F6_E2M3" | "F6_E3M2" => (GgufRaw, 6),
        "I8" | "BOOL" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" | "F8_E8M0FNU" | "F8_E4M3FNUZ"
        | "F8_E5M2FNUZ" | "F8_E4M3FN" => (GgufRaw, 8),
        "I16" => (GgufRaw, 16),
        "I64" | "U64" | "F64" | "C64" => (GgufRaw, 64),
        _ => return None,
    })
}

pub(crate) fn config(root: &Path) -> io::Result<serde_json::Value> {
    match fs::read(root.join("config.json")) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes)?),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(serde_json::Value::Null),
        Err(error) => Err(error),
    }
}
