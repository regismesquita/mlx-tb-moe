use crate::{
    gguf, invalid,
    protocol::{Dtype, Status},
    safetensors,
};
use memmap2::{Advice, Mmap, MmapOptions};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

#[derive(Debug, Serialize)]
pub struct Tensor {
    pub key_id: u32,
    pub key: String,
    pub shard: usize,
    pub data_offset: u64,
    pub nbytes: u64,
    pub dtype: String,
    pub dtype_id: Dtype,
    pub shape: Vec<u64>,
}

impl Tensor {
    pub(crate) fn new(
        key: String,
        shard: usize,
        data_offset: u64,
        nbytes: u64,
        dtype: String,
        dtype_id: Dtype,
        shape: Vec<u64>,
    ) -> Self {
        Self {
            key_id: 0,
            key,
            shard,
            data_offset,
            nbytes,
            dtype,
            dtype_id,
            shape,
        }
    }

    pub fn leading_bytes(&self) -> u64 {
        self.nbytes / self.shape[0]
    }

    pub fn row(&self, id: u64) -> Result<Span, Status> {
        if id >= self.shape.first().copied().unwrap_or(0) {
            return Err(Status::OutOfRange);
        }
        let size = self.leading_bytes();
        self.span(id * size, size)
    }

    pub fn span(&self, offset: u64, nbytes: u64) -> Result<Span, Status> {
        if offset > self.nbytes || nbytes > self.nbytes - offset {
            return Err(Status::OutOfRange);
        }
        Ok(Span {
            shard: self.shard,
            offset: self.data_offset + offset,
            len: nbytes as usize,
        })
    }
}

#[derive(Clone, Copy)]
pub struct Span {
    shard: usize,
    offset: u64,
    pub len: usize,
}

#[derive(Debug, Serialize)]
pub struct ExpertField {
    pub proj_id: u16,
    pub field_kind: u8,
    pub key_id: u32,
    pub dtype: String,
    pub dtype_id: Dtype,
    pub shape: Vec<u64>,
    pub bytes_per_expert: u64,
}

#[derive(Debug, Serialize)]
pub struct Layer {
    pub layer_id: u16,
    pub num_experts: u64,
    pub bytes_per_expert: u64,
    pub tensors: Vec<ExpertField>,
}

#[derive(Debug, Serialize)]
pub struct Component {
    pub comp_kind: u8,
    pub key_id: u32,
    pub dtype: String,
    pub dtype_id: Dtype,
    pub shape: Vec<u64>,
    pub row_bytes: u32,
}

#[derive(Debug, Serialize)]
pub struct EngramTable {
    pub table_id: u16,
    pub layer_id: u16,
    pub num_rows: u64,
    pub row_bytes: u64,
    pub components: Vec<Component>,
}

#[derive(Debug, Serialize)]
pub struct Manifest {
    pub format: &'static str,
    pub checkpoint_id: String,
    pub shards: Vec<String>,
    pub tensors: Vec<Tensor>,
    pub layers: Vec<Layer>,
    pub engram_tables: Vec<EngramTable>,
    pub num_experts: u64,
    pub total_bytes: u64,
    pub expert_bytes: u64,
    pub engram_bytes: u64,
    #[serde(skip_serializing_if = "Value::is_null")]
    pub config: Value,
}

struct Shard {
    file: File,
    map: Option<Mmap>,
}

pub struct WeightIndex {
    pub manifest: Manifest,
    shards: Vec<Shard>,
}

impl WeightIndex {
    /// Mapped checkpoint files must remain immutable for the lifetime of the index.
    /// On a live download or mutable storage, use positional reads instead.
    pub fn open(path: impl AsRef<Path>, mmap: bool) -> io::Result<Self> {
        let path = path.as_ref();
        let mapping = safetensors::shard_map(path)?;
        let paths = match &mapping {
            Some(mapping) => mapping
                .values()
                .cloned()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
            None => scan(path)?,
        };
        let extension = |path: &Path| match path.extension().and_then(|ext| ext.to_str()) {
            Some("safetensors") => Some("safetensors"),
            Some("gguf") => Some("gguf"),
            _ => None,
        };
        let format = paths
            .first()
            .and_then(|p: &PathBuf| extension(p))
            .ok_or_else(|| invalid("no checkpoint shards found"))?;
        if paths.iter().any(|p| extension(p) != Some(format))
            || (mapping.is_some() && format != "safetensors")
        {
            return Err(invalid("select a single checkpoint format"));
        }
        let root = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or_else(|| Path::new("."))
        };
        let mut shards = Vec::new();
        let mut tensors = Vec::new();
        let mut names = Vec::new();
        let mut identity = blake3::Hasher::new();
        for path in &paths {
            let file = File::open(path)?;
            let info = file.metadata()?;
            for value in [
                info.dev(),
                info.ino(),
                info.len(),
                info.mtime() as u64,
                info.mtime_nsec() as u64,
            ] {
                identity.update(&value.to_le_bytes());
            }
            let read = if format == "safetensors" {
                safetensors::read
            } else {
                gguf::read
            };
            let mut entries = read(&file, shards.len()).map_err(|error| {
                io::Error::new(error.kind(), format!("{}: {error}", path.display()))
            })?;
            if let Some(mapping) = &mapping {
                entries.retain(|entry| mapping.get(&entry.key) == Some(path));
            }
            tensors.append(&mut entries);
            names.push(
                path.strip_prefix(root)
                    .unwrap_or(path)
                    .display()
                    .to_string(),
            );
            // The caller must keep these checkpoint files immutable while serving.
            let map = if mmap {
                unsafe { MmapOptions::new().map(&file) }.ok()
            } else {
                None
            };
            shards.push(Shard { file, map });
        }
        if mapping
            .as_ref()
            .is_some_and(|map| map.len() != tensors.len())
        {
            return Err(invalid("safetensors index references missing tensors"));
        }
        tensors.sort_unstable_by(|a, b| a.key.cmp(&b.key));
        if tensors.windows(2).any(|pair| pair[0].key == pair[1].key) {
            return Err(invalid("duplicate tensor key across shards"));
        }
        for (i, tensor) in tensors.iter_mut().enumerate() {
            tensor.key_id = u32::try_from(i).map_err(|_| invalid("too many tensor keys"))?;
        }

        let (layers, engram_tables) = discover(format, &tensors)?;
        let num_experts = layers
            .iter()
            .map(|layer| layer.num_experts)
            .max()
            .unwrap_or(0);
        let expert_bytes = layers
            .iter()
            .map(|layer| layer.num_experts * layer.bytes_per_expert)
            .sum();
        let engram_bytes = engram_tables
            .iter()
            .map(|table| table.num_rows * table.row_bytes)
            .sum();
        let manifest = Manifest {
            format,
            checkpoint_id: identity.finalize().to_hex().to_string(),
            shards: names,
            total_bytes: tensors.iter().map(|t| t.nbytes).sum(),
            tensors,
            layers,
            engram_tables,
            num_experts,
            expert_bytes,
            engram_bytes,
            config: if format == "safetensors" {
                safetensors::config(root)?
            } else {
                Value::Null
            },
        };
        Ok(Self { manifest, shards })
    }

    pub fn layer(&self, id: u16) -> Result<&Layer, Status> {
        self.manifest
            .layers
            .binary_search_by_key(&id, |layer| layer.layer_id)
            .map(|index| &self.manifest.layers[index])
            .map_err(|_| Status::NotFound)
    }

    pub fn table(&self, id: u16) -> Result<&EngramTable, Status> {
        self.manifest
            .engram_tables
            .get(id as usize)
            .ok_or(Status::NotFound)
    }

    pub fn tensor(&self, id: u32) -> Result<&Tensor, Status> {
        self.manifest
            .tensors
            .get(id as usize)
            .ok_or(Status::NotFound)
    }

    pub fn mapped(&self, span: Span) -> Option<&[u8]> {
        let offset = span.offset as usize;
        self.shards[span.shard]
            .map
            .as_ref()
            .map(|map| &map[offset..offset + span.len])
    }

    pub fn read_into(&self, span: Span, dst: &mut [u8]) -> io::Result<()> {
        if dst.len() != span.len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "incorrect output span length",
            ));
        }
        if let Some(bytes) = self.mapped(span) {
            dst.copy_from_slice(bytes);
            return Ok(());
        }
        // FileExt performs a positional pread without changing the shared file offset.
        self.shards[span.shard].file.read_exact_at(dst, span.offset)
    }

    pub fn advise(&self, span: Span) -> io::Result<()> {
        if span.len == 0 {
            return Ok(());
        }
        if let Some(map) = &self.shards[span.shard].map {
            return map.advise_range(Advice::WillNeed, span.offset as usize, span.len);
        }
        let mut scratch = [0; 64 * 1024];
        let mut offset = span.offset;
        let mut remaining = span.len;
        while remaining != 0 {
            let len = remaining.min(scratch.len());
            self.shards[span.shard]
                .file
                .read_exact_at(&mut scratch[..len], offset)?;
            remaining -= len;
            offset += len as u64;
        }
        Ok(())
    }
}

fn try_split_part(prefix: &str) -> Option<&str> {
    let (base, index) = prefix.rsplit_once('-')?;
    (index.len() == 5 && index.bytes().all(|b| b.is_ascii_digit())).then_some(base)
}

fn scan(path: &Path) -> io::Result<Vec<PathBuf>> {
    let (root, split) = if path.is_dir() {
        (path, None)
    } else {
        let Some((prefix, number)) = path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.rsplit_once('-'))
        else {
            return Ok(vec![path.to_owned()]);
        };
        let Some((prefix, part)) = prefix.rsplit_once('-') else {
            return Ok(vec![path.to_owned()]);
        };
        let Some(prefix) = try_split_part(prefix) else {
            return Ok(vec![path.to_owned()]);
        };
        if part != "of"
            || number.len() != 5
            || !number.bytes().all(|b| b.is_ascii_digit())
            || path.extension().and_then(|ext| ext.to_str()) != Some("gguf")
        {
            return Ok(vec![path.to_owned()]);
        }
        (
            path.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new(".")),
            Some((prefix, number)),
        )
    };
    let mut paths = Vec::new();
    for file in fs::read_dir(root)? {
        let candidate = file?.path();
        if !matches!(
            candidate.extension().and_then(|ext| ext.to_str()),
            Some("gguf" | "safetensors")
        ) || !candidate.is_file()
        {
            continue;
        }
        if let Some((prefix, number)) = split {
            let valid = candidate
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| s.strip_prefix(prefix))
                .and_then(|s| s.strip_prefix('-'))
                .and_then(|s| s.split_once("-of-"))
                .is_some_and(|(part, total)| {
                    part.len() == 5 && part.bytes().all(|b| b.is_ascii_digit()) && total == number
                });
            if !valid || candidate.extension() != path.extension() {
                continue;
            }
        }
        paths.push(candidate);
    }
    paths.sort_unstable();
    if let Some((_, total)) = split {
        if paths.len() != total.parse::<usize>().unwrap() {
            return Err(invalid("incomplete numbered GGUF shard set"));
        }
    }
    Ok(paths)
}

fn field_kind(field: &str) -> Option<u8> {
    Some(match field {
        "weight" => 0,
        "scales" => 1,
        "biases" => 2,
        _ => return None,
    })
}

fn expert(key: &str, format: &str) -> Option<(u16, u16, u8)> {
    let p: Vec<_> = key.split('.').collect();
    if format == "gguf" {
        let ["blk", layer, projection, field] = p[..] else {
            return None;
        };
        let proj = match projection {
            "ffn_gate_exps" => 0,
            "ffn_up_exps" => 1,
            "ffn_down_exps" => 2,
            _ => return None,
        };
        return Some((layer.parse().ok()?, proj, field_kind(field)?));
    }
    let i = p.iter().position(|&part| part == "layers")?;
    if p[..i]
        .iter()
        .any(|&part| matches!(part, "mtp" | "dspark" | "vision_tower" | "visual"))
    {
        return None;
    }
    let [layer, "ffn" | "mlp", "experts" | "switch_mlp", proj, field] = p[i + 1..] else {
        return None;
    };
    let proj = match proj {
        "w1" | "gate_proj" => 0,
        "w3" | "up_proj" => 1,
        "w2" | "down_proj" => 2,
        _ => return None,
    };
    Some((layer.parse().ok()?, proj, field_kind(field)?))
}

fn engram(key: &str, format: &str) -> Option<(u16, u8)> {
    let p: Vec<_> = key.split('.').collect();
    if format == "gguf" {
        return match p[..] {
            ["blk", layer, "engram" | "engram_embd" | "engram_embed" | "engram_token_embd", field] => {
                Some((layer.parse().ok()?, field_kind(field)?))
            }
            ["blk", layer, "engram", "embed" | "token_embd", field] => {
                Some((layer.parse().ok()?, field_kind(field)?))
            }
            ["engram" | "engram_embd" | "per_layer_token_embd", field] => {
                Some((0, field_kind(field)?))
            }
            ["engram", layer, field] => Some((layer.parse().ok()?, field_kind(field)?)),
            ["engram"] => Some((0, 0)),
            _ => None,
        };
    }
    let i = p.iter().position(|&part| part == "layers")?;
    let [layer, "engram", "embed", field] = p[i + 1..] else {
        return None;
    };
    Some((layer.parse().ok()?, field_kind(field)?))
}

fn discover(format: &str, tensors: &[Tensor]) -> io::Result<(Vec<Layer>, Vec<EngramTable>)> {
    let mut layers = BTreeMap::new();
    let mut tables = BTreeMap::new();
    for t in tensors
        .iter()
        .filter(|t| t.shape.first().is_some_and(|&dim| dim != 0))
    {
        let leading = t.shape[0];
        let size = t.leading_bytes();
        let shape = &t.shape[1..];
        if let Some((layer_id, proj_id, field_kind)) =
            expert(&t.key, format).filter(|_| t.shape.len() >= 2)
        {
            let layer = layers.entry(layer_id).or_insert_with(|| Layer {
                layer_id,
                num_experts: leading,
                bytes_per_expert: 0,
                tensors: Vec::new(),
            });
            if leading != layer.num_experts
                || size == 0
                || !t.nbytes.is_multiple_of(leading)
                || layer
                    .tensors
                    .iter()
                    .any(|f| f.proj_id == proj_id && f.field_kind == field_kind)
            {
                return Err(invalid(format!(
                    "inconsistent or duplicate expert field: {}",
                    t.key
                )));
            }
            layer.bytes_per_expert += size;
            layer.tensors.push(ExpertField {
                proj_id,
                field_kind,
                key_id: t.key_id,
                dtype: t.dtype.clone(),
                dtype_id: t.dtype_id,
                shape: shape.to_vec(),
                bytes_per_expert: size,
            });
        }
        if let Some((layer_id, comp_kind)) = engram(&t.key, format).filter(|_| t.shape.len() >= 2) {
            let table = tables.entry(layer_id).or_insert_with(|| EngramTable {
                table_id: 0,
                layer_id,
                num_rows: leading,
                row_bytes: 0,
                components: Vec::new(),
            });
            if leading != table.num_rows
                || size == 0
                || !t.nbytes.is_multiple_of(leading)
                || table.components.iter().any(|c| c.comp_kind == comp_kind)
            {
                return Err(invalid(format!(
                    "inconsistent or duplicate Engram component: {}",
                    t.key
                )));
            }
            table.row_bytes += size;
            table.components.push(Component {
                comp_kind,
                key_id: t.key_id,
                dtype: t.dtype.clone(),
                dtype_id: t.dtype_id,
                shape: shape.to_vec(),
                row_bytes: size
                    .try_into()
                    .map_err(|_| invalid("Engram row exceeds u32"))?,
            });
        }
    }
    let mut layers: Vec<_> = layers.into_values().collect();
    for layer in &mut layers {
        layer
            .tensors
            .sort_unstable_by_key(|f| (f.proj_id, f.field_kind));
    }
    let mut tables: Vec<_> = tables.into_values().collect();
    for (id, table) in tables.iter_mut().enumerate() {
        table.table_id = id as u16;
        table.components.sort_unstable_by_key(|c| c.comp_kind);
    }
    Ok((layers, tables))
}
