use crate::{index::Tensor, invalid, protocol::Dtype};
use std::fs::File;
use std::io::{self, BufReader, Read};

const MAX_HEADER: u64 = 512 * 1024 * 1024;

struct Reader<R> {
    input: R,
    offset: u64,
    limit: u64,
}

impl<R: Read> Reader<R> {
    fn bytes(&mut self, out: &mut [u8]) -> io::Result<()> {
        self.offset += out.len() as u64;
        if self.offset > self.limit {
            return Err(invalid("GGUF header is truncated or too large"));
        }
        self.input.read_exact(out)
    }

    fn u32(&mut self) -> io::Result<u32> {
        let mut bytes = [0; 4];
        self.bytes(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn u64(&mut self) -> io::Result<u64> {
        let mut bytes = [0; 8];
        self.bytes(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()?;
        if n > self.limit - self.offset {
            return Err(invalid("invalid GGUF string length"));
        }
        let mut bytes = vec![0; n as usize];
        self.bytes(&mut bytes)?;
        String::from_utf8(bytes).map_err(|error| invalid(error.to_string()))
    }

    fn skip(&mut self, n: u64) -> io::Result<()> {
        if n > self.limit - self.offset {
            return Err(invalid("invalid GGUF metadata length"));
        }
        let mut scratch = [0; 8192];
        let mut remaining = n as usize;
        while remaining != 0 {
            let count = remaining.min(scratch.len());
            self.bytes(&mut scratch[..count])?;
            remaining -= count;
        }
        Ok(())
    }

    fn skip_values(&mut self, ty: u32, count: u64, depth: u8) -> io::Result<()> {
        if depth > 64 {
            return Err(invalid("GGUF metadata arrays are nested too deeply"));
        }
        match ty {
            8 | 9 => {
                if count > (self.limit - self.offset) / 8 {
                    return Err(invalid("invalid GGUF array length"));
                }
                for _ in 0..count {
                    if ty == 8 {
                        let len = self.u64()?;
                        self.skip(len)?;
                    } else {
                        let child = self.u32()?;
                        let len = self.u64()?;
                        self.skip_values(child, len, depth + 1)?;
                    }
                }
                Ok(())
            }
            _ => {
                let width = match ty {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    10..=12 => 8,
                    _ => return Err(invalid(format!("unknown GGUF metadata type {ty}"))),
                };
                self.skip(
                    count
                        .checked_mul(width)
                        .ok_or_else(|| invalid("GGUF array size overflow"))?,
                )
            }
        }
    }
}

pub fn read(file: &File, shard: usize) -> io::Result<Vec<Tensor>> {
    let len = file.metadata()?.len();
    let mut reader = Reader {
        input: BufReader::new(file),
        offset: 0,
        limit: len.min(MAX_HEADER),
    };
    let mut magic = [0; 4];
    reader.bytes(&mut magic)?;
    if &magic != b"GGUF" || reader.u32()? != 3 {
        return Err(invalid("expected little-endian GGUF v3"));
    }
    let count = reader.u64()?;
    let metadata = reader.u64()?;
    let mut alignment = 32u64;
    for _ in 0..metadata {
        let name = reader.string()?;
        let ty = reader.u32()?;
        if name == "general.alignment" {
            if ty != 4 {
                return Err(invalid("GGUF general.alignment must be UINT32"));
            }
            alignment = u64::from(reader.u32()?);
            if !alignment.is_power_of_two() {
                return Err(invalid("GGUF general.alignment must be a power of two"));
            }
        } else {
            reader.skip_values(ty, 1, 0)?;
        }
    }
    let mut tensors = Vec::new();
    for _ in 0..count {
        let key = reader.string()?;
        let dimensions = reader.u32()?;
        if !(1..=4).contains(&dimensions) {
            return Err(invalid(format!("invalid GGUF dimensions for {key}")));
        }
        let mut shape = Vec::with_capacity(dimensions as usize);
        for _ in 0..dimensions {
            shape.push(reader.u64()?);
        }
        let ty = reader.u32()?;
        let offset = reader.u64()?;
        let (name, dtype, elements, bytes) =
            block(ty).ok_or_else(|| invalid(format!("unknown GGML tensor type {ty} for {key}")))?;
        if !shape[0].is_multiple_of(elements)
            || shape.contains(&0)
            || !offset.is_multiple_of(alignment)
        {
            return Err(invalid(format!("unaligned GGUF tensor {key}")));
        }
        let size = (shape[0] / elements)
            .checked_mul(bytes)
            .and_then(|row| {
                shape[1..]
                    .iter()
                    .try_fold(row, |size, dim| size.checked_mul(*dim))
            })
            .ok_or_else(|| invalid(format!("GGUF size overflow for {key}")))?;
        // GGUF descriptors list the fastest-moving axis first, unlike safetensors.
        shape.reverse();
        tensors.push(Tensor::new(
            key,
            shard,
            offset,
            size,
            name.into(),
            dtype,
            shape,
        ));
    }
    let base = reader.offset.next_multiple_of(alignment);
    let mut ranges = Vec::with_capacity(tensors.len());
    for tensor in &mut tensors {
        tensor.data_offset = base
            .checked_add(tensor.data_offset)
            .ok_or_else(|| invalid("GGUF offset overflow"))?;
        if tensor.data_offset > len || tensor.nbytes > len - tensor.data_offset {
            return Err(invalid(format!("GGUF data truncated for {}", tensor.key)));
        }
        ranges.push((tensor.data_offset, tensor.nbytes));
    }
    ranges.sort_unstable();
    if ranges
        .windows(2)
        .any(|pair| pair[0].0 + pair[0].1 > pair[1].0)
    {
        return Err(invalid("overlapping GGUF tensor ranges"));
    }
    Ok(tensors)
}

fn block(ty: u32) -> Option<(&'static str, Dtype, u64, u64)> {
    use Dtype::*;
    Some(match ty {
        0 => ("F32", F32, 1, 4),
        1 => ("F16", F16, 1, 2),
        2 => ("Q4_0", GgufRaw, 32, 18),
        3 => ("Q4_1", GgufRaw, 32, 20),
        6 => ("Q5_0", GgufRaw, 32, 22),
        7 => ("Q5_1", GgufRaw, 32, 24),
        8 => ("Q8_0", GgufRaw, 32, 34),
        9 => ("Q8_1", GgufRaw, 32, 36),
        10 => ("Q2_K", GgufRaw, 256, 84),
        11 => ("Q3_K", GgufRaw, 256, 110),
        12 => ("Q4_K", GgufRaw, 256, 144),
        13 => ("Q5_K", GgufRaw, 256, 176),
        14 => ("Q6_K", GgufRaw, 256, 210),
        15 => ("Q8_K", GgufRaw, 256, 292),
        16 => ("IQ2_XXS", GgufRaw, 256, 66),
        17 => ("IQ2_XS", GgufRaw, 256, 74),
        18 => ("IQ3_XXS", GgufRaw, 256, 98),
        19 => ("IQ1_S", GgufRaw, 256, 50),
        20 => ("IQ4_NL", GgufRaw, 32, 18),
        21 => ("IQ3_S", GgufRaw, 256, 110),
        22 => ("IQ2_S", GgufRaw, 256, 82),
        23 => ("IQ4_XS", GgufRaw, 256, 136),
        24 => ("I8", GgufRaw, 1, 1),
        25 => ("I16", GgufRaw, 1, 2),
        26 => ("I32", I32, 1, 4),
        27 => ("I64", GgufRaw, 1, 8),
        28 => ("F64", GgufRaw, 1, 8),
        29 => ("IQ1_M", GgufRaw, 256, 56),
        30 => ("BF16", BF16, 1, 2),
        34 => ("TQ1_0", GgufRaw, 256, 54),
        35 => ("TQ2_0", GgufRaw, 256, 66),
        39 => ("MXFP4", GgufRaw, 32, 17),
        40 => ("NVFP4", GgufRaw, 64, 36),
        41 => ("Q1_0", GgufRaw, 128, 18),
        42 => ("Q2_0", GgufRaw, 64, 18),
        43 => ("F8_E4M3", GgufRaw, 1, 1),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn required_block_sizes() {
        for (ty, elements, bytes) in [
            (0, 1, 4),
            (1, 1, 2),
            (30, 1, 2),
            (24, 1, 1),
            (25, 1, 2),
            (26, 1, 4),
            (2, 32, 18),
            (3, 32, 20),
            (6, 32, 22),
            (7, 32, 24),
            (8, 32, 34),
            (10, 256, 84),
            (11, 256, 110),
            (12, 256, 144),
            (13, 256, 176),
            (14, 256, 210),
            (23, 256, 136),
            (39, 32, 17),
        ] {
            let (_, _, actual_elements, actual_bytes) = block(ty).unwrap();
            assert_eq!((actual_elements, actual_bytes), (elements, bytes));
        }
    }
}
