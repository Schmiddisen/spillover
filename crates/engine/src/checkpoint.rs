//! Reads PyTorch checkpoints as Meta publishes them: a ZIP of raw tensors, and
//! a pickle that names them. The tensors are used straight from the mapped file.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::Error;

/// Tensors of 32-bit floats, by name.
pub struct Checkpoint {
    map: Arc<Mmap>,
    tensors: HashMap<String, Tensor>,
}

#[derive(Debug, Clone)]
struct Tensor {
    shape: Vec<usize>,
    at: usize,
    len: usize,
}

/// Floats that live in a mapped file or in memory.
#[derive(Clone)]
pub enum Floats {
    Mapped { map: Arc<Mmap>, at: usize, len: usize },
    Owned(Arc<Vec<f32>>),
}

impl std::ops::Deref for Floats {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            // Alignment and range were checked when the checkpoint was opened.
            Floats::Mapped { map, at, len } => bytemuck::cast_slice(&map[*at..*at + 4 * *len]),
            Floats::Owned(v) => v,
        }
    }
}

impl From<Vec<f32>> for Floats {
    fn from(v: Vec<f32>) -> Self {
        Floats::Owned(Arc::new(v))
    }
}

fn broken(what: &str) -> Error {
    Error::Weights(format!("the file is damaged ({what})"))
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let file = File::open(path).map_err(|e| Error::Weights(format!("{}: {e}", path.display())))?;
        // SAFETY: the weights are only read. Another program that changes them
        // meanwhile gives wrong stems, as it would with any other way of reading.
        let map = Arc::new(unsafe { Mmap::map(&file) }?);
        let entries = entries(&map)?;
        let (pickle_name, &(at, len)) = entries.iter().find(|(n, _)| n.ends_with("/data.pkl")).ok_or_else(|| broken("no index"))?;
        let folder = pickle_name.trim_end_matches("data.pkl");
        let mut tensors = HashMap::new();
        for t in unpickle(&map[at..at + len])? {
            let &(at, len) = entries.get(&format!("{folder}data/{}", t.storage)).ok_or_else(|| broken("a tensor is missing"))?;
            let count: usize = t.shape.iter().product();
            let mut dense = 1;
            for (size, stride) in t.shape.iter().zip(&t.strides).rev() {
                if *size != 1 && *stride != dense {
                    return Err(broken("a tensor is not contiguous"));
                }
                dense *= size;
            }
            let start = at + 4 * t.offset;
            if start + 4 * count > at + len || !(map.as_ptr() as usize + start).is_multiple_of(4) {
                return Err(broken("a tensor is cut short"));
            }
            tensors.insert(t.name, Tensor { shape: t.shape, at: start, len: count });
        }
        Ok(Self { map, tensors })
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The tensor `name`, which must have `shape`.
    pub fn get(&self, name: &str, shape: &[usize]) -> Result<Floats, Error> {
        let t = self.tensors.get(name).ok_or_else(|| broken(&format!("{name} is missing")))?;
        if t.shape != shape {
            return Err(broken(&format!("{name} is {:?}, not {shape:?}", t.shape)));
        }
        Ok(Floats::Mapped { map: self.map.clone(), at: t.at, len: t.len })
    }
}

fn le(b: &[u8], at: usize, n: usize) -> Result<u64, Error> {
    let bytes = b.get(at..at + n).ok_or_else(|| broken("it ends early"))?;
    Ok(bytes.iter().rev().fold(0, |v, b| v << 8 | *b as u64))
}

/// Every stored file in a ZIP: where its bytes are.
fn entries(b: &[u8]) -> Result<HashMap<String, (usize, usize)>, Error> {
    let end = (b.len().saturating_sub(66_000)..b.len().saturating_sub(21))
        .rev()
        .find(|&i| b[i..].starts_with(b"PK\x05\x06"))
        .ok_or_else(|| broken("it ends early"))?;
    let (mut count, mut at) = (le(b, end + 10, 2)?, le(b, end + 16, 4)?);
    // The 64-bit ending, which PyTorch always writes.
    if end >= 20 && b[end - 20..].starts_with(b"PK\x06\x07") {
        let wide = le(b, end - 12, 8)? as usize;
        count = le(b, wide + 32, 8)?;
        at = le(b, wide + 48, 8)?;
    }
    let mut at = at as usize;
    let mut found = HashMap::new();
    for _ in 0..count {
        if le(b, at, 4)? != 0x0201_4b50 || le(b, at + 10, 2)? != 0 {
            return Err(broken("its contents are packed in an unknown way"));
        }
        let (name, extra, comment) = (le(b, at + 28, 2)? as usize, le(b, at + 30, 2)? as usize, le(b, at + 32, 2)? as usize);
        let mut size = le(b, at + 24, 4)?;
        let mut header = le(b, at + 42, 4)?;
        let title = String::from_utf8_lossy(b.get(at + 46..at + 46 + name).ok_or_else(|| broken("it ends early"))?).into_owned();
        let packed = le(b, at + 20, 4)?;
        let (mut e, stop) = (at + 46 + name, at + 46 + name + extra);
        while e + 4 <= stop {
            let (id, len) = (le(b, e, 2)?, le(b, e + 2, 2)? as usize);
            if id == 1 {
                let mut f = e + 4;
                if size == 0xffff_ffff {
                    size = le(b, f, 8)?;
                    f += 8;
                }
                if packed == 0xffff_ffff {
                    f += 8;
                }
                if header == 0xffff_ffff {
                    header = le(b, f, 8)?;
                }
            }
            e += 4 + len;
        }
        let header = header as usize;
        let start = header + 30 + le(b, header + 26, 2)? as usize + le(b, header + 28, 2)? as usize;
        if start + size as usize > b.len() {
            return Err(broken("it ends early"));
        }
        found.insert(title, (start, size as usize));
        at = stop + comment;
    }
    Ok(found)
}

struct Named {
    name: String,
    storage: String,
    offset: usize,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

#[derive(Clone, Debug)]
enum Value {
    Mark,
    Nothing,
    Int(usize),
    Text(String),
    Tuple(Vec<Value>),
    Storage(String),
    Tensor { storage: String, offset: usize, shape: Vec<usize>, strides: Vec<usize> },
    Dict(Vec<(String, Value)>),
}

/// Runs the few pickle instructions that a dictionary of tensors needs. Nothing
/// else is understood, so a checkpoint cannot make Spillover run code.
fn unpickle(b: &[u8]) -> Result<Vec<Named>, Error> {
    let mut stack: Vec<Value> = Vec::new();
    let mut memo: HashMap<usize, Value> = HashMap::new();
    let mut at = 0;
    let odd = || broken("its index is unusual");
    let pop = |stack: &mut Vec<Value>| stack.pop().ok_or_else(odd);
    let to_mark = |stack: &mut Vec<Value>| -> Result<Vec<Value>, Error> {
        let i = stack.iter().rposition(|v| matches!(v, Value::Mark)).ok_or_else(odd)?;
        let items = stack.split_off(i + 1);
        stack.pop();
        Ok(items)
    };
    loop {
        let op = le(b, at, 1)? as u8;
        at += 1;
        let mut int = |n: usize| -> Result<usize, Error> {
            let v = le(b, at, n)? as usize;
            at += n;
            Ok(v)
        };
        match op {
            0x80 => drop(int(1)?),
            b'}' => stack.push(Value::Dict(Vec::new())),
            b'q' | b'r' => {
                let key = int(if op == b'q' { 1 } else { 4 })?;
                memo.insert(key, stack.last().ok_or_else(odd)?.clone());
            }
            b'h' | b'j' => {
                let key = int(if op == b'h' { 1 } else { 4 })?;
                stack.push(memo.get(&key).ok_or_else(odd)?.clone());
            }
            b'(' => stack.push(Value::Mark),
            b'X' => {
                let len = int(4)?;
                let text = b.get(at..at + len).ok_or_else(odd)?;
                at += len;
                stack.push(Value::Text(String::from_utf8_lossy(text).into_owned()));
            }
            b'c' => {
                let mut line = || -> Result<String, Error> {
                    let len = b[at..].iter().position(|c| *c == b'\n').ok_or_else(odd)?;
                    let text = String::from_utf8_lossy(&b[at..at + len]).into_owned();
                    at += len + 1;
                    Ok(text)
                };
                let (module, name) = (line()?, line()?);
                stack.push(Value::Text(format!("{module}.{name}")));
            }
            b'K' => stack.push(Value::Int(int(1)?)),
            b'M' => stack.push(Value::Int(int(2)?)),
            b'J' => stack.push(Value::Int(int(4)?)),
            0x89 | 0x88 => stack.push(Value::Nothing),
            b')' => stack.push(Value::Tuple(Vec::new())),
            b't' => {
                let items = to_mark(&mut stack)?;
                stack.push(Value::Tuple(items));
            }
            0x85..=0x87 => {
                let n = op as usize - 0x84;
                let items = stack.split_off(stack.len().checked_sub(n).ok_or_else(odd)?);
                stack.push(Value::Tuple(items));
            }
            b'Q' => {
                // ('storage', type, key, device, count)
                let Value::Tuple(items) = pop(&mut stack)? else { return Err(odd()) };
                match &items[..] {
                    [_, Value::Text(kind), Value::Text(key), ..] if kind == "torch.FloatStorage" => stack.push(Value::Storage(key.clone())),
                    _ => return Err(broken("its numbers are not 32-bit floats")),
                }
            }
            b'R' => {
                let args = pop(&mut stack)?;
                let Value::Text(call) = pop(&mut stack)? else { return Err(odd()) };
                match (call.as_str(), args) {
                    ("collections.OrderedDict", _) => stack.push(Value::Nothing),
                    ("torch._utils._rebuild_tensor_v2", Value::Tuple(args)) => {
                        let [Value::Storage(storage), Value::Int(offset), Value::Tuple(shape), Value::Tuple(strides), ..] = &args[..] else { return Err(odd()) };
                        let ints = |v: &[Value]| v.iter().map(|v| if let Value::Int(n) = v { Ok(*n) } else { Err(odd()) }).collect::<Result<Vec<_>, _>>();
                        stack.push(Value::Tensor { storage: storage.clone(), offset: *offset, shape: ints(shape)?, strides: ints(strides)? });
                    }
                    _ => return Err(odd()),
                }
            }
            b'u' => {
                let mut items = to_mark(&mut stack)?.into_iter();
                let Some(Value::Dict(dict)) = stack.last_mut() else { return Err(odd()) };
                while let (Some(k), Some(v)) = (items.next(), items.next()) {
                    let Value::Text(k) = k else { return Err(odd()) };
                    dict.push((k, v));
                }
            }
            b'.' => break,
            _ => return Err(odd()),
        }
    }
    let Value::Dict(dict) = pop(&mut stack)? else { return Err(odd()) };
    dict.into_iter()
        .map(|(name, v)| match v {
            Value::Tensor { storage, offset, shape, strides } => Ok(Named { name, storage, offset, shape, strides }),
            _ => Err(odd()),
        })
        .collect()
}
