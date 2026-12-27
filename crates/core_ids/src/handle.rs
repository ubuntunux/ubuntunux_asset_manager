use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::any::type_name;
use std::borrow::Cow;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

/// Strongly-typed generational handle that avoids lifetime contagion and imposes
/// zero trait bounds on the marker type `T`.
pub struct Handle<T> {
    pub index: u32,
    pub generation: u32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Handle<T> {
    pub const INVALID: Self = Self {
        index: u32::MAX,
        generation: 0,
        _marker: PhantomData,
    };

    #[inline]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self {
            index,
            generation,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.index != u32::MAX && self.generation != 0
    }

    #[inline]
    pub const fn to_raw_u64(self) -> u64 {
        ((self.generation as u64) << 32) | (self.index as u64)
    }

    #[inline]
    pub const fn from_raw_u64(raw: u64) -> Self {
        Self::new(raw as u32, (raw >> 32) as u32)
    }
}

impl<T> Copy for Handle<T> {}

impl<T> Clone for Handle<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Default for Handle<T> {
    #[inline]
    fn default() -> Self {
        Self::INVALID
    }
}

impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Handle")
            .field("index", &self.index)
            .field("generation", &self.generation)
            .finish()
    }
}

impl<T> PartialEq for Handle<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}

impl<T> Eq for Handle<T> {}

impl<T> PartialOrd for Handle<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for Handle<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.index
            .cmp(&other.index)
            .then_with(|| self.generation.cmp(&other.generation))
    }
}

impl<T> Hash for Handle<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HandleRepr {
    index: u32,
    generation: u32,
}

impl<T> Serialize for Handle<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        HandleRepr {
            index: self.index,
            generation: self.generation,
        }
        .serialize(serializer)
    }
}

impl<'de, T> Deserialize<'de> for Handle<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let repr = HandleRepr::deserialize(deserializer)?;
        Ok(Self::new(repr.index, repr.generation))
    }
}

impl<T: 'static> JsonSchema for Handle<T> {
    fn schema_name() -> Cow<'static, str> {
        let raw = type_name::<T>();
        let short = raw.rsplit("::").next().unwrap_or(raw);
        let sanitized: String = short
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        Cow::Owned(format!("Handle_{sanitized}"))
    }

    fn schema_id() -> Cow<'static, str> {
        Cow::Owned(format!("core_ids::Handle<{}>", type_name::<T>()))
    }

    fn json_schema(_generator: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "type": "object",
            "required": ["index", "generation"],
            "properties": {
                "index": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 4294967295u64
                },
                "generation": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 4294967295u64
                }
            },
            "additionalProperties": false
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SlotMeta {
    generation: u32,
    alive: bool,
}

/// Deterministic generational handle allocator. Reuses the lowest freed slot
/// index first so allocation order stays identical across clones and replays.
#[derive(Serialize, Deserialize)]
#[serde(bound = "")]
pub struct HandleAllocator<T> {
    slots: Vec<SlotMeta>,
    free_list: Vec<u32>,
    alive_count: usize,
    #[serde(skip)]
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for HandleAllocator<T> {
    fn clone(&self) -> Self {
        Self {
            slots: self.slots.clone(),
            free_list: self.free_list.clone(),
            alive_count: self.alive_count,
            _marker: PhantomData,
        }
    }
}

impl<T> Default for HandleAllocator<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> fmt::Debug for HandleAllocator<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HandleAllocator")
            .field("slots_len", &self.slots.len())
            .field("free_len", &self.free_list.len())
            .field("alive_count", &self.alive_count)
            .finish()
    }
}

impl<T> HandleAllocator<T> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_list: Vec::new(),
            alive_count: 0,
            _marker: PhantomData,
        }
    }

    pub fn alloc(&mut self) -> Handle<T> {
        let index = if let Some(reused) = self.pop_min_free() {
            let slot = &mut self.slots[reused as usize];
            debug_assert!(!slot.alive);
            slot.alive = true;
            reused
        } else {
            let idx = u32::try_from(self.slots.len()).expect("HandleAllocator slot overflow");
            assert!(idx != u32::MAX, "HandleAllocator reached u32::MAX");
            self.slots.push(SlotMeta {
                generation: 1,
                alive: true,
            });
            idx
        };
        self.alive_count += 1;
        Handle::new(index, self.slots[index as usize].generation)
    }

    pub fn free(&mut self, handle: Handle<T>) -> bool {
        if !self.is_alive(handle) {
            return false;
        }
        let slot = &mut self.slots[handle.index as usize];
        slot.alive = false;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_list.push(handle.index);
        self.alive_count -= 1;
        true
    }

    pub fn is_alive(&self, handle: Handle<T>) -> bool {
        if !handle.is_valid() {
            return false;
        }
        self.slots
            .get(handle.index as usize)
            .is_some_and(|slot| slot.alive && slot.generation == handle.generation)
    }

    pub fn generation_of(&self, index: u32) -> Option<u32> {
        self.slots.get(index as usize).map(|slot| slot.generation)
    }

    pub fn alive_count(&self) -> usize {
        self.alive_count
    }

    pub fn is_empty(&self) -> bool {
        self.alive_count == 0
    }

    /// Iterates live handles in strictly ascending slot index order.
    pub fn iter_alive(&self) -> impl Iterator<Item = Handle<T>> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.alive)
            .map(|(idx, slot)| Handle::new(idx as u32, slot.generation))
    }

    /// Returns a sorted copy of the free list for deterministic hashing.
    pub fn free_list_sorted(&self) -> Vec<u32> {
        let mut heap: BinaryHeap<Reverse<u32>> =
            self.free_list.iter().copied().map(Reverse).collect();
        let mut out = Vec::with_capacity(heap.len());
        while let Some(Reverse(idx)) = heap.pop() {
            out.push(idx);
        }
        out
    }

    fn pop_min_free(&mut self) -> Option<u32> {
        let (pos, _) = self
            .free_list
            .iter()
            .enumerate()
            .min_by_key(|(_, idx)| **idx)?;
        Some(self.free_list.swap_remove(pos))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ArenaEntry<V> {
    generation: u32,
    value: Option<V>,
}

/// Generational arena indexed by `Handle<V>`, iterating deterministically by slot index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandleArena<V> {
    entries: Vec<ArenaEntry<V>>,
    free_list: Vec<u32>,
    len: usize,
}

impl<V> Default for HandleArena<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> HandleArena<V> {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            free_list: Vec::new(),
            len: 0,
        }
    }

    pub fn insert(&mut self, value: V) -> Handle<V> {
        let index = if let Some((pos, _)) = self
            .free_list
            .iter()
            .enumerate()
            .min_by_key(|(_, idx)| **idx)
        {
            let reused = self.free_list.swap_remove(pos);
            let entry = &mut self.entries[reused as usize];
            debug_assert!(entry.value.is_none());
            entry.value = Some(value);
            reused
        } else {
            let idx = u32::try_from(self.entries.len()).expect("HandleArena slot overflow");
            assert!(idx != u32::MAX, "HandleArena reached u32::MAX");
            self.entries.push(ArenaEntry {
                generation: 1,
                value: Some(value),
            });
            idx
        };
        self.len += 1;
        Handle::new(index, self.entries[index as usize].generation)
    }

    pub fn get(&self, handle: Handle<V>) -> Option<&V> {
        if !handle.is_valid() {
            return None;
        }
        let entry = self.entries.get(handle.index as usize)?;
        if entry.generation == handle.generation {
            entry.value.as_ref()
        } else {
            None
        }
    }

    pub fn get_mut(&mut self, handle: Handle<V>) -> Option<&mut V> {
        if !handle.is_valid() {
            return None;
        }
        let entry = self.entries.get_mut(handle.index as usize)?;
        if entry.generation == handle.generation {
            entry.value.as_mut()
        } else {
            None
        }
    }

    pub fn remove(&mut self, handle: Handle<V>) -> Option<V> {
        if !handle.is_valid() {
            return None;
        }
        let entry = self.entries.get_mut(handle.index as usize)?;
        if entry.generation != handle.generation {
            return None;
        }
        let value = entry.value.take()?;
        entry.generation = entry.generation.wrapping_add(1).max(1);
        self.free_list.push(handle.index);
        self.len -= 1;
        Some(value)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = (Handle<V>, &V)> + '_ {
        self.entries.iter().enumerate().filter_map(|(idx, entry)| {
            entry
                .value
                .as_ref()
                .map(|v| (Handle::new(idx as u32, entry.generation), v))
        })
    }
}
