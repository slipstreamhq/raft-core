# `raft-core`

> [!WARNING]
> **NB: Beta software — use with caution.** This crate is in beta and under active development; public APIs and interfaces may change without further notice prior to `1.0`.

Pure-Rust, runtime-agnostic, **`#![no_std]` + `alloc`**, **zero-dependency** sans-IO **Raft consensus engine** generic over any deterministic [`StateMachine`] and node identifier type.

`#![forbid(unsafe_code)]` · Zero dependencies · Deterministic sans-IO state machine ready for Glommio `io_uring`, Tokio, `smol`, embedded targets, deterministic simulation (DST), and Stateright exhaustive model checking.

---

## Features

- **Generic `StateMachine<N>` trait:** Plug in any replicated state machine (KV store, lock service, virtual-tablet topology directory, distributed queue) with typed `Command`, `Effect`, and `Snapshot` payloads.
- **Complete Raft safety invariants:**
  - Randomized election timeouts with deterministic internal PRNG (no ambient entropy or OS clocks).
  - Raft Figure 8 safety: newly elected leaders append a current-term `Noop` barrier and only advance `commit_index` for entries replicated on a quorum in `current_term`.
  - Bounded `AppendEntries` replication batches (`MAX_RAFT_ENTRIES_PER_FRAME = 64`) with fast conflict term-backtracking.
  - Explicit `RaftAction::PersistState` ordering signal so transport drivers durably `fdatasync` term/vote/log/snapshot before transmitting outbound RPCs.
- **Log compaction & `InstallSnapshot`:** Automatic threshold-based or manual `compact_log()` snapshots, automatic fallback to `SendInstallSnapshot` for lagging peers, and first-class non-voting learner bootstrap (`RaftNode::new_learner` / `from_persistent_learner`).
- **Ongaro §4.1 single-server membership reconfiguration:** `propose_add_voter` and `propose_remove_voter` with single-uncommitted-change enforcement, last-voter removal protection, and automatic leader self-stepdown when removing the current leader.

---

## Quick Start

```rust
use raft_core::{Instant, RaftConfig, RaftNode, StateMachine};

#[derive(Clone, Default)]
struct CounterSm(u64);

impl StateMachine<u64> for CounterSm {
    type Command = u64;
    type Effect = u64;
    type Snapshot = u64;

    fn apply(&mut self, cmd: &u64) -> alloc::vec::Vec<u64> {
        self.0 = self.0.saturating_add(*cmd);
        alloc::vec![self.0]
    }

    fn snapshot(&self) -> u64 {
        self.0
    }

    fn restore(&mut self, snap: &u64) {
        self.0 = *snap;
    }
}

let mut node = RaftNode::new(
    1u64,
    alloc::vec![1, 2, 3],
    RaftConfig::default(),
    CounterSm::default(),
    Instant::ZERO,
);
let _actions = node.tick(Instant::from_millis(600));
```

---

## Verification

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```

Includes unit tests covering 3-node leader election, log replication & conflict backtracking, Raft Figure 8 commit safety, log compaction & `InstallSnapshot`, fresh learner catch-up, Ongaro §4.1 `AddVoter` / `RemoveVoter` + leader self-stepdown, and an exhaustive **Stateright BFS** model verifying Election Safety, Log Matching, State Machine Agreement, and Crash-Restart Safety.

---

## License

Dual-licensed under either [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at your option.
