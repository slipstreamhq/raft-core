//! Pure-Rust, runtime-agnostic `#![no_std]` + `alloc` sans-IO symmetric Raft
//! consensus state machine.
//!
//! Generic over any deterministic [`StateMachine`] and ordered node identifier
//! type `N`. Implements:
//! - Randomized election timeouts using a deterministic internal PRNG (no ambient
//!   clocks or OS entropy).
//! - Raft Figure 8 safety: newly elected leaders append a current-term `Noop`
//!   barrier and only advance `commit_index` for entries replicated on a voting
//!   quorum in `current_term`.
//! - Bounded `AppendEntries` replication batches ([`MAX_RAFT_ENTRIES_PER_FRAME`])
//!   with fast conflict term-backtracking.
//! - Explicit [`RaftAction::PersistState`] barriers so transport drivers durably
//!   flush term, vote, snapshot, and log state before transmitting outbound RPCs.
//! - Log compaction ([`RaftNode::compact_log`]), `InstallSnapshot` catch-up, and
//!   non-voting learner bootstrap ([`RaftNode::new_learner`]).
//! - Ongaro §4.1 single-server membership reconfiguration
//!   ([`RaftNode::propose_add_voter`] and [`RaftNode::propose_remove_voter`]) with
//!   automatic leader self-stepdown upon self-removal.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![cfg_attr(doc, deny(rustdoc::broken_intra_doc_links))]

extern crate alloc;
#[cfg(test)]
extern crate std;

use alloc::{
    collections::{BTreeMap, BTreeSet},
    vec::Vec,
};
use core::{fmt, time::Duration};

/// Hard maximum number of [`LogEntry`] records carried in one `AppendEntries` frame.
pub const MAX_RAFT_ENTRIES_PER_FRAME: usize = 64;

/// Monotonic nanosecond timestamp for deterministic `#![no_std]` execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Instant(pub u64);

impl Instant {
    /// Zero instant at epoch start.
    pub const ZERO: Self = Self(0);

    /// Constructs an [`Instant`] from nanoseconds.
    #[inline]
    #[must_use]
    pub const fn from_nanos(nanos: u64) -> Self {
        Self(nanos)
    }

    /// Constructs an [`Instant`] from milliseconds.
    #[inline]
    #[must_use]
    pub const fn from_millis(millis: u64) -> Self {
        Self(millis.saturating_mul(1_000_000))
    }

    /// Returns the raw nanosecond value.
    #[inline]
    #[must_use]
    pub const fn as_nanos(self) -> u64 {
        self.0
    }

    /// Advances this instant by `duration`, saturating at `u64::MAX` nanoseconds.
    #[inline]
    #[must_use]
    pub fn saturating_add(self, duration: Duration) -> Self {
        let add = u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        Self(self.0.saturating_add(add))
    }

    /// Returns the elapsed [`Duration`] since `earlier`, or [`Duration::ZERO`] if
    /// `earlier` is after `self`.
    #[inline]
    #[must_use]
    pub const fn saturating_duration_since(self, earlier: Self) -> Duration {
        Duration::from_nanos(self.0.saturating_sub(earlier.0))
    }
}

/// Deterministic PRNG seed helper for Raft node identifier types.
pub trait NodeKey: Copy + Ord {
    /// Returns a 64-bit mixing value used to seed deterministic election jitter.
    fn seed_u64(self) -> u64;
}

impl NodeKey for u32 {
    #[inline]
    fn seed_u64(self) -> u64 {
        u64::from(self)
    }
}

impl NodeKey for u64 {
    #[inline]
    fn seed_u64(self) -> u64 {
        self
    }
}

impl NodeKey for usize {
    #[inline]
    fn seed_u64(self) -> u64 {
        self as u64
    }
}

/// Configuration for [`RaftNode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RaftConfig {
    /// Minimum randomized election timeout before a follower starts an election.
    pub election_timeout_min: Duration,
    /// Maximum randomized election timeout before a follower starts an election.
    pub election_timeout_max: Duration,
    /// Periodic leader `AppendEntries` heartbeat interval (`< election_timeout_min`).
    pub heartbeat_interval: Duration,
    /// Maximum log entries sent in a single `AppendEntries` RPC (`<= MAX_RAFT_ENTRIES_PER_FRAME`).
    pub max_entries_per_rpc: usize,
    /// Number of applied log entries triggering automatic log compaction into a snapshot
    /// (`0` disables automatic compaction; default `512`).
    pub snapshot_threshold: usize,
}

impl Default for RaftConfig {
    fn default() -> Self {
        Self {
            election_timeout_min: Duration::from_millis(250),
            election_timeout_max: Duration::from_millis(500),
            heartbeat_interval: Duration::from_millis(75),
            max_entries_per_rpc: MAX_RAFT_ENTRIES_PER_FRAME,
            snapshot_threshold: 512,
        }
    }
}

/// Role of a Raft consensus node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RaftRole {
    /// Passive voter or learner following the elected leader.
    Follower,
    /// Voter actively requesting quorum votes for a new term.
    Candidate,
    /// Elected quorum leader proposing and replicating log entries.
    Leader,
}

/// Payload stored inside a replicated [`LogEntry`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EntryPayload<C, N = u64> {
    /// Leader barrier entry appended on election to advance `commit_index` (Raft Figure 8).
    Noop,
    /// Application-defined state machine command.
    Command(C),
    /// Ongaro §4.1 single-server membership change adding `N` as a quorum voter.
    AddVoter(N),
    /// Ongaro §4.1 single-server membership change removing `N` from the quorum.
    RemoveVoter(N),
}

/// Single replicated entry in the Raft log.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LogEntry<C, N = u64> {
    /// Election term when the leader created this entry.
    pub term: u64,
    /// Monotonic 1-based log index.
    pub index: u64,
    /// Replicated entry payload.
    pub payload: EntryPayload<C, N>,
}

/// Compacted point-in-time snapshot of a replicated [`StateMachine`] and voter quorum.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RaftSnapshot<S, N = u64> {
    /// Highest 1-based log index covered by this snapshot.
    pub last_included_index: u64,
    /// Election term of the entry at `last_included_index`.
    pub last_included_term: u64,
    /// Committed sorted Raft voting quorum at `last_included_index`.
    pub voters: Vec<N>,
    /// Application state machine snapshot payload.
    pub data: S,
}

/// Durable Raft state that MUST be persisted (`fdatasync`) before emitting outbound RPCs.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PersistentState<C, S, N = u64> {
    /// Latest election term this node has observed (monotonic).
    pub current_term: u64,
    /// Candidate that received this node's vote in `current_term`, if any.
    pub voted_for: Option<N>,
    /// Latest compacted Raft snapshot, if log compaction or `InstallSnapshot` occurred.
    pub snapshot: Option<RaftSnapshot<S, N>>,
    /// Replicated log suffix starting at `base_index + 1`.
    pub log: Vec<LogEntry<C, N>>,
}

impl<C, S, N> Default for PersistentState<C, S, N> {
    fn default() -> Self {
        Self {
            current_term: 0,
            voted_for: None,
            snapshot: None,
            log: Vec::new(),
        }
    }
}

/// Deterministic application state machine replicated by [`RaftNode`].
pub trait StateMachine<N: Copy + Ord = u64> {
    /// Replicated command type applied in log order.
    type Command: Clone;
    /// Deterministic side-effect emitted when a command is applied.
    type Effect;
    /// Self-contained snapshot payload used for log compaction and `InstallSnapshot`.
    type Snapshot: Clone;

    /// Deterministically applies a committed command, returning zero or more effects.
    fn apply(&mut self, command: &Self::Command) -> Vec<Self::Effect>;

    /// Captures a complete snapshot of the current state machine state.
    fn snapshot(&self) -> Self::Snapshot;

    /// Replaces the entire state machine state from an authoritative snapshot.
    fn restore(&mut self, snapshot: &Self::Snapshot);

    /// Returns optional non-voting learner peer IDs that should also receive
    /// leader replication heartbeats and `InstallSnapshot` catch-up streams.
    fn replication_peers(&self) -> Vec<N> {
        Vec::new()
    }
}

/// Side-effect returned by [`RaftNode`] for the transport/storage driver to execute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RaftAction<C, E, S, N = u64> {
    /// Persist [`RaftNode::persistent_state`] durably BEFORE transmitting subsequent RPCs.
    PersistState,
    /// Send `RequestVote` to voter `to`.
    SendRequestVote {
        /// Target voter node.
        to: N,
        /// Candidate's current term.
        term: u64,
        /// Candidate's node ID.
        candidate_id: N,
        /// Index of candidate's last log entry (`0` if empty).
        last_log_index: u64,
        /// Term of candidate's last log entry (`0` if empty).
        last_log_term: u64,
    },
    /// Send `RequestVoteResp` to candidate `to`.
    SendRequestVoteResp {
        /// Target candidate node.
        to: N,
        /// Responder's current term.
        term: u64,
        /// `true` if vote was granted.
        vote_granted: bool,
    },
    /// Send `AppendEntries` heartbeat or log replication batch to follower `to`.
    SendAppendEntries {
        /// Target follower node.
        to: N,
        /// Leader's current term.
        term: u64,
        /// Leader's node ID.
        leader_id: N,
        /// Log index immediately preceding `entries`.
        prev_log_index: u64,
        /// Log term at `prev_log_index` (`0` if `prev_log_index == 0`).
        prev_log_term: u64,
        /// Bounded slice of entries to replicate.
        entries: Vec<LogEntry<C, N>>,
        /// Leader's current `commit_index`.
        leader_commit: u64,
    },
    /// Send `AppendEntriesResp` back to leader `to`.
    SendAppendEntriesResp {
        /// Target leader node.
        to: N,
        /// Responder's current term.
        term: u64,
        /// `true` if follower's log matched `(prev_log_index, prev_log_term)`.
        success: bool,
        /// Highest log index known to match on this follower (or backtrack hint on mismatch).
        match_index: u64,
    },
    /// Send a full compacted [`RaftSnapshot`] to a lagging or newly joined follower `to`.
    SendInstallSnapshot {
        /// Target follower node.
        to: N,
        /// Leader's current term.
        term: u64,
        /// Leader's node ID.
        leader_id: N,
        /// Complete committed state snapshot.
        snapshot: RaftSnapshot<S, N>,
    },
    /// Send `InstallSnapshotResp` back to leader `to`.
    SendInstallSnapshotResp {
        /// Target leader node.
        to: N,
        /// Responder's current term.
        term: u64,
        /// `true` if snapshot was installed or already superseded locally.
        success: bool,
        /// Highest log index now matched on this follower.
        match_index: u64,
    },
    /// Signals that an inbound `InstallSnapshot` replaced the local state machine.
    SnapshotInstalled,
    /// Committed application effect produced by [`StateMachine::apply`] at `log_index`.
    ApplyEffect {
        /// Committed 1-based Raft log index.
        log_index: u64,
        /// Deterministic effect emitted by the state machine.
        effect: E,
    },
    /// Committed Ongaro §4.1 membership reconfiguration updated the active voting quorum.
    VotersUpdated {
        /// Committed 1-based Raft log index.
        log_index: u64,
        /// New sorted Raft voting quorum.
        voters: Vec<N>,
    },
    /// Notifies the local driver that leadership or role changed.
    LeadershipChanged {
        /// New role of the local node.
        role: RaftRole,
        /// Current known leader ID, if any.
        leader_id: Option<N>,
        /// Current election term.
        term: u64,
    },
}

/// Convenience alias for [`RaftAction`] specialized to a [`StateMachine`] and node ID `N`.
pub type NodeAction<SM, N> = RaftAction<
    <SM as StateMachine<N>>::Command,
    <SM as StateMachine<N>>::Effect,
    <SM as StateMachine<N>>::Snapshot,
    N,
>;

/// Result returned by [`RaftNode::propose`] and voter-reconfiguration methods.
pub type ProposeResult<SM, N> = Result<(u64, Vec<NodeAction<SM, N>>), Option<N>>;

/// Pure `#![no_std]` sans-IO symmetric Raft consensus node generic over [`StateMachine`].
pub struct RaftNode<SM: StateMachine<N>, N: Copy + Ord = u64> {
    local_node: N,
    base_voters: Vec<N>,
    voters: Vec<N>,
    config: RaftConfig,
    current_term: u64,
    voted_for: Option<N>,
    base_index: u64,
    base_term: u64,
    snapshot: Option<RaftSnapshot<SM::Snapshot, N>>,
    log: Vec<LogEntry<SM::Command, N>>,
    commit_index: u64,
    last_applied: u64,
    role: RaftRole,
    leader_id: Option<N>,
    votes_received: BTreeSet<N>,
    next_index: BTreeMap<N, u64>,
    match_index: BTreeMap<N, u64>,
    election_deadline: Instant,
    heartbeat_due: Instant,
    rng_state: u64,
    state_machine: SM,
    awaiting_snapshot: bool,
}

impl<SM: StateMachine<N> + Clone, N: Copy + Ord> Clone for RaftNode<SM, N> {
    fn clone(&self) -> Self {
        Self {
            local_node: self.local_node,
            base_voters: self.base_voters.clone(),
            voters: self.voters.clone(),
            config: self.config,
            current_term: self.current_term,
            voted_for: self.voted_for,
            base_index: self.base_index,
            base_term: self.base_term,
            snapshot: self.snapshot.clone(),
            log: self.log.clone(),
            commit_index: self.commit_index,
            last_applied: self.last_applied,
            role: self.role,
            leader_id: self.leader_id,
            votes_received: self.votes_received.clone(),
            next_index: self.next_index.clone(),
            match_index: self.match_index.clone(),
            election_deadline: self.election_deadline,
            heartbeat_due: self.heartbeat_due,
            rng_state: self.rng_state,
            state_machine: self.state_machine.clone(),
            awaiting_snapshot: self.awaiting_snapshot,
        }
    }
}

impl<SM: StateMachine<N>, N: Copy + Ord + fmt::Debug> fmt::Debug for RaftNode<SM, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RaftNode")
            .field("local_node", &self.local_node)
            .field("role", &self.role)
            .field("term", &self.current_term)
            .field("leader_id", &self.leader_id)
            .field("base_index", &self.base_index)
            .field("commit_index", &self.commit_index)
            .field("log_len", &self.log.len())
            .field("voters", &self.voters)
            .finish()
    }
}

impl<SM: StateMachine<N>, N: NodeKey> RaftNode<SM, N> {
    /// Constructs a fresh [`RaftNode`] with an empty log, seeding its PRNG from `(local_node, 0)`.
    #[must_use]
    pub fn new(
        local_node: N,
        voters: Vec<N>,
        config: RaftConfig,
        state_machine: SM,
        now: Instant,
    ) -> Self {
        Self::from_persistent(
            local_node,
            voters,
            config,
            state_machine,
            PersistentState::default(),
            now,
        )
    }

    /// Constructs a fresh non-voting learner [`RaftNode`] joining an existing Raft cluster.
    ///
    /// A learner never initiates elections or casts votes until promoted via
    /// [`RaftNode::propose_add_voter`], and requires an authoritative `InstallSnapshot`
    /// from the cluster leader before applying subsequent log entries.
    #[must_use]
    pub fn new_learner(local_node: N, config: RaftConfig, state_machine: SM, now: Instant) -> Self {
        Self::from_persistent_learner(
            local_node,
            config,
            state_machine,
            PersistentState::default(),
            now,
        )
    }

    /// Reconstructs a [`RaftNode`] from durably persisted [`PersistentState`].
    #[must_use]
    pub fn from_persistent(
        local_node: N,
        voters: Vec<N>,
        config: RaftConfig,
        state_machine: SM,
        persisted: PersistentState<SM::Command, SM::Snapshot, N>,
        now: Instant,
    ) -> Self {
        let seed = default_seed(local_node.seed_u64(), persisted.current_term);
        Self::from_persistent_with_seed(
            local_node,
            voters,
            config,
            state_machine,
            persisted,
            now,
            seed,
        )
    }

    /// Reconstructs a learner/joining [`RaftNode`] from durably persisted [`PersistentState`].
    ///
    /// If `persisted.snapshot` is already present, the node resumes seamlessly with its
    /// recovered voter set and state machine; otherwise it remains in `awaiting_snapshot`
    /// mode until the leader installs a snapshot.
    #[must_use]
    pub fn from_persistent_learner(
        local_node: N,
        config: RaftConfig,
        state_machine: SM,
        persisted: PersistentState<SM::Command, SM::Snapshot, N>,
        now: Instant,
    ) -> Self {
        let seed = default_seed(local_node.seed_u64(), persisted.current_term);
        Self::from_persistent_learner_with_seed(
            local_node,
            config,
            state_machine,
            persisted,
            now,
            seed,
        )
    }
}

#[inline]
fn default_seed(node_seed: u64, term: u64) -> u64 {
    (node_seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ term.wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ 0x94d0_49bb_1331_11eb)
        .max(1)
}

impl<SM: StateMachine<N>, N: Copy + Ord> RaftNode<SM, N> {
    /// Reconstructs a [`RaftNode`] from persisted state with an explicit PRNG `rng_seed`.
    #[must_use]
    pub fn from_persistent_with_seed(
        local_node: N,
        voters: Vec<N>,
        config: RaftConfig,
        state_machine: SM,
        persisted: PersistentState<SM::Command, SM::Snapshot, N>,
        now: Instant,
        rng_seed: u64,
    ) -> Self {
        Self::from_persistent_inner(
            local_node,
            voters,
            config,
            state_machine,
            persisted,
            now,
            rng_seed,
            true,
        )
    }

    /// Reconstructs a learner [`RaftNode`] from persisted state with an explicit PRNG `rng_seed`.
    #[must_use]
    pub fn from_persistent_learner_with_seed(
        local_node: N,
        config: RaftConfig,
        state_machine: SM,
        persisted: PersistentState<SM::Command, SM::Snapshot, N>,
        now: Instant,
        rng_seed: u64,
    ) -> Self {
        let awaiting_snapshot = persisted.snapshot.is_none();
        let mut node = Self::from_persistent_inner(
            local_node,
            Vec::new(),
            config,
            state_machine,
            persisted,
            now,
            rng_seed,
            false,
        );
        node.awaiting_snapshot = awaiting_snapshot;
        node
    }

    #[allow(clippy::too_many_arguments)]
    fn from_persistent_inner(
        local_node: N,
        mut voters: Vec<N>,
        mut config: RaftConfig,
        mut state_machine: SM,
        persisted: PersistentState<SM::Command, SM::Snapshot, N>,
        now: Instant,
        rng_seed: u64,
        default_self_voter: bool,
    ) -> Self {
        if default_self_voter && voters.is_empty() {
            voters.push(local_node);
        }
        voters.sort();
        voters.dedup();

        if config.heartbeat_interval.is_zero() {
            config.heartbeat_interval = Duration::from_millis(50);
        }
        if config.election_timeout_min <= config.heartbeat_interval {
            config.election_timeout_min = config.heartbeat_interval.saturating_mul(3);
        }
        if config.election_timeout_max < config.election_timeout_min {
            config.election_timeout_max = config.election_timeout_min.saturating_mul(2);
        }
        config.max_entries_per_rpc = config
            .max_entries_per_rpc
            .clamp(1, MAX_RAFT_ENTRIES_PER_FRAME);

        let (base_index, base_term, base_voters) = match &persisted.snapshot {
            Some(snap) => {
                let mut sv = snap.voters.clone();
                sv.sort();
                sv.dedup();
                state_machine.restore(&snap.data);
                (snap.last_included_index, snap.last_included_term, sv)
            }
            None => (0, 0, voters),
        };

        let mut node = Self {
            local_node,
            voters: base_voters.clone(),
            base_voters,
            config,
            current_term: persisted.current_term,
            voted_for: persisted.voted_for,
            base_index,
            base_term,
            snapshot: persisted.snapshot,
            log: persisted.log,
            commit_index: base_index,
            last_applied: base_index,
            role: RaftRole::Follower,
            leader_id: None,
            votes_received: BTreeSet::new(),
            next_index: BTreeMap::new(),
            match_index: BTreeMap::new(),
            election_deadline: now,
            heartbeat_due: now,
            rng_state: rng_seed.max(1),
            state_machine,
            awaiting_snapshot: false,
        };
        node.recompute_voters();
        node.reset_election_deadline(now);
        node
    }

    /// Returns `true` if this node is currently in the active Raft voting quorum.
    #[inline]
    #[must_use]
    pub fn is_voter(&self) -> bool {
        self.voters.contains(&self.local_node)
    }

    /// Returns `true` if this node joined as a fresh learner and has not yet received
    /// its initial authoritative `InstallSnapshot` from the cluster leader.
    #[inline]
    #[must_use]
    pub const fn is_awaiting_snapshot(&self) -> bool {
        self.awaiting_snapshot
    }

    /// Returns this node's identifier.
    #[inline]
    #[must_use]
    pub const fn local_node(&self) -> N {
        self.local_node
    }

    /// Returns the sorted voting quorum list.
    #[inline]
    #[must_use]
    pub fn voters(&self) -> &[N] {
        &self.voters
    }

    /// Returns the sanitized Raft configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> RaftConfig {
        self.config
    }

    /// Returns the current Raft role.
    #[inline]
    #[must_use]
    pub const fn role(&self) -> RaftRole {
        self.role
    }

    /// Returns `true` if this node is currently the elected quorum leader.
    #[inline]
    #[must_use]
    pub const fn is_leader(&self) -> bool {
        matches!(self.role, RaftRole::Leader)
    }

    /// Returns the current known leader identifier, if any.
    #[inline]
    #[must_use]
    pub const fn leader_id(&self) -> Option<N> {
        self.leader_id
    }

    /// Returns the current election term.
    #[inline]
    #[must_use]
    pub const fn current_term(&self) -> u64 {
        self.current_term
    }

    /// Returns the highest committed 1-based log index.
    #[inline]
    #[must_use]
    pub const fn commit_index(&self) -> u64 {
        self.commit_index
    }

    /// Returns the highest applied 1-based log index.
    #[inline]
    #[must_use]
    pub const fn last_applied(&self) -> u64 {
        self.last_applied
    }

    /// Returns the index of the last log entry (`base_index` if the log is empty).
    #[inline]
    #[must_use]
    pub fn last_log_index(&self) -> u64 {
        self.log.last().map_or(self.base_index, |e| e.index)
    }

    /// Returns the term of the last log entry (`base_term` if the log is empty).
    #[inline]
    #[must_use]
    pub fn last_log_term(&self) -> u64 {
        self.log.last().map_or(self.base_term, |e| e.term)
    }

    /// Returns the log index covered by the latest compacted snapshot (`0` if none).
    #[inline]
    #[must_use]
    pub const fn snapshot_index(&self) -> u64 {
        self.base_index
    }

    /// Returns the number of uncompacted log entries retained in memory.
    #[inline]
    #[must_use]
    pub fn log_len(&self) -> usize {
        self.log.len()
    }

    /// Returns the highest known replicated log index for `peer` on the current leader (`0` if unknown).
    #[inline]
    #[must_use]
    pub fn peer_match_index(&self, peer: N) -> u64 {
        self.match_index.get(&peer).copied().unwrap_or(0)
    }

    /// Returns a reference to the leader's per-peer replicated `match_index` map.
    #[inline]
    #[must_use]
    pub fn match_indices(&self) -> &BTreeMap<N, u64> {
        &self.match_index
    }

    /// Returns a reference to the latest compacted [`RaftSnapshot`], if any.
    #[inline]
    #[must_use]
    pub const fn snapshot(&self) -> Option<&RaftSnapshot<SM::Snapshot, N>> {
        self.snapshot.as_ref()
    }

    /// Returns a reference to the replicated [`StateMachine`].
    #[inline]
    #[must_use]
    pub const fn state_machine(&self) -> &SM {
        &self.state_machine
    }

    /// Returns a mutable reference to the replicated [`StateMachine`].
    #[inline]
    pub fn state_machine_mut(&mut self) -> &mut SM {
        &mut self.state_machine
    }

    /// Clones the durable [`PersistentState`] for atomic disk persistence.
    #[must_use]
    pub fn persistent_state(&self) -> PersistentState<SM::Command, SM::Snapshot, N> {
        PersistentState {
            current_term: self.current_term,
            voted_for: self.voted_for,
            snapshot: self.snapshot.clone(),
            log: self.log.clone(),
        }
    }

    /// Compacts all applied log entries up through [`Self::last_applied`] into a
    /// [`RaftSnapshot`] and drops the compacted prefix from memory.
    ///
    /// Returns `true` if a new snapshot was taken (caller should persist state).
    pub fn compact_log(&mut self) -> bool {
        if self.last_applied <= self.base_index {
            return false;
        }
        let Some(snap_term) = self.term_at(self.last_applied) else {
            return false;
        };
        let committed_voters = self.voters_up_to(self.last_applied);
        let snap = RaftSnapshot {
            last_included_index: self.last_applied,
            last_included_term: snap_term,
            voters: committed_voters.clone(),
            data: self.state_machine.snapshot(),
        };
        let drop_count = (self.last_applied - self.base_index) as usize;
        if drop_count >= self.log.len() {
            self.log.clear();
        } else {
            self.log.drain(..drop_count);
        }
        self.base_index = self.last_applied;
        self.base_term = snap_term;
        self.base_voters = committed_voters;
        self.snapshot = Some(snap);
        self.recompute_voters();
        true
    }

    /// Advances election timers and leader heartbeats at monotonic timestamp `now`.
    pub fn tick(&mut self, now: Instant) -> Vec<NodeAction<SM, N>> {
        let mut actions = Vec::new();
        match self.role {
            RaftRole::Follower | RaftRole::Candidate => {
                if self.voters.contains(&self.local_node) && now >= self.election_deadline {
                    self.start_election(now, &mut actions);
                }
            }
            RaftRole::Leader => {
                if now >= self.heartbeat_due {
                    self.heartbeat_due = now.saturating_add(self.config.heartbeat_interval);
                    self.broadcast_append_entries(&mut actions);
                }
            }
        }
        actions
    }

    /// Proposes an application state-machine command on the Raft leader.
    ///
    /// Returns `Ok((log_index, actions))` on the leader, or `Err(leader_hint)` if
    /// this node is not currently the leader.
    pub fn propose(&mut self, command: SM::Command, now: Instant) -> ProposeResult<SM, N> {
        self.propose_payload(EntryPayload::Command(command), now)
    }

    /// Proposes an Ongaro §4.1 single-server membership change adding `node` to the quorum.
    pub fn propose_add_voter(&mut self, node: N, now: Instant) -> ProposeResult<SM, N> {
        self.propose_payload(EntryPayload::AddVoter(node), now)
    }

    /// Proposes an Ongaro §4.1 single-server membership change removing `node` from the quorum.
    pub fn propose_remove_voter(&mut self, node: N, now: Instant) -> ProposeResult<SM, N> {
        self.propose_payload(EntryPayload::RemoveVoter(node), now)
    }

    /// Proposes a raw [`EntryPayload`] (`Noop`, `Command`, `AddVoter`, or `RemoveVoter`).
    ///
    /// Enforces Ongaro §4.1 single-server reconfiguration safety: at most one
    /// uncommitted `AddVoter`/`RemoveVoter` entry may exist in the log at a time,
    /// and removing the last remaining voter is rejected.
    pub fn propose_payload(
        &mut self,
        payload: EntryPayload<SM::Command, N>,
        now: Instant,
    ) -> ProposeResult<SM, N> {
        if self.role != RaftRole::Leader {
            return Err(self.leader_id);
        }
        if matches!(
            payload,
            EntryPayload::AddVoter(_) | EntryPayload::RemoveVoter(_)
        ) {
            if self.has_uncommitted_config_change() {
                return Err(Some(self.local_node));
            }
            if let EntryPayload::RemoveVoter(node_id) = payload
                && self.voters.len() <= 1
                && self.voters.contains(&node_id)
            {
                return Err(Some(self.local_node));
            }
        }

        let is_config_change = matches!(
            payload,
            EntryPayload::AddVoter(_) | EntryPayload::RemoveVoter(_)
        );
        let added_voter = match payload {
            EntryPayload::AddVoter(node_id) => Some(node_id),
            _ => None,
        };

        let mut actions = Vec::new();
        let idx = self.last_log_index().saturating_add(1);
        self.log.push(LogEntry {
            term: self.current_term,
            index: idx,
            payload,
        });
        if is_config_change {
            self.recompute_voters();
            if let Some(node_id) = added_voter
                && node_id != self.local_node
            {
                self.next_index.entry(node_id).or_insert(idx);
                self.match_index.entry(node_id).or_insert(0);
            }
        }
        self.match_index.insert(self.local_node, idx);
        self.next_index
            .insert(self.local_node, idx.saturating_add(1));
        actions.push(RaftAction::PersistState);
        self.advance_leader_commit(&mut actions);
        self.heartbeat_due = now.saturating_add(self.config.heartbeat_interval);
        self.broadcast_append_entries(&mut actions);
        Ok((idx, actions))
    }

    /// Handles an incoming `RequestVote` RPC from `candidate_id`.
    pub fn on_request_vote(
        &mut self,
        term: u64,
        candidate_id: N,
        last_log_index: u64,
        last_log_term: u64,
        now: Instant,
    ) -> Vec<NodeAction<SM, N>> {
        let mut actions = Vec::new();
        let mut persisted = false;

        if term > self.current_term {
            self.step_down(term, None, &mut actions);
            persisted = true;
        }

        let vote_granted = if term < self.current_term
            || self.awaiting_snapshot
            || !self.voters.contains(&self.local_node)
        {
            false
        } else {
            let can_vote = self.voted_for.is_none() || self.voted_for == Some(candidate_id);
            let up_to_date = last_log_term > self.last_log_term()
                || (last_log_term == self.last_log_term()
                    && last_log_index >= self.last_log_index());
            if can_vote && up_to_date {
                if self.voted_for != Some(candidate_id) {
                    self.voted_for = Some(candidate_id);
                    persisted = true;
                }
                self.reset_election_deadline(now);
                true
            } else {
                false
            }
        };

        if persisted {
            actions.push(RaftAction::PersistState);
        }
        actions.push(RaftAction::SendRequestVoteResp {
            to: candidate_id,
            term: self.current_term,
            vote_granted,
        });
        actions
    }

    /// Handles an incoming `RequestVoteResp` RPC from `voter_id`.
    pub fn on_request_vote_resp(
        &mut self,
        voter_id: N,
        term: u64,
        vote_granted: bool,
        now: Instant,
    ) -> Vec<NodeAction<SM, N>> {
        let mut actions = Vec::new();
        if term > self.current_term {
            self.step_down(term, None, &mut actions);
            actions.push(RaftAction::PersistState);
            return actions;
        }
        if self.role != RaftRole::Candidate || term != self.current_term || !vote_granted {
            return actions;
        }
        if self.voters.contains(&voter_id) {
            self.votes_received.insert(voter_id);
        }
        if self.votes_received.len() > self.voters.len() / 2 {
            self.become_leader(now, &mut actions);
        }
        actions
    }

    /// Handles an incoming `AppendEntries` heartbeat or log replication RPC from `leader_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn on_append_entries(
        &mut self,
        term: u64,
        leader_id: N,
        prev_log_index: u64,
        prev_log_term: u64,
        entries: &[LogEntry<SM::Command, N>],
        leader_commit: u64,
        now: Instant,
    ) -> Vec<NodeAction<SM, N>> {
        let mut actions = Vec::new();
        if term < self.current_term {
            actions.push(RaftAction::SendAppendEntriesResp {
                to: leader_id,
                term: self.current_term,
                success: false,
                match_index: self.last_log_index(),
            });
            return actions;
        }

        let mut persisted = false;
        if term > self.current_term {
            self.step_down(term, Some(leader_id), &mut actions);
            persisted = true;
        } else {
            let changed = self.role != RaftRole::Follower || self.leader_id != Some(leader_id);
            self.role = RaftRole::Follower;
            self.leader_id = Some(leader_id);
            if changed {
                actions.push(RaftAction::LeadershipChanged {
                    role: self.role,
                    leader_id: self.leader_id,
                    term: self.current_term,
                });
            }
        }
        self.reset_election_deadline(now);

        if self.awaiting_snapshot {
            if persisted {
                actions.push(RaftAction::PersistState);
            }
            actions.push(RaftAction::SendAppendEntriesResp {
                to: leader_id,
                term: self.current_term,
                success: false,
                match_index: 0,
            });
            return actions;
        }

        if prev_log_index > self.base_index {
            let Some(local_term) = self.term_at(prev_log_index) else {
                if persisted {
                    actions.push(RaftAction::PersistState);
                }
                actions.push(RaftAction::SendAppendEntriesResp {
                    to: leader_id,
                    term: self.current_term,
                    success: false,
                    match_index: self.last_log_index(),
                });
                return actions;
            };
            if local_term != prev_log_term {
                let conflict_idx = self.first_index_of_term(local_term).saturating_sub(1);
                if persisted {
                    actions.push(RaftAction::PersistState);
                }
                actions.push(RaftAction::SendAppendEntriesResp {
                    to: leader_id,
                    term: self.current_term,
                    success: false,
                    match_index: conflict_idx.max(self.base_index),
                });
                return actions;
            }
        } else if prev_log_index == self.base_index && prev_log_term != self.base_term {
            if persisted {
                actions.push(RaftAction::PersistState);
            }
            actions.push(RaftAction::SendAppendEntriesResp {
                to: leader_id,
                term: self.current_term,
                success: false,
                match_index: self.base_index,
            });
            return actions;
        }

        let mut verified_match = prev_log_index.max(self.base_index);
        let mut config_changed = false;
        for (offset, entry) in entries.iter().take(MAX_RAFT_ENTRIES_PER_FRAME).enumerate() {
            let expected_idx = prev_log_index
                .saturating_add(1)
                .saturating_add(offset as u64);
            if entry.index != expected_idx {
                break;
            }
            if entry.index <= self.base_index {
                verified_match = self.base_index;
                continue;
            }
            if let Some(existing_term) = self.term_at(entry.index) {
                if existing_term != entry.term {
                    let keep_len = (entry.index - self.base_index - 1) as usize;
                    self.log.truncate(keep_len);
                    self.log.push(entry.clone());
                    persisted = true;
                    config_changed = true;
                }
                verified_match = entry.index;
            } else if entry.index == self.last_log_index().saturating_add(1) {
                let is_cfg = matches!(
                    entry.payload,
                    EntryPayload::AddVoter(_) | EntryPayload::RemoveVoter(_)
                );
                self.log.push(entry.clone());
                persisted = true;
                if is_cfg {
                    config_changed = true;
                }
                verified_match = entry.index;
            } else {
                break;
            }
        }

        if config_changed {
            self.recompute_voters();
        }

        if leader_commit > self.commit_index {
            let new_commit = leader_commit.min(verified_match);
            if new_commit > self.commit_index {
                self.commit_index = new_commit;
                self.apply_committed(&mut actions);
                if self.maybe_auto_compact() {
                    persisted = true;
                }
            }
        }

        if persisted {
            actions.push(RaftAction::PersistState);
        }

        actions.push(RaftAction::SendAppendEntriesResp {
            to: leader_id,
            term: self.current_term,
            success: true,
            match_index: verified_match,
        });
        actions
    }

    /// Handles an incoming `InstallSnapshot` RPC from `leader_id`.
    pub fn on_install_snapshot(
        &mut self,
        term: u64,
        leader_id: N,
        snapshot: RaftSnapshot<SM::Snapshot, N>,
        now: Instant,
    ) -> Vec<NodeAction<SM, N>> {
        let mut actions = Vec::new();
        if term < self.current_term {
            actions.push(RaftAction::SendInstallSnapshotResp {
                to: leader_id,
                term: self.current_term,
                success: false,
                match_index: self.last_log_index(),
            });
            return actions;
        }

        let mut persisted = false;
        if term > self.current_term {
            self.step_down(term, Some(leader_id), &mut actions);
            persisted = true;
        } else {
            let changed = self.role != RaftRole::Follower || self.leader_id != Some(leader_id);
            self.role = RaftRole::Follower;
            self.leader_id = Some(leader_id);
            if changed {
                actions.push(RaftAction::LeadershipChanged {
                    role: self.role,
                    leader_id: self.leader_id,
                    term: self.current_term,
                });
            }
        }
        self.reset_election_deadline(now);

        if snapshot.last_included_index <= self.commit_index || snapshot.voters.is_empty() {
            if persisted {
                actions.push(RaftAction::PersistState);
            }
            actions.push(RaftAction::SendInstallSnapshotResp {
                to: leader_id,
                term: self.current_term,
                success: !snapshot.voters.is_empty(),
                match_index: self.commit_index,
            });
            return actions;
        }

        let snap_idx = snapshot.last_included_index;
        let snap_term = snapshot.last_included_term;
        if self.term_at(snap_idx) == Some(snap_term) && snap_idx > self.base_index {
            let drop_count = (snap_idx - self.base_index) as usize;
            if drop_count >= self.log.len() {
                self.log.clear();
            } else {
                self.log.drain(..drop_count);
            }
        } else {
            self.log.clear();
        }

        let mut snap_voters = snapshot.voters.clone();
        snap_voters.sort();
        snap_voters.dedup();
        self.base_index = snap_idx;
        self.base_term = snap_term;
        self.base_voters = snap_voters;
        self.commit_index = snap_idx;
        self.last_applied = snap_idx;
        self.state_machine.restore(&snapshot.data);
        self.snapshot = Some(snapshot);
        self.awaiting_snapshot = false;
        self.recompute_voters();

        actions.push(RaftAction::PersistState);
        actions.push(RaftAction::SnapshotInstalled);
        actions.push(RaftAction::SendInstallSnapshotResp {
            to: leader_id,
            term: self.current_term,
            success: true,
            match_index: self.base_index,
        });
        actions
    }

    /// Handles an incoming `InstallSnapshotResp` RPC from `follower_id`.
    pub fn on_install_snapshot_resp(
        &mut self,
        follower_id: N,
        term: u64,
        success: bool,
        match_index: u64,
        now: Instant,
    ) -> Vec<NodeAction<SM, N>> {
        self.on_append_entries_resp(follower_id, term, success, match_index, now)
    }

    /// Handles an incoming `AppendEntriesResp` RPC from `follower_id`.
    pub fn on_append_entries_resp(
        &mut self,
        follower_id: N,
        term: u64,
        success: bool,
        match_index: u64,
        _now: Instant,
    ) -> Vec<NodeAction<SM, N>> {
        let mut actions = Vec::new();
        if term > self.current_term {
            self.step_down(term, None, &mut actions);
            actions.push(RaftAction::PersistState);
            return actions;
        }
        if self.role != RaftRole::Leader || term != self.current_term {
            return actions;
        }

        if success {
            let prev_match = self.match_index.get(&follower_id).copied().unwrap_or(0);
            if match_index > prev_match {
                self.match_index.insert(follower_id, match_index);
            }
            let new_next = match_index.saturating_add(1);
            let cur_next = self.next_index.get(&follower_id).copied().unwrap_or(1);
            if new_next > cur_next {
                self.next_index.insert(follower_id, new_next);
            }
            let prev_commit = self.commit_index;
            self.advance_leader_commit(&mut actions);
            if self.commit_index > prev_commit {
                self.broadcast_append_entries(&mut actions);
            } else if self
                .next_index
                .get(&follower_id)
                .copied()
                .unwrap_or(1)
                <= self.last_log_index()
            {
                self.send_append_entries_to(follower_id, &mut actions);
            }
        } else {
            let cur_next = self.next_index.get(&follower_id).copied().unwrap_or(1);
            if match_index == 0
                && cur_next <= 1
                && self.base_index == 0
                && self.last_applied > 0
                && self.compact_log()
            {
                actions.push(RaftAction::PersistState);
            }
            let hint_next = match_index
                .saturating_add(1)
                .min(cur_next.saturating_sub(1))
                .max(1);
            self.next_index.insert(follower_id, hint_next);
            self.send_append_entries_to(follower_id, &mut actions);
        }
        actions
    }

    fn start_election(&mut self, now: Instant, actions: &mut Vec<NodeAction<SM, N>>) {
        self.current_term = self.current_term.saturating_add(1);
        self.role = RaftRole::Candidate;
        self.leader_id = None;
        self.voted_for = Some(self.local_node);
        self.votes_received.clear();
        self.votes_received.insert(self.local_node);
        self.reset_election_deadline(now);
        actions.push(RaftAction::LeadershipChanged {
            role: self.role,
            leader_id: None,
            term: self.current_term,
        });

        if self.votes_received.len() > self.voters.len() / 2 {
            self.become_leader(now, actions);
            return;
        }

        actions.push(RaftAction::PersistState);
        let last_idx = self.last_log_index();
        let last_term = self.last_log_term();
        for &voter in &self.voters {
            if voter != self.local_node {
                actions.push(RaftAction::SendRequestVote {
                    to: voter,
                    term: self.current_term,
                    candidate_id: self.local_node,
                    last_log_index: last_idx,
                    last_log_term: last_term,
                });
            }
        }
    }

    fn become_leader(&mut self, now: Instant, actions: &mut Vec<NodeAction<SM, N>>) {
        self.role = RaftRole::Leader;
        self.leader_id = Some(self.local_node);
        let noop_idx = self.last_log_index().saturating_add(1);
        self.log.push(LogEntry {
            term: self.current_term,
            index: noop_idx,
            payload: EntryPayload::Noop,
        });
        self.next_index.clear();
        self.match_index.clear();
        for &voter in &self.voters {
            if voter == self.local_node {
                self.next_index.insert(voter, noop_idx.saturating_add(1));
                self.match_index.insert(voter, noop_idx);
            } else {
                self.next_index.insert(voter, noop_idx);
                self.match_index.insert(voter, 0);
            }
        }
        self.heartbeat_due = now.saturating_add(self.config.heartbeat_interval);
        actions.push(RaftAction::PersistState);
        actions.push(RaftAction::LeadershipChanged {
            role: self.role,
            leader_id: self.leader_id,
            term: self.current_term,
        });
        self.advance_leader_commit(actions);
        self.broadcast_append_entries(actions);
    }

    fn step_down(&mut self, new_term: u64, leader: Option<N>, actions: &mut Vec<NodeAction<SM, N>>) {
        let prev_role = self.role;
        let prev_leader = self.leader_id;
        self.current_term = new_term;
        self.voted_for = None;
        self.role = RaftRole::Follower;
        self.leader_id = leader;
        self.votes_received.clear();
        if prev_role != self.role || prev_leader != self.leader_id {
            actions.push(RaftAction::LeadershipChanged {
                role: self.role,
                leader_id: self.leader_id,
                term: self.current_term,
            });
        }
    }

    fn broadcast_append_entries(&self, actions: &mut Vec<NodeAction<SM, N>>) {
        let mut peers: BTreeSet<N> = self.voters.iter().copied().collect();
        for peer in self.state_machine.replication_peers() {
            peers.insert(peer);
        }
        peers.remove(&self.local_node);
        for peer in peers {
            self.send_append_entries_to(peer, actions);
        }
    }

    fn send_append_entries_to(&self, follower: N, actions: &mut Vec<NodeAction<SM, N>>) {
        let next_idx = self
            .next_index
            .get(&follower)
            .copied()
            .unwrap_or(1)
            .max(1);
        if next_idx <= self.base_index
            && let Some(ref snap) = self.snapshot
        {
            actions.push(RaftAction::SendInstallSnapshot {
                to: follower,
                term: self.current_term,
                leader_id: self.local_node,
                snapshot: snap.clone(),
            });
            return;
        }
        let prev_idx = next_idx.saturating_sub(1);
        let prev_term = self.term_at(prev_idx).unwrap_or(0);
        let start = next_idx
            .saturating_sub(self.base_index)
            .saturating_sub(1) as usize;
        let entries: Vec<LogEntry<SM::Command, N>> = if start < self.log.len() {
            let end = (start + self.config.max_entries_per_rpc).min(self.log.len());
            self.log[start..end].to_vec()
        } else {
            Vec::new()
        };
        actions.push(RaftAction::SendAppendEntries {
            to: follower,
            term: self.current_term,
            leader_id: self.local_node,
            prev_log_index: prev_idx,
            prev_log_term: prev_term,
            entries,
            leader_commit: self.commit_index,
        });
    }

    fn advance_leader_commit(&mut self, actions: &mut Vec<NodeAction<SM, N>>) {
        let quorum = self.voters.len() / 2 + 1;
        let last_idx = self.last_log_index();
        for candidate_idx in (self.commit_index.saturating_add(1)..=last_idx).rev() {
            if self.term_at(candidate_idx) != Some(self.current_term) {
                continue;
            }
            let replicated = self
                .voters
                .iter()
                .filter(|v| self.match_index.get(v).copied().unwrap_or(0) >= candidate_idx)
                .count();
            if replicated >= quorum {
                self.commit_index = candidate_idx;
                self.apply_committed(actions);
                if self.maybe_auto_compact() {
                    actions.push(RaftAction::PersistState);
                }
                break;
            }
        }
    }

    fn apply_committed(&mut self, actions: &mut Vec<NodeAction<SM, N>>) {
        let mut self_removed = false;
        while self.last_applied < self.commit_index {
            self.last_applied = self.last_applied.saturating_add(1);
            let idx = self.last_applied;
            if let Some(entry) = self.log_entry(idx).cloned() {
                match entry.payload {
                    EntryPayload::Noop => {}
                    EntryPayload::AddVoter(_) => {
                        let committed_voters = self.voters_up_to(idx);
                        actions.push(RaftAction::VotersUpdated {
                            log_index: idx,
                            voters: committed_voters,
                        });
                    }
                    EntryPayload::RemoveVoter(node_id) => {
                        let committed_voters = self.voters_up_to(idx);
                        actions.push(RaftAction::VotersUpdated {
                            log_index: idx,
                            voters: committed_voters,
                        });
                        if node_id == self.local_node && self.role == RaftRole::Leader {
                            self_removed = true;
                        }
                    }
                    EntryPayload::Command(ref cmd) => {
                        for effect in self.state_machine.apply(cmd) {
                            actions.push(RaftAction::ApplyEffect {
                                log_index: idx,
                                effect,
                            });
                        }
                    }
                }
            }
        }
        if self_removed {
            self.role = RaftRole::Follower;
            self.leader_id = None;
            self.votes_received.clear();
            actions.push(RaftAction::LeadershipChanged {
                role: self.role,
                leader_id: None,
                term: self.current_term,
            });
        }
    }

    fn maybe_auto_compact(&mut self) -> bool {
        self.config.snapshot_threshold > 0
            && self.log.len() >= self.config.snapshot_threshold
            && self.compact_log()
    }

    fn log_entry(&self, index: u64) -> Option<&LogEntry<SM::Command, N>> {
        if index <= self.base_index {
            return None;
        }
        let offset = (index - self.base_index - 1) as usize;
        self.log.get(offset)
    }

    fn term_at(&self, index: u64) -> Option<u64> {
        if index == self.base_index {
            return Some(self.base_term);
        }
        if index < self.base_index {
            return None;
        }
        let offset = (index - self.base_index - 1) as usize;
        self.log.get(offset).map(|e| e.term)
    }

    fn first_index_of_term(&self, term: u64) -> u64 {
        for e in &self.log {
            if e.term == term {
                return e.index;
            }
        }
        self.base_index.saturating_add(1)
    }

    fn has_uncommitted_config_change(&self) -> bool {
        self.log.iter().any(|e| {
            e.index > self.commit_index
                && matches!(
                    e.payload,
                    EntryPayload::AddVoter(_) | EntryPayload::RemoveVoter(_)
                )
        })
    }

    fn voters_up_to(&self, max_index: u64) -> Vec<N> {
        let mut set: BTreeSet<N> = self.base_voters.iter().copied().collect();
        for e in &self.log {
            if e.index > max_index {
                break;
            }
            match e.payload {
                EntryPayload::AddVoter(node_id) => {
                    set.insert(node_id);
                }
                EntryPayload::RemoveVoter(node_id) if set.len() > 1 => {
                    set.remove(&node_id);
                }
                _ => {}
            }
        }
        set.into_iter().collect()
    }

    fn recompute_voters(&mut self) {
        self.voters = self.voters_up_to(self.last_log_index());
    }

    fn reset_election_deadline(&mut self, now: Instant) {
        let min_ns = u64::try_from(self.config.election_timeout_min.as_nanos()).unwrap_or(u64::MAX);
        let max_ns = u64::try_from(self.config.election_timeout_max.as_nanos())
            .unwrap_or(u64::MAX)
            .max(min_ns);
        let span = max_ns.saturating_sub(min_ns);
        let jitter = if span == 0 {
            0
        } else {
            self.next_rand() % (span.saturating_add(1))
        };
        let timeout = Duration::from_nanos(min_ns.saturating_add(jitter));
        self.election_deadline = now.saturating_add(timeout);
    }

    fn next_rand(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x.max(1);
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{collections::VecDeque, vec};
    use stateright::{Checker, Model, Property};

    #[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
    struct KvSm {
        entries: BTreeMap<u32, u64>,
        learners: Vec<u64>,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    enum KvCmd {
        Put(u32, u64),
        RegisterLearner(u64),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct KvApplied {
        key: u32,
        value: u64,
    }

    #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    struct KvSnap {
        entries: Vec<(u32, u64)>,
        learners: Vec<u64>,
    }

    impl StateMachine<u64> for KvSm {
        type Command = KvCmd;
        type Effect = KvApplied;
        type Snapshot = KvSnap;

        fn apply(&mut self, cmd: &KvCmd) -> Vec<KvApplied> {
            match *cmd {
                KvCmd::Put(k, v) => {
                    self.entries.insert(k, v);
                    vec![KvApplied { key: k, value: v }]
                }
                KvCmd::RegisterLearner(id) => {
                    if !self.learners.contains(&id) {
                        self.learners.push(id);
                    }
                    Vec::new()
                }
            }
        }

        fn snapshot(&self) -> KvSnap {
            KvSnap {
                entries: self.entries.iter().map(|(&k, &v)| (k, v)).collect(),
                learners: self.learners.clone(),
            }
        }

        fn restore(&mut self, snap: &KvSnap) {
            self.entries = snap.entries.iter().copied().collect();
            self.learners = snap.learners.clone();
        }

        fn replication_peers(&self) -> Vec<u64> {
            self.learners.clone()
        }
    }

    type TestNode = RaftNode<KvSm, u64>;
    type TestAction = NodeAction<KvSm, u64>;

    fn deliver_all(nodes: &mut BTreeMap<u64, TestNode>, queue: &mut VecDeque<(u64, TestAction)>, now: Instant) {
        while let Some((from, action)) = queue.pop_front() {
            match action {
                RaftAction::SendRequestVote {
                    to,
                    term,
                    candidate_id,
                    last_log_index,
                    last_log_term,
                } => {
                    if let Some(target) = nodes.get_mut(&to) {
                        for a in target.on_request_vote(term, candidate_id, last_log_index, last_log_term, now) {
                            queue.push_back((to, a));
                        }
                    }
                }
                RaftAction::SendRequestVoteResp {
                    to,
                    term,
                    vote_granted,
                } => {
                    if let Some(target) = nodes.get_mut(&to) {
                        for a in target.on_request_vote_resp(from, term, vote_granted, now) {
                            queue.push_back((to, a));
                        }
                    }
                }
                RaftAction::SendAppendEntries {
                    to,
                    term,
                    leader_id,
                    prev_log_index,
                    prev_log_term,
                    entries,
                    leader_commit,
                } => {
                    if let Some(target) = nodes.get_mut(&to) {
                        for a in target.on_append_entries(
                            term,
                            leader_id,
                            prev_log_index,
                            prev_log_term,
                            &entries,
                            leader_commit,
                            now,
                        ) {
                            queue.push_back((to, a));
                        }
                    }
                }
                RaftAction::SendAppendEntriesResp {
                    to,
                    term,
                    success,
                    match_index,
                } => {
                    if let Some(target) = nodes.get_mut(&to) {
                        for a in target.on_append_entries_resp(from, term, success, match_index, now) {
                            queue.push_back((to, a));
                        }
                    }
                }
                RaftAction::SendInstallSnapshot {
                    to,
                    term,
                    leader_id,
                    snapshot,
                } => {
                    if let Some(target) = nodes.get_mut(&to) {
                        for a in target.on_install_snapshot(term, leader_id, snapshot, now) {
                            queue.push_back((to, a));
                        }
                    }
                }
                RaftAction::SendInstallSnapshotResp {
                    to,
                    term,
                    success,
                    match_index,
                } => {
                    if let Some(target) = nodes.get_mut(&to) {
                        for a in target.on_install_snapshot_resp(from, term, success, match_index, now) {
                            queue.push_back((to, a));
                        }
                    }
                }
                RaftAction::PersistState
                | RaftAction::SnapshotInstalled
                | RaftAction::ApplyEffect { .. }
                | RaftAction::VotersUpdated { .. }
                | RaftAction::LeadershipChanged { .. } => {}
            }
        }
    }

    fn make_3node_cluster(cfg: RaftConfig) -> BTreeMap<u64, TestNode> {
        let voters = vec![1u64, 2, 3];
        let mut nodes = BTreeMap::new();
        for &id in &voters {
            nodes.insert(
                id,
                RaftNode::new(id, voters.clone(), cfg, KvSm::default(), Instant::ZERO),
            );
        }
        nodes
    }

    #[test]
    fn three_node_election_and_replication() {
        let mut nodes = make_3node_cluster(RaftConfig::default());
        let mut q = VecDeque::new();
        let t1 = Instant::from_millis(600);
        for a in nodes.get_mut(&1).unwrap().tick(t1) {
            q.push_back((1, a));
        }
        deliver_all(&mut nodes, &mut q, t1);
        assert!(nodes.get(&1).unwrap().is_leader());
        assert_eq!(nodes.get(&2).unwrap().leader_id(), Some(1));
        assert_eq!(nodes.get(&3).unwrap().leader_id(), Some(1));

        let (idx, acts) = nodes.get_mut(&1).unwrap().propose(KvCmd::Put(7, 42), t1).unwrap();
        for a in acts {
            q.push_back((1, a));
        }
        deliver_all(&mut nodes, &mut q, Instant::from_millis(610));
        for node in nodes.values() {
            assert_eq!(node.commit_index(), idx);
            assert_eq!(node.state_machine().entries.get(&7), Some(&42));
        }
    }

    #[test]
    fn conflict_backtracking_overwrites_divergent_follower_suffix() {
        let cfg = RaftConfig {
            snapshot_threshold: 0,
            ..RaftConfig::default()
        };
        let mut nodes = make_3node_cluster(cfg);
        let mut q = VecDeque::new();
        let t1 = Instant::from_millis(600);
        for a in nodes.get_mut(&1).unwrap().tick(t1) {
            q.push_back((1, a));
        }
        deliver_all(&mut nodes, &mut q, t1);

        let stale_persisted = PersistentState {
            current_term: 1,
            voted_for: Some(3),
            snapshot: None,
            log: vec![
                LogEntry {
                    term: 1,
                    index: 1,
                    payload: EntryPayload::Noop,
                },
                LogEntry {
                    term: 1,
                    index: 2,
                    payload: EntryPayload::Command(KvCmd::Put(99, 999)),
                },
                LogEntry {
                    term: 1,
                    index: 3,
                    payload: EntryPayload::Command(KvCmd::Put(100, 1000)),
                },
            ],
        };
        nodes.insert(
            3,
            RaftNode::from_persistent(3, vec![1, 2, 3], cfg, KvSm::default(), stale_persisted, t1),
        );

        let t2 = Instant::from_millis(1300);
        for a in nodes.get_mut(&2).unwrap().tick(t2) {
            q.push_back((2, a));
        }
        deliver_all(&mut nodes, &mut q, t2);
        assert!(nodes.get(&2).unwrap().is_leader());

        let (idx, acts) = nodes.get_mut(&2).unwrap().propose(KvCmd::Put(1, 777), t2).unwrap();
        for a in acts {
            q.push_back((2, a));
        }
        deliver_all(&mut nodes, &mut q, Instant::from_millis(1310));
        assert_eq!(nodes.get(&3).unwrap().commit_index(), idx);
        assert_eq!(nodes.get(&3).unwrap().state_machine().entries.get(&1), Some(&777));
        assert!(!nodes.get(&3).unwrap().state_machine().entries.contains_key(&99));
    }

    #[test]
    fn snapshot_compaction_and_fresh_learner_bootstrap_plus_reconfig() {
        let cfg = RaftConfig {
            snapshot_threshold: 4,
            ..RaftConfig::default()
        };
        let mut nodes = make_3node_cluster(cfg);
        let mut q = VecDeque::new();
        let t1 = Instant::from_millis(600);
        for a in nodes.get_mut(&1).unwrap().tick(t1) {
            q.push_back((1, a));
        }
        deliver_all(&mut nodes, &mut q, t1);

        for k in 1u32..=6 {
            let (_, acts) = nodes
                .get_mut(&1)
                .unwrap()
                .propose(KvCmd::Put(k, u64::from(k) * 10), t1)
                .unwrap();
            for a in acts {
                q.push_back((1, a));
            }
            deliver_all(&mut nodes, &mut q, t1);
        }
        assert!(nodes.get(&1).unwrap().snapshot_index() >= 4);

        let learner = RaftNode::new_learner(4, cfg, KvSm::default(), t1);
        assert!(learner.is_awaiting_snapshot());
        assert!(!learner.is_voter());
        nodes.insert(4, learner);

        let (_, acts) = nodes
            .get_mut(&1)
            .unwrap()
            .propose(KvCmd::RegisterLearner(4), t1)
            .unwrap();
        for a in acts {
            q.push_back((1, a));
        }
        deliver_all(&mut nodes, &mut q, t1);
        for a in nodes.get_mut(&1).unwrap().tick(Instant::from_millis(800)) {
            q.push_back((1, a));
        }
        deliver_all(&mut nodes, &mut q, Instant::from_millis(800));

        assert!(!nodes.get(&4).unwrap().is_awaiting_snapshot());
        assert_eq!(nodes.get(&4).unwrap().state_machine().entries.get(&6), Some(&60));

        let (_, add_acts) = nodes
            .get_mut(&1)
            .unwrap()
            .propose_add_voter(4, Instant::from_millis(850))
            .unwrap();
        assert!(
            nodes
                .get_mut(&1)
                .unwrap()
                .propose_add_voter(5, Instant::from_millis(851))
                .is_err()
        );
        for a in add_acts {
            q.push_back((1, a));
        }
        deliver_all(&mut nodes, &mut q, Instant::from_millis(860));
        assert_eq!(nodes.get(&4).unwrap().voters(), &[1, 2, 3, 4]);
        assert!(nodes.get(&4).unwrap().is_voter());

        let (_, rem_acts) = nodes
            .get_mut(&1)
            .unwrap()
            .propose_remove_voter(1, Instant::from_millis(900))
            .unwrap();
        for a in rem_acts {
            q.push_back((1, a));
        }
        deliver_all(&mut nodes, &mut q, Instant::from_millis(910));
        assert!(!nodes.get(&1).unwrap().is_leader());
        assert_eq!(nodes.get(&2).unwrap().voters(), &[2, 3, 4]);
    }

    #[test]
    fn figure_8_does_not_commit_prior_term_entry_before_current_term_quorum() {
        let cfg = RaftConfig {
            snapshot_threshold: 0,
            ..RaftConfig::default()
        };
        let voters = vec![1u64, 2, 3];
        let old_entry = LogEntry {
            term: 1,
            index: 1,
            payload: EntryPayload::Command(KvCmd::Put(5, 55)),
        };
        let mut leader = RaftNode::from_persistent(
            1,
            voters.clone(),
            cfg,
            KvSm::default(),
            PersistentState {
                current_term: 2,
                voted_for: None,
                snapshot: None,
                log: vec![old_entry.clone()],
            },
            Instant::ZERO,
        );
        let mut f2 = RaftNode::from_persistent(
            2,
            voters.clone(),
            cfg,
            KvSm::default(),
            PersistentState {
                current_term: 2,
                voted_for: None,
                snapshot: None,
                log: vec![old_entry],
            },
            Instant::ZERO,
        );
        let mut f3 = RaftNode::new(3, voters, cfg, KvSm::default(), Instant::ZERO);

        let t1 = Instant::from_millis(600);
        let acts = leader.tick(t1);
        let mut vote_resp = Vec::new();
        for a in acts {
            if let RaftAction::SendRequestVote {
                to: 2,
                term,
                candidate_id,
                last_log_index,
                last_log_term,
            } = a
            {
                vote_resp.extend(f2.on_request_vote(term, candidate_id, last_log_index, last_log_term, t1));
            }
        }
        let mut leader_acts = Vec::new();
        for a in vote_resp {
            if let RaftAction::SendRequestVoteResp {
                term,
                vote_granted,
                ..
            } = a
            {
                leader_acts.extend(leader.on_request_vote_resp(2, term, vote_granted, t1));
            }
        }
        assert!(leader.is_leader());
        assert_eq!(leader.current_term(), 3);
        assert_eq!(leader.last_log_index(), 2);
        assert_eq!(leader.commit_index(), 0);

        let _ = leader.on_append_entries_resp(2, 3, true, 1, t1);
        assert_eq!(leader.commit_index(), 0);

        let _ = leader.on_append_entries_resp(2, 3, true, 2, t1);
        assert_eq!(leader.commit_index(), 2);
        assert_eq!(leader.state_machine().entries.get(&5), Some(&55));
        let _ = f3.tick(Instant::ZERO);
    }

    #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    enum WireRpc {
        ReqVote {
            from: u64,
            to: u64,
            term: u64,
            last_idx: u64,
            last_term: u64,
        },
        ReqVoteResp {
            from: u64,
            to: u64,
            term: u64,
            granted: bool,
        },
        Append {
            from: u64,
            to: u64,
            term: u64,
            prev_idx: u64,
            prev_term: u64,
            entries: Vec<LogEntry<KvCmd, u64>>,
            leader_commit: u64,
        },
        AppendResp {
            from: u64,
            to: u64,
            term: u64,
            success: bool,
            match_idx: u64,
        },
    }

    #[derive(Clone, Debug)]
    struct NodeState {
        node: TestNode,
    }

    #[derive(PartialEq, Eq, Hash)]
    struct CanonicalNodeKey {
        role: RaftRole,
        current_term: u64,
        voted_for: Option<u64>,
        leader_id: Option<u64>,
        commit_index: u64,
        last_applied: u64,
        log: Vec<LogEntry<KvCmd, u64>>,
    }

    impl NodeState {
        fn canonical_key(&self) -> CanonicalNodeKey {
            let p = self.node.persistent_state();
            CanonicalNodeKey {
                role: self.node.role(),
                current_term: p.current_term,
                voted_for: p.voted_for,
                leader_id: self.node.leader_id(),
                commit_index: self.node.commit_index(),
                last_applied: self.node.last_applied(),
                log: p.log,
            }
        }
    }

    impl PartialEq for NodeState {
        fn eq(&self, other: &Self) -> bool {
            self.canonical_key() == other.canonical_key()
        }
    }

    impl Eq for NodeState {}

    impl core::hash::Hash for NodeState {
        fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
            self.canonical_key().hash(state);
        }
    }

    impl WireRpc {
        fn link_key(&self) -> (u64, u64, u8) {
            match *self {
                Self::ReqVote { from, to, .. } => (from, to, 0),
                Self::ReqVoteResp { from, to, .. } => (from, to, 1),
                Self::Append { from, to, .. } => (from, to, 2),
                Self::AppendResp { from, to, .. } => (from, to, 3),
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    struct RaftModelState {
        nodes: [NodeState; 3],
        net: BTreeMap<(u64, u64, u8), WireRpc>,
        elections_started: u8,
        proposals_sent: u8,
        crashes_made: u8,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum RaftModelAction {
        Timeout(usize),
        Deliver(WireRpc),
        Propose(usize, u64),
        CrashRestart(usize),
    }

    struct RaftSafetyModel {
        max_term: u64,
        max_elections: u8,
        max_candidates: usize,
        max_proposals: u8,
        max_crashes: u8,
        wait_for_commit: bool,
    }

    impl RaftSafetyModel {
        fn enqueue_actions(
            from: u64,
            actions: Vec<TestAction>,
            net: &mut BTreeMap<(u64, u64, u8), WireRpc>,
        ) {
            for act in actions {
                let rpc = match act {
                    RaftAction::SendRequestVote {
                        to,
                        term,
                        candidate_id,
                        last_log_index,
                        last_log_term,
                    } => Some(WireRpc::ReqVote {
                        from: candidate_id,
                        to,
                        term,
                        last_idx: last_log_index,
                        last_term: last_log_term,
                    }),
                    RaftAction::SendRequestVoteResp {
                        to,
                        term,
                        vote_granted,
                    } => Some(WireRpc::ReqVoteResp {
                        from,
                        to,
                        term,
                        granted: vote_granted,
                    }),
                    RaftAction::SendAppendEntries {
                        to,
                        term,
                        leader_id,
                        prev_log_index,
                        prev_log_term,
                        entries,
                        leader_commit,
                    } => Some(WireRpc::Append {
                        from: leader_id,
                        to,
                        term,
                        prev_idx: prev_log_index,
                        prev_term: prev_log_term,
                        entries,
                        leader_commit,
                    }),
                    RaftAction::SendAppendEntriesResp {
                        to,
                        term,
                        success,
                        match_index,
                    } => Some(WireRpc::AppendResp {
                        from,
                        to,
                        term,
                        success,
                        match_idx: match_index,
                    }),
                    _ => None,
                };
                if let Some(rpc) = rpc {
                    net.insert(rpc.link_key(), rpc);
                }
            }
        }
    }

    impl Model for RaftSafetyModel {
        type State = RaftModelState;
        type Action = RaftModelAction;

        fn init_states(&self) -> Vec<Self::State> {
            let cfg = RaftConfig {
                snapshot_threshold: 0,
                ..RaftConfig::default()
            };
            let n1 = NodeState {
                node: RaftNode::new(1, vec![1, 2, 3], cfg, KvSm::default(), Instant::ZERO),
            };
            let n2 = NodeState {
                node: RaftNode::new(2, vec![1, 2, 3], cfg, KvSm::default(), Instant::ZERO),
            };
            let n3 = NodeState {
                node: RaftNode::new(3, vec![1, 2, 3], cfg, KvSm::default(), Instant::ZERO),
            };
            vec![RaftModelState {
                nodes: [n1, n2, n3],
                net: BTreeMap::new(),
                elections_started: 0,
                proposals_sent: 0,
                crashes_made: 0,
            }]
        }

        fn actions(&self, s: &Self::State, out: &mut Vec<Self::Action>) {
            for (idx, wrap) in s.nodes.iter().enumerate() {
                if s.elections_started == 0 && idx != 0 {
                    continue;
                }
                if idx < self.max_candidates
                    && s.elections_started < self.max_elections
                    && wrap.node.role() != RaftRole::Leader
                    && wrap.node.current_term() < self.max_term
                {
                    out.push(RaftModelAction::Timeout(idx));
                }
                let can_propose = wrap.node.is_leader()
                    && s.proposals_sent < self.max_proposals
                    && (!self.wait_for_commit
                        || wrap.node.last_applied() == wrap.node.last_log_index());
                if can_propose {
                    out.push(RaftModelAction::Propose(idx, 10));
                }
                if s.crashes_made < self.max_crashes
                    && (wrap.node.current_term() > 0 || wrap.node.log_len() > 0)
                {
                    out.push(RaftModelAction::CrashRestart(idx));
                }
            }
            for rpc in s.net.values() {
                out.push(RaftModelAction::Deliver(rpc.clone()));
            }
        }

        fn next_state(&self, last: &Self::State, act: Self::Action) -> Option<Self::State> {
            let mut next = last.clone();
            match act {
                RaftModelAction::Timeout(idx) => {
                    let id = next.nodes[idx].node.local_node();
                    let acts = next.nodes[idx].node.tick(Instant::from_millis(10_000));
                    Self::enqueue_actions(id, acts, &mut next.net);
                    next.elections_started += 1;
                }
                RaftModelAction::Propose(idx, val) => {
                    let id = next.nodes[idx].node.local_node();
                    let (_, acts) = next.nodes[idx].node.propose(KvCmd::Put(1, val), Instant::ZERO).ok()?;
                    Self::enqueue_actions(id, acts, &mut next.net);
                    next.proposals_sent += 1;
                }
                RaftModelAction::CrashRestart(idx) => {
                    let id = next.nodes[idx].node.local_node();
                    let persisted = next.nodes[idx].node.persistent_state();
                    let cfg = RaftConfig {
                        snapshot_threshold: 0,
                        ..RaftConfig::default()
                    };
                    next.nodes[idx].node = RaftNode::from_persistent(
                        id,
                        vec![1, 2, 3],
                        cfg,
                        KvSm::default(),
                        persisted,
                        Instant::ZERO,
                    );
                    next.crashes_made += 1;
                }
                RaftModelAction::Deliver(rpc) => {
                    next.net.remove(&rpc.link_key());
                    match rpc {
                        WireRpc::ReqVote {
                            from,
                            to,
                            term,
                            last_idx,
                            last_term,
                        } => {
                            let idx = (to - 1) as usize;
                            let acts = next.nodes[idx].node.on_request_vote(
                                term,
                                from,
                                last_idx,
                                last_term,
                                Instant::ZERO,
                            );
                            Self::enqueue_actions(to, acts, &mut next.net);
                        }
                        WireRpc::ReqVoteResp {
                            from,
                            to,
                            term,
                            granted,
                        } => {
                            let idx = (to - 1) as usize;
                            let acts = next.nodes[idx].node.on_request_vote_resp(
                                from,
                                term,
                                granted,
                                Instant::ZERO,
                            );
                            Self::enqueue_actions(to, acts, &mut next.net);
                        }
                        WireRpc::Append {
                            from,
                            to,
                            term,
                            prev_idx,
                            prev_term,
                            entries,
                            leader_commit,
                        } => {
                            let idx = (to - 1) as usize;
                            let acts = next.nodes[idx].node.on_append_entries(
                                term,
                                from,
                                prev_idx,
                                prev_term,
                                &entries,
                                leader_commit,
                                Instant::ZERO,
                            );
                            Self::enqueue_actions(to, acts, &mut next.net);
                        }
                        WireRpc::AppendResp {
                            from,
                            to,
                            term,
                            success,
                            match_idx,
                        } => {
                            let idx = (to - 1) as usize;
                            let acts = next.nodes[idx].node.on_append_entries_resp(
                                from,
                                term,
                                success,
                                match_idx,
                                Instant::ZERO,
                            );
                            Self::enqueue_actions(to, acts, &mut next.net);
                        }
                    }
                }
            }
            Some(next)
        }

        fn properties(&self) -> Vec<Property<Self>> {
            let mut props = vec![
                Property::<Self>::always("Election Safety: at most one leader per term", |_, s| {
                    for i in 0..3 {
                        for j in (i + 1)..3 {
                            if s.nodes[i].node.is_leader()
                                && s.nodes[j].node.is_leader()
                                && s.nodes[i].node.current_term() == s.nodes[j].node.current_term()
                            {
                                return false;
                            }
                        }
                    }
                    true
                }),
                Property::<Self>::always("Log Matching: matching (index, term) implies identical prefix", |_, s| {
                    for i in 0..3 {
                        for j in (i + 1)..3 {
                            let pa = s.nodes[i].node.persistent_state();
                            let pb = s.nodes[j].node.persistent_state();
                            let common = pa.log.len().min(pb.log.len());
                            for k in (0..common).rev() {
                                if pa.log[k].index == pb.log[k].index
                                    && pa.log[k].term == pb.log[k].term
                                {
                                    if pa.log[..=k] != pb.log[..=k] {
                                        return false;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    true
                }),
                Property::<Self>::always("State Machine Safety: committed prefixes never diverge", |_, s| {
                    for i in 0..3 {
                        for j in (i + 1)..3 {
                            let common_commit = s.nodes[i]
                                .node
                                .commit_index()
                                .min(s.nodes[j].node.commit_index()) as usize;
                            let pa = s.nodes[i].node.persistent_state();
                            let pb = s.nodes[j].node.persistent_state();
                            if pa.log.len() < common_commit || pb.log.len() < common_commit {
                                return false;
                            }
                            if pa.log[..common_commit] != pb.log[..common_commit] {
                                return false;
                            }
                            if s.nodes[i].node.last_applied() == s.nodes[j].node.last_applied()
                                && s.nodes[i].node.state_machine()
                                    != s.nodes[j].node.state_machine()
                            {
                                return false;
                            }
                        }
                    }
                    true
                }),
                Property::<Self>::sometimes("leader elected", |_, s| {
                    s.nodes.iter().any(|n| n.node.is_leader())
                }),
            ];
            if self.max_proposals > 0 {
                props.push(Property::<Self>::sometimes(
                    "Command commits and applies across all 3 nodes",
                    |_, s| {
                        s.nodes.iter().all(|n| {
                            n.node.state_machine().entries.get(&1) == Some(&10)
                                && n.node.commit_index() >= 2
                        })
                    },
                ));
            }
            props
        }
    }

    #[test]
    fn stateright_raft_split_vote_and_multi_term_election_safety() {
        RaftSafetyModel {
            max_term: 2,
            max_elections: 3,
            max_candidates: 2,
            max_proposals: 0,
            max_crashes: 0,
            wait_for_commit: true,
        }
        .checker()
        .threads(4)
        .spawn_bfs()
        .join()
        .assert_properties();
    }

    #[test]
    fn stateright_raft_uncommitted_log_overwrite_and_log_matching() {
        RaftSafetyModel {
            max_term: 2,
            max_elections: 2,
            max_candidates: 2,
            max_proposals: 1,
            max_crashes: 0,
            wait_for_commit: false,
        }
        .checker()
        .threads(4)
        .spawn_bfs()
        .join()
        .assert_properties();
    }

    #[test]
    fn stateright_raft_crash_restart_and_replication_safety() {
        RaftSafetyModel {
            max_term: 1,
            max_elections: 1,
            max_candidates: 1,
            max_proposals: 1,
            max_crashes: 1,
            wait_for_commit: true,
        }
        .checker()
        .threads(4)
        .spawn_bfs()
        .join()
        .assert_properties();
    }
}
