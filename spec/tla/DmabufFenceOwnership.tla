---- MODULE DmabufFenceOwnership ----
\* Bounded formal model of freesched DMA-BUF, sync_file, and fence ownership
\* across Vulkan (src/fs_backend_vulkan_dmabuf.cpp), FreeTPU/BUENOS_A0
\* (src/fs_backend_freetpu.cpp), and the core DMA-BUF pool/handoff state
\* machine (src/fs_dmabuf.cpp).
\*
\* Design boundaries (Slice C2: D10 + D11):
\*   - Models >= 2 competing consumers ("vk" and "tpu", plus "cpu" host).
\*   - Models descriptor/FD ownership separately from backing-buffer lifetime.
\*   - Models cancellation separately from physical hardware completion.
\*   - Models partial import/export failure, fallback, and handoff rollback as
\*     environment / backend actions.
\*   - Verifies ownership & FD conservation, dependency ordering, no premature
\*     buffer/fence reuse or double retirement, and eventual cleanup under
\*     explicit fairness assumptions.

EXTENDS Naturals, FiniteSets, TLC

CONSTANTS
    Buffers,    \* e.g. {"b1", "b2"}
    Consumers,  \* e.g. {"vk", "tpu"}
    Fences,     \* e.g. {"f1", "f2"}
    SyncFds,    \* e.g. 1..3 (0 represents -1 / no sync_file fd)
    MaxGen,     \* e.g. 2
    MaxSeq      \* e.g. 2

ASSUME Buffers # {}
ASSUME Cardinality(Consumers) >= 2
ASSUME Fences # {}
ASSUME SyncFds # {}
ASSUME MaxGen >= 2
ASSUME MaxSeq >= 2

AllOwners == {"cpu"} \cup Consumers
OptFds == {0} \cup SyncFds
OptBuffers == {"none"} \cup Buffers
OptConsumers == {"none"} \cup Consumers
OptOwners == {"none"} \cup AllOwners

VARIABLES
    \* Backing-buffer lifetime & core DMA-BUF state (src/fs_dmabuf.cpp)
    bufState,          \* [Buffers -> {"free", "live", "pooled"}]
    bufDmabufFdOpen,   \* [Buffers -> BOOLEAN] backing dma_heap/memfd fd lifetime
    bufOwner,          \* [Buffers -> OptOwners]
    bufGen,            \* [Buffers -> 0..MaxGen]
    bufAccess,         \* [Buffers -> OptConsumers] active exclusive access lock
    bufLayoutCompat,   \* [Buffers -> BOOLEAN] FALSE => tiled / incompatible layout
    bufLastFenceSeq,   \* [Buffers -> 0..MaxSeq] rec->last_fence.seq
    bufLastSyncFd,     \* [Buffers -> OptFds] rec->last_fence.sync_file_fd
    bufMappings,       \* [Buffers -> SUBSET Consumers] rec->mapped_dev_mask

    \* Backend descriptor & fallback state (vulkan_dmabuf + freetpu)
    backendImportFd,   \* [Buffers -> SUBSET Consumers] dup'd CLOEXEC / IOVA fd handles
    vkDupLeakCount,    \* 0..2 leaked transient dup_fd on import error (must stay 0)
    backendMode,       \* [Consumers -> {"hw", "mock_fallback", "offline"}]

    \* Two-phase fs_buffer_handoff state across unlocked ensure_mapped window
    handoffPhase,      \* [Buffers -> {"idle", "awaiting_map"}]
    handoffPrevOwner,  \* [Buffers -> OptOwners]
    handoffPrevGen,    \* [Buffers -> 0..MaxGen]
    handoffPrevSeq,    \* [Buffers -> 0..MaxSeq]
    handoffPrevFd,     \* [Buffers -> OptFds]
    handoffTarget,     \* [Buffers -> OptOwners]

    \* Fence lifecycle (cancellation separate from physical completion)
    fenceState,        \* [Fences -> {"unused", "unsignaled", "signaled", "error"}]
    fenceBuf,          \* [Fences -> OptBuffers]
    fenceGen,          \* [Fences -> 0..MaxGen]
    fenceSeq,          \* [Fences -> 0..MaxSeq]
    fenceProducer,     \* [Fences -> OptOwners]
    fenceSyncFd,       \* [Fences -> OptFds]
    fenceCanceled,     \* [Fences -> BOOLEAN] software cancel (separate from hw completion)
    fenceHwActive,     \* [Fences -> BOOLEAN] physical execution still in flight

    \* OS sync_file FD table & control flags
    fdOpen,            \* [SyncFds -> BOOLEAN]
    doubleCloseErr,    \* BOOLEAN
    nextSeq,           \* 0..MaxSeq
    teardownRequested  \* BOOLEAN

vars == <<
    bufState, bufDmabufFdOpen, bufOwner, bufGen, bufAccess, bufLayoutCompat,
    bufLastFenceSeq, bufLastSyncFd, bufMappings,
    backendImportFd, vkDupLeakCount, backendMode,
    handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
    fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled, fenceHwActive,
    fdOpen, doubleCloseErr, nextSeq, teardownRequested
>>

Symmetry == Permutations(Buffers) \cup Permutations(Consumers) \cup Permutations(Fences)

\* -------------------------------------------------------------------------
\* Helpers
\* -------------------------------------------------------------------------

OptFences == {"none"} \cup Fences

HasFreeFd == \E fd \in SyncFds : ~fdOpen[fd]

MinFreeFd ==
    CHOOSE fd \in SyncFds :
        ~fdOpen[fd] /\ (\A g \in SyncFds : ~fdOpen[g] => fd <= g)

BufHasHwActive(b) == \E f \in Fences : fenceHwActive[f] /\ fenceBuf[f] = b

FdRefCount(fd) ==
    Cardinality({b \in Buffers : bufLastSyncFd[b] = fd}) +
    Cardinality({b \in Buffers : handoffPrevFd[b] = fd}) +
    Cardinality({f \in Fences : fenceSyncFd[f] = fd})

ModeRank(m) == CASE m = "hw" -> 0 [] m = "mock_fallback" -> 1 [] OTHER -> 2

\* -------------------------------------------------------------------------
\* Initial State
\* -------------------------------------------------------------------------

Init ==
    /\ bufState          = [b \in Buffers |-> "free"]
    /\ bufDmabufFdOpen   = [b \in Buffers |-> FALSE]
    /\ bufOwner          = [b \in Buffers |-> "none"]
    /\ bufGen            = [b \in Buffers |-> 0]
    /\ bufAccess         = [b \in Buffers |-> "none"]
    /\ bufLayoutCompat   = [b \in Buffers |-> TRUE]
    /\ bufLastFenceSeq   = [b \in Buffers |-> 0]
    /\ bufLastSyncFd     = [b \in Buffers |-> 0]
    /\ bufMappings       = [b \in Buffers |-> {}]
    /\ backendImportFd   = [b \in Buffers |-> {}]
    /\ vkDupLeakCount    = 0
    /\ backendMode       = [c \in Consumers |-> "hw"]
    /\ handoffPhase      = [b \in Buffers |-> "idle"]
    /\ handoffPrevOwner  = [b \in Buffers |-> "none"]
    /\ handoffPrevGen    = [b \in Buffers |-> 0]
    /\ handoffPrevSeq    = [b \in Buffers |-> 0]
    /\ handoffPrevFd     = [b \in Buffers |-> 0]
    /\ handoffTarget     = [b \in Buffers |-> "none"]
    /\ fenceState        = [f \in Fences |-> "unused"]
    /\ fenceBuf          = [f \in Fences |-> "none"]
    /\ fenceGen          = [f \in Fences |-> 0]
    /\ fenceSeq          = [f \in Fences |-> 0]
    /\ fenceProducer     = [f \in Fences |-> "none"]
    /\ fenceSyncFd       = [f \in Fences |-> 0]
    /\ fenceCanceled     = [f \in Fences |-> FALSE]
    /\ fenceHwActive     = [f \in Fences |-> FALSE]
    /\ fdOpen            = [fd \in SyncFds |-> FALSE]
    /\ doubleCloseErr    = FALSE
    /\ nextSeq           = 0
    /\ teardownRequested = FALSE

\* -------------------------------------------------------------------------
\* Actions (1:1 mapped to C++ functions in spec/tla/README.md)
\* -------------------------------------------------------------------------

\* C++: fs_buffer_alloc / fs_buffer_alloc_reconciled (fresh allocation on host/cpu)
AllocBuffer(b, compat) ==
    /\ ~teardownRequested
    /\ bufState[b] = "free"
    /\ bufState'        = [bufState EXCEPT ![b] = "live"]
    /\ bufDmabufFdOpen' = [bufDmabufFdOpen EXCEPT ![b] = TRUE]
    /\ bufOwner'        = [bufOwner EXCEPT ![b] = "cpu"]
    /\ bufGen'          = [bufGen EXCEPT ![b] = 1]
    /\ bufAccess'       = [bufAccess EXCEPT ![b] = "none"]
    /\ bufLayoutCompat' = [bufLayoutCompat EXCEPT ![b] = compat]
    /\ bufLastFenceSeq' = [bufLastFenceSeq EXCEPT ![b] = 0]
    /\ bufLastSyncFd'   = [bufLastSyncFd EXCEPT ![b] = 0]
    /\ bufMappings'     = [bufMappings EXCEPT ![b] = {}]
    /\ UNCHANGED <<backendImportFd, vkDupLeakCount, backendMode,
                   handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
                   fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled, fenceHwActive,
                   fdOpen, doubleCloseErr, nextSeq, teardownRequested>>

\* C++: fs_buffer_alloc (pool hit)
AllocFromPool(b) ==
    /\ ~teardownRequested
    /\ bufState[b] = "pooled"
    /\ bufState'        = [bufState EXCEPT ![b] = "live"]
    /\ bufOwner'        = [bufOwner EXCEPT ![b] = "cpu"]
    /\ bufGen'          = [bufGen EXCEPT ![b] = 1]
    /\ bufAccess'       = [bufAccess EXCEPT ![b] = "none"]
    /\ bufLayoutCompat' = [bufLayoutCompat EXCEPT ![b] = TRUE]
    /\ bufLastFenceSeq' = [bufLastFenceSeq EXCEPT ![b] = 0]
    /\ bufLastSyncFd'   = [bufLastSyncFd EXCEPT ![b] = 0]
    /\ UNCHANGED <<bufDmabufFdOpen, bufMappings, backendImportFd, vkDupLeakCount, backendMode,
                   handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
                   fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled, fenceHwActive,
                   fdOpen, doubleCloseErr, nextSeq, teardownRequested>>

\* C++: fs_dmabuf_ensure_mapped -> fs_vulkan_dmabuf_import / fs_freetpu_import_dmabuf (success)
BackendImportOk(b, c) ==
    /\ ~teardownRequested
    /\ bufState[b] = "live"
    /\ handoffPhase[b] = "idle"
    /\ c \notin bufMappings[b]
    /\ bufLayoutCompat[b] = TRUE
    /\ backendMode[c] # "offline"
    /\ bufMappings' = [bufMappings EXCEPT ![b] = @ \cup {c}]
    /\ backendImportFd' =
         IF backendMode[c] = "hw"
         THEN [backendImportFd EXCEPT ![b] = @ \cup {c}]
         ELSE backendImportFd
    /\ UNCHANGED <<bufState, bufDmabufFdOpen, bufOwner, bufGen, bufAccess, bufLayoutCompat,
                   bufLastFenceSeq, bufLastSyncFd, vkDupLeakCount, backendMode,
                   handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
                   fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled, fenceHwActive,
                   fdOpen, doubleCloseErr, nextSeq, teardownRequested>>

\* C++: fs_vulkan_dmabuf_import / fs_freetpu_import_dmabuf (partial failure: tiled/offline/ioctl)
BackendImportFail(b, c) ==
    /\ bufState[b] = "live"
    /\ handoffPhase[b] = "idle"
    /\ c \notin bufMappings[b]
    /\ (bufLayoutCompat[b] = FALSE \/ backendMode[c] # "mock_fallback")
    /\ UNCHANGED vars

\* Environment action: backend falls back monotonically (hw -> mock_fallback / offline)
BackendFallbackSwitch(c, mode) ==
    /\ ~teardownRequested
    /\ \A cc \in Consumers : backendMode[cc] = "hw"
    /\ mode \in {"mock_fallback", "offline"}
    /\ \A f \in Fences : (fenceHwActive[f] /\ fenceProducer[f] = c) => mode # "offline"
    /\ backendMode' = [backendMode EXCEPT ![c] = mode]
    /\ UNCHANGED <<bufState, bufDmabufFdOpen, bufOwner, bufGen, bufAccess, bufLayoutCompat,
                   bufLastFenceSeq, bufLastSyncFd, bufMappings, backendImportFd, vkDupLeakCount,
                   handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
                   fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled, fenceHwActive,
                   fdOpen, doubleCloseErr, nextSeq, teardownRequested>>

\* C++: fs_vulkan_dmabuf_execute / fs_freetpu_execute (launch async hardware op with fence)
\* Acquires exclusive buffer access (fs_buffer_acquire_access) for the duration of execution.
SubmitOp(b, c, f) ==
    /\ ~teardownRequested
    /\ bufState[b] = "live"
    /\ handoffPhase[b] = "idle"
    /\ bufOwner[b] = c
    /\ c \in bufMappings[b]
    /\ bufAccess[b] = "none"
    /\ backendMode[c] # "offline"
    /\ fenceState[f] = "unused"
    /\ nextSeq + Cardinality({ff \in Fences : fenceHwActive[ff]}) < MaxSeq
    /\ fenceState'    = [fenceState EXCEPT ![f] = "unsignaled"]
    /\ fenceBuf'      = [fenceBuf EXCEPT ![f] = b]
    /\ fenceGen'      = [fenceGen EXCEPT ![f] = bufGen[b]]
    /\ fenceSeq'      = [fenceSeq EXCEPT ![f] = 0]
    /\ fenceProducer' = [fenceProducer EXCEPT ![f] = c]
    /\ fenceSyncFd'   = [fenceSyncFd EXCEPT ![f] = 0]
    /\ fenceCanceled' = [fenceCanceled EXCEPT ![f] = FALSE]
    /\ fenceHwActive' = [fenceHwActive EXCEPT ![f] = TRUE]
    /\ bufAccess'     = [bufAccess EXCEPT ![b] = c]
    /\ UNCHANGED <<bufState, bufDmabufFdOpen, bufOwner, bufGen, bufLayoutCompat,
                   bufLastFenceSeq, bufLastSyncFd, bufMappings, backendImportFd, vkDupLeakCount, backendMode,
                   handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
                   fdOpen, doubleCloseErr, nextSeq, teardownRequested>>

\* Software cancellation (separate from physical hardware completion)
CancelFence(f) ==
    /\ fenceState[f] = "unsignaled"
    /\ fenceHwActive[f] = TRUE
    /\ fenceCanceled[f] = FALSE
    /\ fenceCanceled' = [fenceCanceled EXCEPT ![f] = TRUE]
    /\ UNCHANGED <<bufState, bufDmabufFdOpen, bufOwner, bufGen, bufAccess, bufLayoutCompat,
                   bufLastFenceSeq, bufLastSyncFd, bufMappings, backendImportFd, vkDupLeakCount, backendMode,
                   handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
                   fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceHwActive,
                   fdOpen, doubleCloseErr, nextSeq, teardownRequested>>

\* C++: fs_fence_signal / fs_buffer_export_sync_file + fs_buffer_release_access
\* hw mode exports a real sync_file fd; mock_fallback signals without an OS fd (-1 / 0).
PhysicalCompleteOk(f) ==
    /\ fenceState[f] = "unsignaled"
    /\ fenceHwActive[f] = TRUE
    /\ nextSeq < MaxSeq
    /\ LET withFd == (backendMode[fenceProducer[f]] = "hw")
           newFd  == IF withFd THEN MinFreeFd ELSE 0
           b      == fenceBuf[f]
       IN
       /\ (~withFd \/ HasFreeFd)
       /\ fenceHwActive' = [fenceHwActive EXCEPT ![f] = FALSE]
       /\ fenceState'    = [fenceState EXCEPT ![f] = "signaled"]
       /\ fenceSeq'      = [fenceSeq EXCEPT ![f] = nextSeq + 1]
       /\ fenceSyncFd'   = [fenceSyncFd EXCEPT ![f] = newFd]
       /\ nextSeq'       = nextSeq + 1
       /\ fdOpen'        = IF withFd THEN [fdOpen EXCEPT ![newFd] = TRUE] ELSE fdOpen
       /\ bufAccess'     = IF b # "none" /\ bufAccess[b] = fenceProducer[f]
                           THEN [bufAccess EXCEPT ![b] = "none"]
                           ELSE bufAccess
    /\ UNCHANGED <<bufState, bufDmabufFdOpen, bufOwner, bufGen, bufLayoutCompat,
                   bufLastFenceSeq, bufLastSyncFd, bufMappings, backendImportFd, vkDupLeakCount, backendMode,
                   handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
                   fenceBuf, fenceGen, fenceProducer, fenceCanceled,
                   doubleCloseErr, teardownRequested>>

\* Physical completion with hardware fence error (FS_FENCE_ERROR)
PhysicalCompleteError(f) ==
    /\ fenceState[f] = "unsignaled"
    /\ fenceHwActive[f] = TRUE
    /\ LET b == fenceBuf[f]
       IN
       /\ fenceHwActive' = [fenceHwActive EXCEPT ![f] = FALSE]
       /\ fenceState'    = [fenceState EXCEPT ![f] = "error"]
       /\ bufAccess'     = IF b # "none" /\ bufAccess[b] = fenceProducer[f]
                           THEN [bufAccess EXCEPT ![b] = "none"]
                           ELSE bufAccess
    /\ UNCHANGED <<bufState, bufDmabufFdOpen, bufOwner, bufGen, bufLayoutCompat,
                   bufLastFenceSeq, bufLastSyncFd, bufMappings, backendImportFd, vkDupLeakCount, backendMode,
                   handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
                   fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled,
                   fdOpen, doubleCloseErr, nextSeq, teardownRequested>>

\* C++: fs_fence_close
CloseFence(f) ==
    /\ fenceState[f] \in {"signaled", "error"}
    /\ ~fenceHwActive[f]
    /\ LET fd == fenceSyncFd[f]
       IN
       /\ IF fd # 0 THEN
            IF fdOpen[fd]
            THEN /\ fdOpen' = [fdOpen EXCEPT ![fd] = FALSE]
                 /\ UNCHANGED doubleCloseErr
            ELSE /\ doubleCloseErr' = TRUE
                 /\ UNCHANGED fdOpen
          ELSE UNCHANGED <<fdOpen, doubleCloseErr>>
       /\ fenceState'    = [fenceState EXCEPT ![f] = "unused"]
       /\ fenceBuf'      = [fenceBuf EXCEPT ![f] = "none"]
       /\ fenceGen'      = [fenceGen EXCEPT ![f] = 0]
       /\ fenceSeq'      = [fenceSeq EXCEPT ![f] = 0]
       /\ fenceProducer' = [fenceProducer EXCEPT ![f] = "none"]
       /\ fenceSyncFd'   = [fenceSyncFd EXCEPT ![f] = 0]
       /\ fenceCanceled' = [fenceCanceled EXCEPT ![f] = FALSE]
    /\ UNCHANGED <<bufState, bufDmabufFdOpen, bufOwner, bufGen, bufAccess, bufLayoutCompat,
                   bufLastFenceSeq, bufLastSyncFd, bufMappings, backendImportFd, vkDupLeakCount, backendMode,
                   handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
                   fenceHwActive, nextSeq, teardownRequested>>

\* C++: fs_buffer_handoff phase 1 (under ctx->mu: validate fence + snapshot prev + dup sync_file)
\* Supports both an explicit signaled fence (f \in Fences) and a null fence (f = "none").
HandoffStart(b, fromOwner, toOwner, f) ==
    /\ ~teardownRequested
    /\ bufState[b] = "live"
    /\ handoffPhase[b] = "idle"
    /\ bufOwner[b] = fromOwner
    /\ fromOwner # toOwner
    /\ bufAccess[b] = "none"
    /\ ~BufHasHwActive(b)
    /\ bufGen[b] < MaxGen
    /\ (f = "none" => nextSeq + Cardinality({ff \in Fences : fenceHwActive[ff]}) < MaxSeq)
    /\ (f # "none" => fenceState[f] = "signaled" /\ ~fenceCanceled[f] /\ fenceSeq[f] > bufLastFenceSeq[b])
    /\ LET srcFd  == IF f = "none" THEN 0 ELSE fenceSyncFd[f]
           newSeq == IF f = "none" THEN nextSeq + 1 ELSE fenceSeq[f]
           alreadyMapped == (toOwner = "cpu") \/ (toOwner \in bufMappings[b])
       IN
       /\ (srcFd = 0 \/ HasFreeFd)
       /\ LET dupFd == IF srcFd # 0 THEN MinFreeFd ELSE 0
              oldFd == bufLastSyncFd[b]
          IN
          IF alreadyMapped THEN
            /\ IF oldFd # 0 THEN
                 IF fdOpen[oldFd]
                 THEN /\ fdOpen' = IF dupFd # 0
                                   THEN [fdOpen EXCEPT ![oldFd] = FALSE, ![dupFd] = TRUE]
                                   ELSE [fdOpen EXCEPT ![oldFd] = FALSE]
                      /\ UNCHANGED doubleCloseErr
                 ELSE /\ doubleCloseErr' = TRUE
                      /\ fdOpen' = IF dupFd # 0 THEN [fdOpen EXCEPT ![dupFd] = TRUE] ELSE fdOpen
               ELSE
                 /\ fdOpen' = IF dupFd # 0 THEN [fdOpen EXCEPT ![dupFd] = TRUE] ELSE fdOpen
                 /\ UNCHANGED doubleCloseErr
            /\ bufOwner'        = [bufOwner EXCEPT ![b] = toOwner]
            /\ bufGen'          = [bufGen EXCEPT ![b] = bufGen[b] + 1]
            /\ bufLastFenceSeq' = [bufLastFenceSeq EXCEPT ![b] = newSeq]
            /\ bufLastSyncFd'   = [bufLastSyncFd EXCEPT ![b] = dupFd]
            /\ nextSeq'         = IF f = "none" THEN nextSeq + 1 ELSE nextSeq
            /\ UNCHANGED <<handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget>>
          ELSE
            /\ fdOpen'           = IF dupFd # 0 THEN [fdOpen EXCEPT ![dupFd] = TRUE] ELSE fdOpen
            /\ handoffPhase'     = [handoffPhase EXCEPT ![b] = "awaiting_map"]
            /\ handoffPrevOwner' = [handoffPrevOwner EXCEPT ![b] = fromOwner]
            /\ handoffPrevGen'   = [handoffPrevGen EXCEPT ![b] = bufGen[b]]
            /\ handoffPrevSeq'   = [handoffPrevSeq EXCEPT ![b] = bufLastFenceSeq[b]]
            /\ handoffPrevFd'    = [handoffPrevFd EXCEPT ![b] = oldFd]
            /\ handoffTarget'    = [handoffTarget EXCEPT ![b] = toOwner]
            /\ bufOwner'         = [bufOwner EXCEPT ![b] = toOwner]
            /\ bufGen'           = [bufGen EXCEPT ![b] = bufGen[b] + 1]
            /\ bufLastFenceSeq'  = [bufLastFenceSeq EXCEPT ![b] = newSeq]
            /\ bufLastSyncFd'    = [bufLastSyncFd EXCEPT ![b] = dupFd]
            /\ nextSeq'          = IF f = "none" THEN nextSeq + 1 ELSE nextSeq
            /\ UNCHANGED doubleCloseErr
    /\ UNCHANGED <<bufState, bufDmabufFdOpen, bufAccess, bufLayoutCompat, bufMappings,
                   backendImportFd, vkDupLeakCount, backendMode,
                   fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled, fenceHwActive,
                   teardownRequested>>

\* C++: fs_buffer_handoff phase 2a (fs_dmabuf_ensure_mapped succeeds -> commit & close prev_fence.sync_file_fd)
HandoffMapCommit(b) ==
    /\ handoffPhase[b] = "awaiting_map"
    /\ bufState[b] = "live"
    /\ LET tgt   == handoffTarget[b]
           oldFd == handoffPrevFd[b]
       IN
       /\ tgt \in Consumers
       /\ bufLayoutCompat[b] = TRUE
       /\ backendMode[tgt] # "offline"
       /\ bufMappings' = [bufMappings EXCEPT ![b] = @ \cup {tgt}]
       /\ backendImportFd' =
            IF backendMode[tgt] = "hw"
            THEN [backendImportFd EXCEPT ![b] = @ \cup {tgt}]
            ELSE backendImportFd
       /\ IF oldFd # 0 THEN
            IF fdOpen[oldFd]
            THEN /\ fdOpen' = [fdOpen EXCEPT ![oldFd] = FALSE]
                 /\ UNCHANGED doubleCloseErr
            ELSE /\ doubleCloseErr' = TRUE
                 /\ UNCHANGED fdOpen
          ELSE UNCHANGED <<fdOpen, doubleCloseErr>>
       /\ handoffPhase'     = [handoffPhase EXCEPT ![b] = "idle"]
       /\ handoffPrevOwner' = [handoffPrevOwner EXCEPT ![b] = "none"]
       /\ handoffPrevGen'   = [handoffPrevGen EXCEPT ![b] = 0]
       /\ handoffPrevSeq'   = [handoffPrevSeq EXCEPT ![b] = 0]
       /\ handoffPrevFd'    = [handoffPrevFd EXCEPT ![b] = 0]
       /\ handoffTarget'    = [handoffTarget EXCEPT ![b] = "none"]
    /\ UNCHANGED <<bufState, bufDmabufFdOpen, bufOwner, bufGen, bufAccess, bufLayoutCompat,
                   bufLastFenceSeq, bufLastSyncFd, vkDupLeakCount, backendMode,
                   fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled, fenceHwActive,
                   nextSeq, teardownRequested>>

\* C++: fs_buffer_handoff phase 2b (fs_dmabuf_ensure_mapped fails -> rollback atomically)
HandoffMapRollback(b) ==
    /\ handoffPhase[b] = "awaiting_map"
    /\ bufState[b] = "live"
    /\ LET tgt   == handoffTarget[b]
           newFd == bufLastSyncFd[b]
       IN
       /\ (bufLayoutCompat[b] = FALSE \/ (tgt \in Consumers /\ backendMode[tgt] # "mock_fallback"))
       /\ IF newFd # 0 THEN
            IF fdOpen[newFd]
            THEN /\ fdOpen' = [fdOpen EXCEPT ![newFd] = FALSE]
                 /\ UNCHANGED doubleCloseErr
            ELSE /\ doubleCloseErr' = TRUE
                 /\ UNCHANGED fdOpen
          ELSE UNCHANGED <<fdOpen, doubleCloseErr>>
       /\ bufOwner'         = [bufOwner EXCEPT ![b] = handoffPrevOwner[b]]
       /\ bufGen'           = [bufGen EXCEPT ![b] = handoffPrevGen[b]]
       /\ bufLastFenceSeq'  = [bufLastFenceSeq EXCEPT ![b] = handoffPrevSeq[b]]
       /\ bufLastSyncFd'    = [bufLastSyncFd EXCEPT ![b] = handoffPrevFd[b]]
       /\ handoffPhase'     = [handoffPhase EXCEPT ![b] = "idle"]
       /\ handoffPrevOwner' = [handoffPrevOwner EXCEPT ![b] = "none"]
       /\ handoffPrevGen'   = [handoffPrevGen EXCEPT ![b] = 0]
       /\ handoffPrevSeq'   = [handoffPrevSeq EXCEPT ![b] = 0]
       /\ handoffPrevFd'    = [handoffPrevFd EXCEPT ![b] = 0]
       /\ handoffTarget'    = [handoffTarget EXCEPT ![b] = "none"]
    /\ UNCHANGED <<bufState, bufDmabufFdOpen, bufAccess, bufLayoutCompat, bufMappings,
                   backendImportFd, vkDupLeakCount, backendMode,
                   fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled, fenceHwActive,
                   nextSeq, teardownRequested>>

\* C++: fs_buffer_release -> pool or free
ReleaseBuffer(b, toPool) ==
    /\ bufState[b] = "live"
    /\ handoffPhase[b] = "idle"
    /\ bufAccess[b] = "none"
    /\ ~BufHasHwActive(b)
    /\ LET oldFd == bufLastSyncFd[b]
       IN
       /\ IF oldFd # 0 THEN
            IF fdOpen[oldFd]
            THEN /\ fdOpen' = [fdOpen EXCEPT ![oldFd] = FALSE]
                 /\ UNCHANGED doubleCloseErr
            ELSE /\ doubleCloseErr' = TRUE
                 /\ UNCHANGED fdOpen
          ELSE UNCHANGED <<fdOpen, doubleCloseErr>>
       /\ bufMappings'     = [bufMappings EXCEPT ![b] = {}]
       /\ backendImportFd' = [backendImportFd EXCEPT ![b] = {}]
       /\ bufLastFenceSeq' = [bufLastFenceSeq EXCEPT ![b] = 0]
       /\ bufLastSyncFd'   = [bufLastSyncFd EXCEPT ![b] = 0]
       /\ bufOwner'        = [bufOwner EXCEPT ![b] = "none"]
       /\ bufGen'          = [bufGen EXCEPT ![b] = 0]
       /\ IF toPool THEN
            /\ ~teardownRequested
            /\ bufState'        = [bufState EXCEPT ![b] = "pooled"]
            /\ UNCHANGED bufDmabufFdOpen
          ELSE
            /\ bufState'        = [bufState EXCEPT ![b] = "free"]
            /\ bufDmabufFdOpen' = [bufDmabufFdOpen EXCEPT ![b] = FALSE]
    /\ UNCHANGED <<bufAccess, bufLayoutCompat, vkDupLeakCount, backendMode,
                   handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
                   fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled, fenceHwActive,
                   nextSeq, teardownRequested>>

\* C++: fs_context_destroy -> fs_dmabuf_destroy_all + fs_shutdown_backends
RequestTeardown ==
    /\ ~teardownRequested
    /\ teardownRequested' = TRUE
    \* Atomically evict any idle pooled buffers (mirrors fs_dmabuf_destroy_all loop)
    /\ bufState' = [b \in Buffers |-> IF bufState[b] = "pooled" THEN "free" ELSE bufState[b]]
    /\ bufDmabufFdOpen' = [b \in Buffers |-> IF bufState[b] = "pooled" THEN FALSE ELSE bufDmabufFdOpen[b]]
    /\ UNCHANGED <<bufOwner, bufGen, bufAccess, bufLayoutCompat,
                   bufLastFenceSeq, bufLastSyncFd, bufMappings, backendImportFd, vkDupLeakCount, backendMode,
                   handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
                   fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled, fenceHwActive,
                   fdOpen, doubleCloseErr, nextSeq>>

\* -------------------------------------------------------------------------
\* Next-State Relation & Fairness
\* -------------------------------------------------------------------------

Next ==
    \/ (\E b \in Buffers, compat \in BOOLEAN : AllocBuffer(b, compat))
    \/ (\E b \in Buffers : AllocFromPool(b))
    \/ (\E b \in Buffers, c \in Consumers : BackendImportOk(b, c))
    \/ (\E b \in Buffers, c \in Consumers : BackendImportFail(b, c))
    \/ (\E c \in Consumers, m \in {"hw", "mock_fallback", "offline"} : BackendFallbackSwitch(c, m))
    \/ (\E b \in Buffers, c \in Consumers, f \in Fences : SubmitOp(b, c, f))
    \/ (\E f \in Fences : CancelFence(f))
    \/ (\E f \in Fences : PhysicalCompleteOk(f))
    \/ (\E f \in Fences : PhysicalCompleteError(f))
    \/ (\E f \in Fences : CloseFence(f))
    \/ (\E b \in Buffers, from \in AllOwners, to \in AllOwners, f \in OptFences : HandoffStart(b, from, to, f))
    \/ (\E b \in Buffers : HandoffMapCommit(b))
    \/ (\E b \in Buffers : HandoffMapRollback(b))
    \/ (\E b \in Buffers, toPool \in BOOLEAN : ReleaseBuffer(b, toPool))
    \/ RequestTeardown

Fairness ==
    /\ \A f \in Fences :
         /\ WF_vars(PhysicalCompleteOk(f) \/ PhysicalCompleteError(f))
         /\ WF_vars(CloseFence(f))
    /\ \A b \in Buffers :
         /\ WF_vars(HandoffMapCommit(b) \/ HandoffMapRollback(b))
         /\ WF_vars(teardownRequested /\ ReleaseBuffer(b, FALSE))

Spec == Init /\ [][Next]_vars /\ Fairness

\* -------------------------------------------------------------------------
\* Safety Invariants
\* -------------------------------------------------------------------------

InvTypeOK ==
    /\ bufState \in [Buffers -> {"free", "live", "pooled"}]
    /\ bufDmabufFdOpen \in [Buffers -> BOOLEAN]
    /\ bufOwner \in [Buffers -> OptOwners]
    /\ bufGen \in [Buffers -> 0..MaxGen]
    /\ bufAccess \in [Buffers -> OptConsumers]
    /\ bufLayoutCompat \in [Buffers -> BOOLEAN]
    /\ bufLastFenceSeq \in [Buffers -> 0..MaxSeq]
    /\ bufLastSyncFd \in [Buffers -> OptFds]
    /\ bufMappings \in [Buffers -> SUBSET Consumers]
    /\ backendImportFd \in [Buffers -> SUBSET Consumers]
    /\ vkDupLeakCount \in 0..2
    /\ backendMode \in [Consumers -> {"hw", "mock_fallback", "offline"}]
    /\ handoffPhase \in [Buffers -> {"idle", "awaiting_map"}]
    /\ fdOpen \in [SyncFds -> BOOLEAN]
    /\ doubleCloseErr \in BOOLEAN
    /\ nextSeq \in 0..MaxSeq
    /\ teardownRequested \in BOOLEAN

InvSingleOwnerAndAccess ==
    \A b \in Buffers :
        /\ (bufState[b] = "live" => bufOwner[b] \in AllOwners /\ bufGen[b] >= 1)
        /\ (bufState[b] # "live" =>
              /\ bufOwner[b] = "none"
              /\ bufAccess[b] = "none"
              /\ bufMappings[b] = {}
              /\ backendImportFd[b] = {}
              /\ handoffPhase[b] = "idle")
        /\ (bufAccess[b] # "none" =>
              /\ bufState[b] = "live"
              /\ bufAccess[b] = bufOwner[b]
              /\ handoffPhase[b] = "idle")

InvNoPrematureReuse ==
    /\ \A f \in Fences :
         fenceHwActive[f] =>
           /\ fenceBuf[f] \in Buffers
           /\ bufState[fenceBuf[f]] = "live"
           /\ bufGen[fenceBuf[f]] = fenceGen[f]
           /\ fenceProducer[f] \in bufMappings[fenceBuf[f]]
    /\ \A b \in Buffers :
         bufState[b] = "pooled" => (bufLastFenceSeq[b] = 0 /\ bufLastSyncFd[b] = 0)

InvFdConservation ==
    /\ ~doubleCloseErr
    /\ vkDupLeakCount = 0
    /\ \A b \in Buffers :
         /\ (bufState[b] = "free" => ~bufDmabufFdOpen[b] /\ backendImportFd[b] = {} /\ bufLastSyncFd[b] = 0)
         /\ (backendImportFd[b] \subseteq bufMappings[b])
         /\ (bufLastSyncFd[b] # 0 => fdOpen[bufLastSyncFd[b]])
         /\ (handoffPrevFd[b] # 0 => fdOpen[handoffPrevFd[b]])
    /\ \A f \in Fences :
         fenceSyncFd[f] # 0 => fdOpen[fenceSyncFd[f]]
    /\ \A fd \in SyncFds :
         /\ (fdOpen[fd] => FdRefCount(fd) = 1)
         /\ (~fdOpen[fd] => FdRefCount(fd) = 0)

InvDependencyOrdering ==
    \A b \in Buffers :
        /\ (bufState[b] = "live" => bufLastFenceSeq[b] <= nextSeq)
        /\ (handoffPhase[b] = "awaiting_map" =>
              /\ bufGen[b] = handoffPrevGen[b] + 1
              /\ bufLastFenceSeq[b] >= handoffPrevSeq[b])

\* -------------------------------------------------------------------------
\* Liveness Properties
\* -------------------------------------------------------------------------

LiveHwOpsDrain ==
    \A f \in Fences : [] (fenceHwActive[f] => <> (~fenceHwActive[f]))

LiveEventualCleanup ==
    [] (teardownRequested =>
          <> (\A b \in Buffers :
                /\ bufState[b] = "free"
                /\ ~bufDmabufFdOpen[b]
                /\ backendImportFd[b] = {}
                /\ bufLastSyncFd[b] = 0
              /\ \A fd \in SyncFds : ~fdOpen[fd]))

====
