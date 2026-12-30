---- MODULE MutantPrematureFree ----
EXTENDS DmabufFenceOwnership

\* Broken-mutation control: allow ReleaseBuffer on a live buffer whose
\* in-flight hardware fence was software-canceled without waiting for
\* physical hardware completion (missing cancel drain / premature free).
MutantReleaseWhileHwActive(b) ==
    /\ bufState[b] = "live"
    /\ handoffPhase[b] = "idle"
    /\ BufHasHwActive(b)
    /\ \E f \in Fences : fenceHwActive[f] /\ fenceBuf[f] = b /\ fenceCanceled[f]
    /\ bufMappings'     = [bufMappings EXCEPT ![b] = {}]
    /\ backendImportFd' = [backendImportFd EXCEPT ![b] = {}]
    /\ bufLastFenceSeq' = [bufLastFenceSeq EXCEPT ![b] = 0]
    /\ bufLastSyncFd'   = [bufLastSyncFd EXCEPT ![b] = 0]
    /\ bufOwner'        = [bufOwner EXCEPT ![b] = "none"]
    /\ bufAccess'       = [bufAccess EXCEPT ![b] = "none"]
    /\ bufGen'          = [bufGen EXCEPT ![b] = 0]
    /\ bufState'        = [bufState EXCEPT ![b] = "free"]
    /\ bufDmabufFdOpen' = [bufDmabufFdOpen EXCEPT ![b] = FALSE]
    /\ UNCHANGED <<bufLayoutCompat, vkDupLeakCount, backendMode,
                   handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
                   fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled, fenceHwActive,
                   fdOpen, doubleCloseErr, nextSeq, teardownRequested>>

MutantNext == Next \/ (\E b \in Buffers : MutantReleaseWhileHwActive(b))
MutantSpec == Init /\ [][MutantNext]_vars
====
