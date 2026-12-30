---- MODULE MutantDoubleComplete ----
EXTENDS DmabufFenceOwnership

\* Broken-mutation control: allow duplicate PhysicalCompleteOk on an already
\* signaled fence with an open sync_file fd, overwriting fenceSyncFd without
\* closing the prior descriptor (leaks fdOpen slot).
MutantDuplicateSignal(f) ==
    /\ fenceState[f] = "signaled"
    /\ fenceSyncFd[f] # 0
    /\ ~fenceHwActive[f]
    /\ nextSeq < MaxSeq
    /\ HasFreeFd
    /\ LET newFd == MinFreeFd
       IN
       /\ fenceSeq'    = [fenceSeq EXCEPT ![f] = nextSeq + 1]
       /\ fenceSyncFd' = [fenceSyncFd EXCEPT ![f] = newFd]
       /\ nextSeq'     = nextSeq + 1
       /\ fdOpen'      = [fdOpen EXCEPT ![newFd] = TRUE]
    /\ UNCHANGED <<bufState, bufDmabufFdOpen, bufOwner, bufGen, bufAccess, bufLayoutCompat,
                   bufLastFenceSeq, bufLastSyncFd, bufMappings, backendImportFd, vkDupLeakCount, backendMode,
                   handoffPhase, handoffPrevOwner, handoffPrevGen, handoffPrevSeq, handoffPrevFd, handoffTarget,
                   fenceState, fenceBuf, fenceGen, fenceProducer, fenceCanceled, fenceHwActive,
                   doubleCloseErr, teardownRequested>>

MutantNext == Next \/ (\E f \in Fences : MutantDuplicateSignal(f))
MutantSpec == Init /\ [][MutantNext]_vars
====
