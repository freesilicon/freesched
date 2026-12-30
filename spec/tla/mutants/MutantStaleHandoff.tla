---- MODULE MutantStaleHandoff ----
EXTENDS DmabufFenceOwnership

\* Broken-mutation control: skip the monotonic fence sequence check
\* (fenceSeq[f] > bufLastFenceSeq[b]) during an unmapped HandoffStart,
\* allowing stale-sequence handoff regression.
MutantStaleFenceHandoff(b, fromOwner, toOwner, f) ==
    /\ ~teardownRequested
    /\ bufState[b] = "live"
    /\ handoffPhase[b] = "idle"
    /\ bufOwner[b] = fromOwner
    /\ fromOwner # toOwner
    /\ bufAccess[b] = "none"
    /\ ~BufHasHwActive(b)
    /\ bufGen[b] < MaxGen
    /\ toOwner # "cpu"
    /\ toOwner \notin bufMappings[b]
    /\ f # "none"
    /\ fenceState[f] = "signaled"
    /\ ~fenceCanceled[f]
    /\ fenceSeq[f] <= bufLastFenceSeq[b]
    /\ LET srcFd == fenceSyncFd[f]
       IN
       /\ (srcFd = 0 \/ HasFreeFd)
       /\ LET dupFd == IF srcFd # 0 THEN MinFreeFd ELSE 0
              oldFd == bufLastSyncFd[b]
          IN
          /\ fdOpen'           = IF dupFd # 0 THEN [fdOpen EXCEPT ![dupFd] = TRUE] ELSE fdOpen
          /\ handoffPhase'     = [handoffPhase EXCEPT ![b] = "awaiting_map"]
          /\ handoffPrevOwner' = [handoffPrevOwner EXCEPT ![b] = fromOwner]
          /\ handoffPrevGen'   = [handoffPrevGen EXCEPT ![b] = bufGen[b]]
          /\ handoffPrevSeq'   = [handoffPrevSeq EXCEPT ![b] = bufLastFenceSeq[b]]
          /\ handoffPrevFd'    = [handoffPrevFd EXCEPT ![b] = oldFd]
          /\ handoffTarget'    = [handoffTarget EXCEPT ![b] = toOwner]
          /\ bufOwner'         = [bufOwner EXCEPT ![b] = toOwner]
          /\ bufGen'           = [bufGen EXCEPT ![b] = bufGen[b] + 1]
          /\ bufLastFenceSeq'  = [bufLastFenceSeq EXCEPT ![b] = fenceSeq[f]]
          /\ bufLastSyncFd'    = [bufLastSyncFd EXCEPT ![b] = dupFd]
    /\ UNCHANGED <<bufState, bufDmabufFdOpen, bufAccess, bufLayoutCompat, bufMappings,
                   backendImportFd, vkDupLeakCount, backendMode,
                   fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled, fenceHwActive,
                   doubleCloseErr, nextSeq, teardownRequested>>

MutantNext == Next \/ (\E b \in Buffers, from \in AllOwners, to \in AllOwners, f \in Fences :
                         MutantStaleFenceHandoff(b, from, to, f))
MutantSpec == Init /\ [][MutantNext]_vars
====
