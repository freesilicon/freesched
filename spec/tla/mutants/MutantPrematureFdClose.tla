---- MODULE MutantPrematureFdClose ----
EXTENDS DmabufFenceOwnership

\* Broken-mutation control: close prev_fence.sync_file_fd eagerly during
\* HandoffStart before ensure_mapped completes, leaving handoffPrevFd dangling.
MutantEagerCloseHandoff(b, fromOwner, toOwner, f) ==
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
    /\ bufLastSyncFd[b] # 0
    /\ fdOpen[bufLastSyncFd[b]]
    /\ (f = "none" => nextSeq + Cardinality({ff \in Fences : fenceHwActive[ff]}) < MaxSeq)
    /\ (f # "none" => fenceState[f] = "signaled" /\ ~fenceCanceled[f] /\ fenceSeq[f] > bufLastFenceSeq[b])
    /\ LET srcFd  == IF f = "none" THEN 0 ELSE fenceSyncFd[f]
           newSeq == IF f = "none" THEN nextSeq + 1 ELSE fenceSeq[f]
           oldFd  == bufLastSyncFd[b]
       IN
       /\ (srcFd = 0 \/ HasFreeFd)
       /\ LET dupFd == IF srcFd # 0 THEN MinFreeFd ELSE 0
          IN
          /\ fdOpen' = IF dupFd # 0
                       THEN [fdOpen EXCEPT ![oldFd] = FALSE, ![dupFd] = TRUE]
                       ELSE [fdOpen EXCEPT ![oldFd] = FALSE]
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
    /\ UNCHANGED <<bufState, bufDmabufFdOpen, bufAccess, bufLayoutCompat, bufMappings,
                   backendImportFd, vkDupLeakCount, backendMode,
                   fenceState, fenceBuf, fenceGen, fenceSeq, fenceProducer, fenceSyncFd, fenceCanceled, fenceHwActive,
                   doubleCloseErr, teardownRequested>>

MutantNext == Next \/ (\E b \in Buffers, from \in AllOwners, to \in AllOwners, f \in OptFences :
                         MutantEagerCloseHandoff(b, from, to, f))
MutantSpec == Init /\ [][MutantNext]_vars
====
