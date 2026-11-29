package com.freesilicon.freesched

import java.nio.ByteBuffer

/**
 * Raw JNI declarations for libfreesched.so. Prefer [FreeSchedSession].
 *
 * The native library always loads: a missing or invalid signed runtime
 * profile falls back to the CPU/default profile inside
 * [nativeLoadProfileOrDefault] and never fails library load.
 */
object FreeSchedNative {
    init {
        System.loadLibrary("freesched")
    }

    external fun nativeAbiVersion(): Int

    external fun nativeOpenSlice(
        fd: Int,
        offset: Long,
        length: Long,
        takeOwnership: Boolean,
        slotCount: Int,
        ioThreads: Int,
        byteBudget: Long,
        ioOp: Int,
        fadviseDontneed: Boolean,
    ): Long

    external fun nativeClose(handle: Long)

    /** Returns bytes read (>= 0) or a negative fs_status_t. */
    external fun nativeRead(handle: Long, relOffset: Long, dst: ByteBuffer, len: Int): Int

    external fun nativeAcquireExpert(handle: Long, expertId: Int, outMeta: LongArray): Long

    external fun nativeReleaseExpert(handle: Long, leaseHandle: Long): Int

    external fun nativeCancelPending(handle: Long): Int

    external fun nativeCheckpoint(handle: Long, tokensReplayed: Long): LongArray?

    external fun nativeResume(handle: Long, checkpoint: LongArray): Int

    /**
     * Returns an fs_profile_result_t; fills [outProfile] with
     * [targetDev, slotCount, ioThreads, byteBudget, missTileMax, prefillM].
     * Always succeeds with a usable (possibly CPU/default) profile.
     */
    external fun nativeLoadProfileOrDefault(
        envelope: ByteArray?,
        publicKey: ByteArray?,
        keyId: Int,
        availableDevMask: Int,
        outProfile: LongArray,
    ): Int
}
