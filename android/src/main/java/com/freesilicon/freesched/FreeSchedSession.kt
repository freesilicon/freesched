package com.freesilicon.freesched

import android.content.Context
import android.net.Uri
import android.os.ParcelFileDescriptor
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer

/** Reader-pool operation for [FreeSchedConfig]. */
enum class FsIoOp(val nativeValue: Int) {
    PREAD(0),
    PREADV(1),
}

/** Bounded reader-pool + cache configuration. Zero means native default. */
data class FreeSchedConfig(
    val slotCount: Int = 0,
    val ioThreads: Int = 0,
    val byteBudget: Long = 0L,
    val ioOp: FsIoOp = FsIoOp.PREAD,
    val fadviseDontneed: Boolean = false,
)

/** Why a signed runtime profile was accepted or fell back to CPU/default. */
enum class ProfileResult(val nativeValue: Int) {
    ACCEPTED(0),
    FALLBACK_MISSING(1),
    FALLBACK_BAD_SIGNATURE(2),
    FALLBACK_CORRUPT(3),
    FALLBACK_BAD_VERSION(4),
    FALLBACK_NO_ACCELERATOR(5),
    FALLBACK_WRONG_KEY(6),
    UNKNOWN(-1);

    companion object {
        fun fromNative(value: Int): ProfileResult =
            entries.firstOrNull { it.nativeValue == value } ?: UNKNOWN
    }
}

/** Data-only tunables returned by the signed profile loader. */
data class RuntimeProfile(
    val targetDev: Int,
    val slotCount: Int,
    val ioThreads: Int,
    val byteBudget: Long,
    val missTileMax: Int,
    val prefillMThreshold: Int,
)

/** Opaque checkpoint for process-death resume; persist [data] as needed. */
class FreeSchedCheckpoint internal constructor(val data: LongArray)

/**
 * Unrooted-app FreeSched session over an owned (fd, offset, length)
 * slice. Works identically for app-private files and seekable
 * ContentResolver descriptors; no filesystem pathname is ever opened
 * natively, so Scoped Storage pathname failures cannot occur.
 *
 * Lifecycle is explicit: [close] (via [use] or directly), [cancel] for
 * a pending generation-safe reservation, and [checkpoint]/[resume]
 * across process death. Closing twice is a no-op.
 */
class FreeSchedSession private constructor(
    private var handle: Long,
    private val ownedPfd: ParcelFileDescriptor?,
) : AutoCloseable {

    @Volatile
    private var closed = false

    /** Bounded slice read into a direct buffer; returns bytes read. */
    fun read(relOffset: Long, dst: ByteBuffer, len: Int): Int {
        checkOpen()
        require(dst.isDirect) { "dst must be a direct ByteBuffer" }
        val rc = FreeSchedNative.nativeRead(handle, relOffset, dst, len)
        check(rc >= 0) { "FreeSched read failed with fs_status=$rc" }
        return rc
    }

    fun acquireExpert(expertId: Int): ExpertLease {
        checkOpen()
        val meta = LongArray(3)
        val lease = FreeSchedNative.nativeAcquireExpert(handle, expertId, meta)
        check(lease != 0L) { "FreeSched acquireExpert($expertId) failed" }
        return ExpertLease(this, lease, meta[0], meta[1], meta[2])
    }

    internal fun releaseExpert(leaseHandle: Long): Int =
        FreeSchedNative.nativeReleaseExpert(handle, leaseHandle)

    /** Cancels the pending reservation generation, if any. */
    fun cancel(): Int {
        checkOpen()
        return FreeSchedNative.nativeCancelPending(handle)
    }

    fun checkpoint(tokensReplayed: Long): FreeSchedCheckpoint {
        checkOpen()
        val data = FreeSchedNative.nativeCheckpoint(handle, tokensReplayed)
        check(data != null) { "FreeSched checkpoint failed" }
        return FreeSchedCheckpoint(data)
    }

    fun resume(checkpoint: FreeSchedCheckpoint): Int {
        checkOpen()
        return FreeSchedNative.nativeResume(handle, checkpoint.data)
    }

    override fun close() {
        if (closed) return
        closed = true
        val h = handle
        handle = 0L
        if (h != 0L) FreeSchedNative.nativeClose(h)
        // When ownership was transferred natively (detachFd), the PFD is
        // already detached; otherwise close our dup holder if present.
        try {
            ownedPfd?.close()
        } catch (_: Exception) {
            // Already detached/closed natively; explicit close stays a no-op.
        }
    }

    private fun checkOpen() = check(!closed && handle != 0L) { "FreeSchedSession is closed" }

    companion object {
        /**
         * Opens a session over [pfd]'s descriptor slice. With
         * [takeOwnership] the fd is detached and owned natively until
         * [close]; otherwise the native side dups it and [pfd] remains
         * the caller's to close.
         */
        fun open(
            pfd: ParcelFileDescriptor,
            offset: Long,
            length: Long,
            takeOwnership: Boolean = true,
            config: FreeSchedConfig = FreeSchedConfig(),
        ): FreeSchedSession {
            // Open in dup mode so a native failure can never leak a
            // detached descriptor: on success the native dup is owned by
            // the session and the caller's PFD can only be closed here
            // when takeOwnership transferred ownership; on failure the
            // PFD remains the caller's to close.
            val fd = pfd.fd
            val handle = FreeSchedNative.nativeOpenSlice(
                fd, offset, length, false,
                config.slotCount, config.ioThreads, config.byteBudget,
                config.ioOp.nativeValue, config.fadviseDontneed,
            )
            if (handle == 0L) {
                check(false) { "FreeSched open slice failed (offset=$offset length=$length)" }
            }
            if (takeOwnership) {
                try { pfd.close() } catch (_: Exception) {}
            }
            return FreeSchedSession(handle, null)
        }

        /** App-private file in getNoBackupFilesDir(): identical fd contract. */
        fun openPrivateFile(
            context: Context,
            name: String,
            offset: Long,
            length: Long,
            config: FreeSchedConfig = FreeSchedConfig(),
        ): FreeSchedSession {
            val file = File(context.noBackupFilesDir, name)
            val stream = FileInputStream(file)
            val pfd = ParcelFileDescriptor.dup(stream.fd)
            stream.close()
            return open(pfd, offset, length, takeOwnership = true, config = config)
        }

        /** Seekable ContentResolver / SAF descriptor: identical fd contract. */
        fun openContentUri(
            context: Context,
            uri: Uri,
            offset: Long,
            length: Long,
            config: FreeSchedConfig = FreeSchedConfig(),
        ): FreeSchedSession {
            val pfd = context.contentResolver.openFileDescriptor(uri, "r")
                ?: error("ContentResolver returned no descriptor for $uri")
            return open(pfd, offset, length, takeOwnership = true, config = config)
        }

        fun abiVersion(): Int = FreeSchedNative.nativeAbiVersion()
    }
}

/** One generation-safe consumer lease; [close] retires it exactly once. */
class ExpertLease internal constructor(
    private val session: FreeSchedSession,
    private var leaseHandle: Long,
    val generation: Long,
    val tokenId: Long,
    val byteSize: Long,
) : AutoCloseable {
    override fun close() {
        val h = leaseHandle
        if (h == 0L) return
        leaseHandle = 0L
        session.releaseExpert(h)
    }
}

/**
 * Loads an optional signed data-only runtime profile. Never throws for
 * a missing/invalid/rejected profile: the result names the fallback
 * reason and [RuntimeProfile] holds the tested CPU/default tunables.
 */
fun loadProfileOrDefault(
    envelope: ByteArray?,
    publicKey: ByteArray?,
    keyId: Int,
    availableDevMask: Int,
): Pair<ProfileResult, RuntimeProfile> {
    val out = LongArray(6)
    val rc = FreeSchedNative.nativeLoadProfileOrDefault(
        envelope, publicKey, keyId, availableDevMask, out,
    )
    return ProfileResult.fromNative(rc) to RuntimeProfile(
        targetDev = out[0].toInt(),
        slotCount = out[1].toInt(),
        ioThreads = out[2].toInt(),
        byteBudget = out[3],
        missTileMax = out[4].toInt(),
        prefillMThreshold = out[5].toInt(),
    )
}
