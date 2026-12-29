// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.workbench.worker

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import android.os.ParcelFileDescriptor
import com.freesilicon.freesched.workbench.IInferenceWorker
import com.freesilicon.freesched.workbench.ITokenListener
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class IsolatedWorkerClient(private val context: Context) {
    private val activeBinder = AtomicReference<IInferenceWorker?>()

    private fun <T> withService(
        serviceClass: Class<*>,
        bindTimeoutSec: Long = 15L,
        block: (IInferenceWorker) -> T,
    ): T {
        val latch = CountDownLatch(1)
        val binderRef = AtomicReference<IInferenceWorker?>()
        val conn = object : ServiceConnection {
            override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
                val iface = IInferenceWorker.Stub.asInterface(service)
                binderRef.set(iface)
                activeBinder.set(iface)
                latch.countDown()
            }

            override fun onServiceDisconnected(name: ComponentName?) {
                binderRef.set(null)
                activeBinder.set(null)
            }
        }
        val intent = Intent(context, serviceClass)
        check(context.bindService(intent, conn, Context.BIND_AUTO_CREATE or Context.BIND_IMPORTANT)) {
            "Failed to bind ${serviceClass.simpleName}"
        }
        try {
            check(latch.await(bindTimeoutSec, TimeUnit.SECONDS)) {
                "Timed out binding ${serviceClass.simpleName}"
            }
            val worker = binderRef.get() ?: error("Null binder from ${serviceClass.simpleName}")
            return block(worker)
        } finally {
            activeBinder.set(null)
            try {
                binderRef.get()?.terminateSelf()
            } catch (_: Exception) {
                // Worker may already have exited.
            }
            try {
                context.unbindService(conn)
            } catch (_: Exception) {
                // Ignore unbind errors after worker termination.
            }
            Thread.sleep(300L)
        }
    }

    fun cancelActiveRun() {
        try {
            activeBinder.get()?.cancelActiveRun()
        } catch (_: Exception) {
            // Worker already stopped.
        }
    }

    fun runInference(
        serviceClass: Class<*>,
        modelPfd: ParcelFileDescriptor,
        requestJson: String,
        onToken: ((String) -> Unit)? = null,
    ): String = withService(serviceClass) { worker ->
        if (onToken == null) {
            worker.runInferenceLeg(modelPfd, requestJson)
        } else {
            val listener = object : ITokenListener.Stub() {
                override fun onToken(piece: String?) {
                    if (!piece.isNullOrEmpty()) {
                        onToken(piece)
                    }
                }
            }
            worker.runStreamingInferenceLeg(modelPfd, requestJson, listener)
        }
    }

    fun runNegativeBridgeTest(
        serviceClass: Class<*>,
        testKind: String,
        explicitPath: String,
    ): String = withService(serviceClass) { worker ->
        worker.runNegativeBridgeTest(testKind, explicitPath)
    }
}
